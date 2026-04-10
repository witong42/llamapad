package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

type benchmarkResultMsg struct {
	instanceID int
	status     string
	lines      []string
	result     benchmarkMeasurement
	err        error
}

type benchmarkMeasurement struct {
	ColdStart        time.Duration
	TTFT             time.Duration
	Total            time.Duration
	CompletionTokens int
	TokensPerSecond  float64
}

func benchmarkRequestBody(modelPath string) []byte {
	body := map[string]any{
		"model": modelPath,
		"messages": []map[string]string{{
			"role":    "user",
			"content": "Please count from one to ten in a single short line.",
		}},
		"temperature": 0,
		"max_tokens":  64,
		"stream":      true,
		"stream_options": map[string]any{
			"include_usage": true,
		},
	}
	payload, _ := json.Marshal(body)
	return payload
}

func measureTokensPerSecond(client *http.Client, baseURL, modelPath string) (benchmarkMeasurement, error) {
	payload := benchmarkRequestBody(modelPath)
	start := time.Now()
	req, err := http.NewRequest(http.MethodPost, strings.TrimRight(baseURL, "/")+"/v1/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return benchmarkMeasurement{}, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return benchmarkMeasurement{}, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 2048))
		return benchmarkMeasurement{}, fmt.Errorf("benchmark failed: %s %s", resp.Status, strings.TrimSpace(string(body)))
	}

	var firstTokenAt time.Time
	completionTokens := 0
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			break
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			continue
		}
		if firstTokenAt.IsZero() {
			for _, choice := range chunk.Choices {
				if choice.Delta.Content != "" {
					firstTokenAt = time.Now()
					break
				}
			}
		}
		if chunk.Usage != nil && chunk.Usage.CompletionTokens > 0 {
			completionTokens = chunk.Usage.CompletionTokens
		}
	}
	if err := scanner.Err(); err != nil {
		return benchmarkMeasurement{}, err
	}

	total := time.Since(start)
	coldStart := total
	ttft := total
	if !firstTokenAt.IsZero() {
		ttft = firstTokenAt.Sub(start)
		coldStart = ttft
	}
	decodeDuration := total - ttft
	if decodeDuration <= 0 {
		decodeDuration = total
	}
	tps := 0.0
	if completionTokens > 0 && decodeDuration > 0 {
		tps = float64(completionTokens) / decodeDuration.Seconds()
	}

	return benchmarkMeasurement{
		ColdStart:        coldStart,
		TTFT:             ttft,
		Total:            total,
		CompletionTokens: completionTokens,
		TokensPerSecond:  tps,
	}, nil
}

func formatBenchmarkStatus(result benchmarkMeasurement) string {
	if result.TokensPerSecond > 0 {
		return fmt.Sprintf("冷启动 %.2fs / TTFT %.2fs / %.1f tok/s", result.ColdStart.Seconds(), result.TTFT.Seconds(), result.TokensPerSecond)
	}
	return fmt.Sprintf("冷启动 %.2fs / TTFT %.2fs / token数未知", result.ColdStart.Seconds(), result.TTFT.Seconds())
}

func runBenchmarkCmd(inst managedInstance) tea.Cmd {
	baseURL := healthCheckBaseURL(inst.Host, inst.Port)
	return func() tea.Msg {
		client := &http.Client{Timeout: 120 * time.Second}
		result, err := measureTokensPerSecond(client, baseURL, inst.ModelPath)
		if err != nil {
			return benchmarkResultMsg{
				instanceID: inst.ID,
				status:     "测速失败",
				err:        err,
				lines: []string{
					fmt.Sprintf("实例#%d 测速失败：%s", inst.ID, err),
				},
			}
		}
		status := formatBenchmarkStatus(result)
		lines := []string{
			fmt.Sprintf("实例#%d 测速完成：%s", inst.ID, status),
			fmt.Sprintf("实例#%d 冷启动：%.2fs，TTFT：%.2fs，TPS：%.1f tok/s", inst.ID, result.ColdStart.Seconds(), result.TTFT.Seconds(), result.TokensPerSecond),
			fmt.Sprintf("实例#%d 总耗时：%.2fs，生成 token：%d", inst.ID, result.Total.Seconds(), result.CompletionTokens),
		}
		return benchmarkResultMsg{
			instanceID: inst.ID,
			status:     status,
			lines:      lines,
			result:     result,
		}
	}
}
