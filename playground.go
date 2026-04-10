package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

type playgroundResponseMsg struct {
	instanceID int
	content    string
	latency    time.Duration
	err        error
}

func playgroundRequestBody(spec LaunchSpec, prompt string) []byte {
	body := map[string]any{
		"model": spec.ModelPath,
		"messages": []map[string]string{{
			"role":    "user",
			"content": prompt,
		}},
	}
	if spec.Temperature != "" {
		if value, err := strconv.ParseFloat(spec.Temperature, 64); err == nil {
			body["temperature"] = value
		}
	}
	if spec.TopK != "" {
		if value, err := strconv.Atoi(spec.TopK); err == nil {
			body["top_k"] = value
		}
	}
	if spec.TopP != "" {
		if value, err := strconv.ParseFloat(spec.TopP, 64); err == nil {
			body["top_p"] = value
		}
	}
	if spec.RepeatPenalty != "" {
		if value, err := strconv.ParseFloat(spec.RepeatPenalty, 64); err == nil {
			body["repeat_penalty"] = value
		}
	}
	if spec.StopSequence != "" {
		body["stop"] = []string{spec.StopSequence}
	}
	return []byte(marshalJSONNoEscape(body))
}

func sendPlaygroundRequest(client *http.Client, baseURL string, spec LaunchSpec, prompt string) (string, time.Duration, error) {
	start := time.Now()
	payload := playgroundRequestBody(spec, prompt)
	req, err := http.NewRequest(http.MethodPost, strings.TrimRight(baseURL, "/")+"/v1/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return "", 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return "", 0, err
	}
	defer resp.Body.Close()
	latency := time.Since(start)
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 2048))
		return "", latency, fmt.Errorf("playground failed: %s %s", resp.Status, strings.TrimSpace(string(body)))
	}
	var result struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return "", latency, err
	}
	if len(result.Choices) == 0 {
		return "", latency, fmt.Errorf("playground returned no choices")
	}
	return strings.TrimSpace(result.Choices[0].Message.Content), latency, nil
}

func runPlaygroundCmd(inst managedInstance, prompt string) tea.Cmd {
	baseURL := healthCheckBaseURL(inst.Host, inst.Port)
	return func() tea.Msg {
		client := &http.Client{Timeout: 120 * time.Second}
		content, latency, err := sendPlaygroundRequest(client, baseURL, inst.Spec, prompt)
		return playgroundResponseMsg{
			instanceID: inst.ID,
			content:    content,
			latency:    latency,
			err:        err,
		}
	}
}
