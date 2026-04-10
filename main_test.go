package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestLoadLocalGGUFMetadata(t *testing.T) {
	t.Parallel()

	path := filepath.Join(t.TempDir(), "sample.gguf")
	if err := os.WriteFile(path, buildTestGGUF(t), 0o644); err != nil {
		t.Fatalf("write gguf: %v", err)
	}

	meta, err := loadLocalGGUFMetadata(path)
	if err != nil {
		t.Fatalf("load metadata: %v", err)
	}
	if meta.Architecture != "gemma4" {
		t.Fatalf("architecture = %q", meta.Architecture)
	}
	if meta.ContextLength != 262144 {
		t.Fatalf("context length = %d", meta.ContextLength)
	}
	if meta.ChatTemplate != "chat-template" {
		t.Fatalf("chat template = %q", meta.ChatTemplate)
	}
}

func TestInferHFRepoID(t *testing.T) {
	t.Parallel()

	path := "/Users/test/.cache/huggingface/hub/models--Abiray--gemma-4/snapshots/123/model.gguf"
	repoID, ok := inferHFRepoID(path)
	if !ok {
		t.Fatal("expected repo id")
	}
	if repoID != "Abiray/gemma-4" {
		t.Fatalf("repo id = %q", repoID)
	}
}

func TestInferHFRepoIDFromLMStudioPath(t *testing.T) {
	t.Parallel()

	path := "/Users/test/.lmstudio/models/Abiray/gemma-4/model.gguf"
	repoID, ok := inferHFRepoID(path)
	if !ok {
		t.Fatal("expected repo id")
	}
	if repoID != "Abiray/gemma-4" {
		t.Fatalf("repo id = %q", repoID)
	}
}

func TestInferStopSequence(t *testing.T) {
	t.Parallel()

	got := inferStopSequence("prefix <end_of_turn> suffix", "gemma4")
	if got != "<end_of_turn>" {
		t.Fatalf("stop sequence = %q", got)
	}
}

func TestParseReadmeRecommendations(t *testing.T) {
	t.Parallel()

	content := "## Stop Sequence\n* `<end_of_turn>`\n\nRecommended params:\ntemperature: 0.7\ntop-p: 0.9\nrepeat penalty: 1.05\n"

	if got := parseReadmeStopSequence(content); got != "<end_of_turn>" {
		t.Fatalf("stop sequence = %q", got)
	}
	if got := parseReadmeNumericRecommendation(content, []string{"temperature"}); got != "0.7" {
		t.Fatalf("temp = %q", got)
	}
	if got := parseReadmeNumericRecommendation("top-k: 40\n", []string{"top-k"}); got != "40" {
		t.Fatalf("top-k = %q", got)
	}
	if got := parseReadmeNumericRecommendation(content, []string{"top-p"}); got != "0.9" {
		t.Fatalf("top-p = %q", got)
	}
	if got := parseReadmeNumericRecommendation(content, []string{"repeat penalty"}); got != "1.05" {
		t.Fatalf("repeat penalty = %q", got)
	}
}

func TestNormalizeConfigMigratesCurrentModelToProfile(t *testing.T) {
	t.Parallel()

	cfg := normalizeConfig(config{
		Model:         "/tmp/model.gguf",
		Host:          "127.0.0.1",
		Port:          "8080",
		NGL:           "55",
		Parallel:      "2",
		Threads:       "12",
		ThreadsBatch:  "12",
		CacheTypeK:    "q8_0",
		CacheTypeV:    "q4_0",
		Temp:          "0.7",
		TopK:          "40",
		TopP:          "0.9",
		RepeatPenalty: "1.05",
		StopSequence:  "<end_of_turn>",
		CtxIndex:      6,
		OverflowMode:  "reject",
		SWAFull:       true,
		FlashAttn:     false,
	})

	profile, ok := cfg.Profiles[cfg.Model]
	if !ok {
		t.Fatal("expected migrated profile")
	}
	if profile.Host != "127.0.0.1" || profile.Port != "8080" || profile.NGL != "55" || profile.Parallel != "2" || profile.Threads != "12" || profile.ThreadsBatch != "12" || profile.CacheTypeK != "q8_0" || profile.CacheTypeV != "q4_0" {
		t.Fatalf("unexpected network profile: %+v", profile)
	}
	if profile.Temp != "0.7" || profile.TopK != "40" || profile.TopP != "0.9" || profile.RepeatPenalty != "1.05" {
		t.Fatalf("unexpected sampling profile: %+v", profile)
	}
	if profile.StopSequence != "<end_of_turn>" || profile.CtxIndex != 6 || profile.OverflowMode != "reject" || !profile.SWAFull || profile.FlashAttn {
		t.Fatalf("unexpected profile flags: %+v", profile)
	}
}

func TestHealthCheckBaseURL(t *testing.T) {
	t.Parallel()

	if got := healthCheckBaseURL("0.0.0.0", "11434"); got != "http://127.0.0.1:11434" {
		t.Fatalf("base url = %q", got)
	}
	if got := healthCheckBaseURL("127.0.0.1", "8080"); got != "http://127.0.0.1:8080" {
		t.Fatalf("base url = %q", got)
	}
}

func TestTryStartupHealthCheck(t *testing.T) {
	t.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"test-model"}]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer server.Close()

	lines, err := tryStartupHealthCheck(server.Client(), server.URL)
	if err != nil {
		t.Fatalf("health check: %v", err)
	}
	if len(lines) < 3 {
		t.Fatalf("expected detailed lines, got %v", lines)
	}
}

func TestShellQuote(t *testing.T) {
	t.Parallel()

	got := shellQuote("a'b")
	if got != "'a'\"'\"'b'" {
		t.Fatalf("quoted = %q", got)
	}
}

func TestExportStartCommandWritesTemplateFile(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)

	m := initialModel()
	m.inputs.model.SetValue(filepath.Join(home, "model.gguf"))
	m.inputs.host.SetValue("0.0.0.0")
	m.inputs.port.SetValue("11434")
	m.inputs.ngl.SetValue("99")
	m.metadata.ChatTemplate = "template-body"

	command, templatePath, err := m.exportStartCommand()
	if err != nil {
		t.Fatalf("export start command: %v", err)
	}
	if templatePath == "" {
		t.Fatal("expected template path")
	}
	content, err := os.ReadFile(templatePath)
	if err != nil {
		t.Fatalf("read template file: %v", err)
	}
	if string(content) != "template-body" {
		t.Fatalf("template content = %q", string(content))
	}
	if !strings.Contains(command, "--chat-template-file") {
		t.Fatalf("command = %q", command)
	}
}

func TestExportCurlCommandIncludesStop(t *testing.T) {
	t.Parallel()

	m := initialModel()
	m.inputs.model.SetValue("/tmp/model.gguf")
	m.inputs.host.SetValue("0.0.0.0")
	m.inputs.port.SetValue("11434")
	m.inputs.stopSequence.SetValue("<end_of_turn>")
	m.inputs.temperature.SetValue("0.7")
	m.inputs.topK.SetValue("40")
	m.inputs.topP.SetValue("0.9")
	m.inputs.repeatPenalty.SetValue("1.05")

	command := m.exportCurlCommand()
	if !strings.Contains(command, "/v1/chat/completions") || !strings.Contains(command, "<end_of_turn>") {
		t.Fatalf("curl command = %q", command)
	}
}

func TestValidateInputsValid(t *testing.T) {
	t.Parallel()

	modelPath := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(modelPath, []byte("gguf"), 0o644); err != nil {
		t.Fatalf("write model: %v", err)
	}

	m := initialModel()
	m.inputs.model.SetValue(modelPath)
	m.inputs.host.SetValue("0.0.0.0")
	m.inputs.port.SetValue("11434")
	m.inputs.ngl.SetValue("auto")
	m.inputs.parallel.SetValue("auto")
	m.inputs.threads.SetValue("auto")
	m.inputs.threadsBatch.SetValue("auto")
	m.inputs.temperature.SetValue("0.7")
	m.inputs.topK.SetValue("40")
	m.inputs.topP.SetValue("0.9")
	m.inputs.repeatPenalty.SetValue("1.05")

	if err := m.validateInputs(); err != nil {
		t.Fatalf("validate inputs: %v", err)
	}
}

func TestValidateInputsRejectsBadPort(t *testing.T) {
	t.Parallel()

	modelPath := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(modelPath, []byte("gguf"), 0o644); err != nil {
		t.Fatalf("write model: %v", err)
	}

	m := initialModel()
	m.inputs.model.SetValue(modelPath)
	m.inputs.host.SetValue("0.0.0.0")
	m.inputs.port.SetValue("70000")
	m.inputs.ngl.SetValue("99")

	err := m.validateInputs()
	if err == nil || !strings.Contains(err.Error(), "端口") {
		t.Fatalf("expected port error, got %v", err)
	}
}

func TestValidateInputsRejectsBadTopP(t *testing.T) {
	t.Parallel()

	modelPath := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(modelPath, []byte("gguf"), 0o644); err != nil {
		t.Fatalf("write model: %v", err)
	}

	m := initialModel()
	m.inputs.model.SetValue(modelPath)
	m.inputs.host.SetValue("0.0.0.0")
	m.inputs.port.SetValue("11434")
	m.inputs.ngl.SetValue("99")
	m.inputs.topP.SetValue("1.5")

	err := m.validateInputs()
	if err == nil || !strings.Contains(err.Error(), "Top-P") {
		t.Fatalf("expected top-p error, got %v", err)
	}
}

func TestValidateInputsRejectsBadTopK(t *testing.T) {
	t.Parallel()

	modelPath := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(modelPath, []byte("gguf"), 0o644); err != nil {
		t.Fatalf("write model: %v", err)
	}

	m := initialModel()
	m.inputs.model.SetValue(modelPath)
	m.inputs.host.SetValue("0.0.0.0")
	m.inputs.port.SetValue("11434")
	m.inputs.ngl.SetValue("99")
	m.inputs.topK.SetValue("-2")

	err := m.validateInputs()
	if err == nil || !strings.Contains(err.Error(), "Top-K") {
		t.Fatalf("expected top-k error, got %v", err)
	}
}

func TestValidateInputsRejectsBadParallel(t *testing.T) {
	t.Parallel()

	modelPath := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(modelPath, []byte("gguf"), 0o644); err != nil {
		t.Fatalf("write model: %v", err)
	}

	m := initialModel()
	m.inputs.model.SetValue(modelPath)
	m.inputs.host.SetValue("0.0.0.0")
	m.inputs.port.SetValue("11434")
	m.inputs.ngl.SetValue("auto")
	m.inputs.parallel.SetValue("0")

	err := m.validateInputs()
	if err == nil || !strings.Contains(err.Error(), "并发预测") {
		t.Fatalf("expected parallel error, got %v", err)
	}
}

func TestValidateInputsRejectsBadThreads(t *testing.T) {
	t.Parallel()

	modelPath := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(modelPath, []byte("gguf"), 0o644); err != nil {
		t.Fatalf("write model: %v", err)
	}

	m := initialModel()
	m.inputs.model.SetValue(modelPath)
	m.inputs.host.SetValue("0.0.0.0")
	m.inputs.port.SetValue("11434")
	m.inputs.ngl.SetValue("auto")
	m.inputs.parallel.SetValue("auto")
	m.inputs.threads.SetValue("0")

	err := m.validateInputs()
	if err == nil || !strings.Contains(err.Error(), "CPU线程") {
		t.Fatalf("expected threads error, got %v", err)
	}
}

func TestValidateInputsRejectsBadCacheType(t *testing.T) {
	t.Parallel()

	modelPath := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(modelPath, []byte("gguf"), 0o644); err != nil {
		t.Fatalf("write model: %v", err)
	}

	m := initialModel()
	m.inputs.model.SetValue(modelPath)
	m.inputs.host.SetValue("0.0.0.0")
	m.inputs.port.SetValue("11434")
	m.inputs.cacheTypeK.SetValue("badtype")

	err := m.validateInputs()
	if err == nil || !strings.Contains(err.Error(), "Cache Type K") {
		t.Fatalf("expected cache type error, got %v", err)
	}
}

func TestInferQuantLabel(t *testing.T) {
	t.Parallel()

	if got := inferQuantLabel("/tmp/model-Q8_0.gguf"); got != "Q8_0" {
		t.Fatalf("quant = %q", got)
	}
}

func TestIsMMProjFile(t *testing.T) {
	t.Parallel()

	if !isMMProjFile("/tmp/mmproj-BF16.gguf") {
		t.Fatal("expected mmproj file")
	}
	if isMMProjFile("/tmp/model-Q6_K.gguf") {
		t.Fatal("did not expect normal model to be mmproj")
	}
}

func TestMatchMMProjForModelPrefersSameDir(t *testing.T) {
	t.Parallel()

	modelPath := "/tmp/repo/model-Q6_K.gguf"
	mmproj := matchMMProjForModel(modelPath, []string{
		"/tmp/other/mmproj-BF16.gguf",
		"/tmp/repo/mmproj-BF16.gguf",
	})
	if mmproj != "/tmp/repo/mmproj-BF16.gguf" {
		t.Fatalf("mmproj = %q", mmproj)
	}
}

func TestRiskWarningsHighRisk(t *testing.T) {
	t.Parallel()

	m := initialModel()
	m.inputs.ngl.SetValue("99")
	m.ctxIndex = len(ctxSizes) - 1
	m.metadata.FileSizeBytes = 32 * (1 << 30)
	m.metadata.QuantLabel = "Q8_0"

	warnings := m.riskWarnings()
	if len(warnings) == 0 {
		t.Fatal("expected warnings")
	}
	joined := strings.Join(warnings, " | ")
	if !strings.Contains(joined, "高风险") {
		t.Fatalf("warnings = %q", joined)
	}
}

func TestAutoRecommendedNGL(t *testing.T) {
	t.Parallel()

	meta := modelMetadata{FileSizeBytes: 24 * (1 << 30)}
	if got := autoRecommendedNGL(meta, 65536, 128*(1<<30)); got != 80 {
		t.Fatalf("ngl = %d", got)
	}
}

func TestAutoRecommendedParallel(t *testing.T) {
	t.Parallel()

	meta := modelMetadata{FileSizeBytes: 24 * (1 << 30)}
	if got := autoRecommendedParallel(meta, 65536); got != 1 {
		t.Fatalf("parallel = %d", got)
	}
}

func TestAutoRecommendedThreads(t *testing.T) {
	t.Parallel()

	if got := autoRecommendedThreads(16, 99); got != 12 {
		t.Fatalf("threads = %d", got)
	}
	if got := autoRecommendedThreadsBatch(12); got != 12 {
		t.Fatalf("threads batch = %d", got)
	}
}

func TestResolveCacheType(t *testing.T) {
	t.Parallel()

	if got := resolveCacheType("auto"); got != "f16" {
		t.Fatalf("cache type = %q", got)
	}
	if got := resolveCacheType("Q8_0"); got != "q8_0" {
		t.Fatalf("cache type = %q", got)
	}
}

func TestEstimatedKVCacheGiB(t *testing.T) {
	t.Parallel()

	m := initialModel()
	m.metadata.BlockCount = 40
	m.metadata.HeadCount = 8
	m.metadata.KVHeadCount = 4
	m.metadata.KeyLength = 256
	m.metadata.ValueLength = 256
	m.ctxIndex = 4 // 32768
	m.inputs.parallel.SetValue("2")
	m.inputs.cacheTypeK.SetValue("q8_0")
	m.inputs.cacheTypeV.SetValue("q4_0")

	if got := m.estimatedKVCacheGiB(); got <= 0 {
		t.Fatalf("expected kv cache estimate, got %.4f", got)
	}
}

func TestAutoAssignPortSkipsBusyPort(t *testing.T) {
	t.Parallel()

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	defer ln.Close()
	busyPort := ln.Addr().(*net.TCPAddr).Port

	m := initialModel()
	m.inputs.host.SetValue("127.0.0.1")
	m.inputs.port.SetValue(strconv.Itoa(busyPort))

	allocated, changed, err := m.autoAssignPort()
	if err != nil {
		t.Fatalf("auto assign port: %v", err)
	}
	if !changed {
		t.Fatal("expected port to change")
	}
	if allocated == strconv.Itoa(busyPort) {
		t.Fatalf("allocated busy port: %s", allocated)
	}
}

func TestValidateRequiredFileRejectsMMProj(t *testing.T) {
	t.Parallel()

	path := filepath.Join(t.TempDir(), "mmproj-BF16.gguf")
	if err := os.WriteFile(path, []byte("gguf"), 0o644); err != nil {
		t.Fatalf("write mmproj: %v", err)
	}
	if err := validateRequiredFile(path); err == nil || !strings.Contains(err.Error(), "mmproj") {
		t.Fatalf("expected mmproj error, got %v", err)
	}
}

func TestBuildCommandIncludesMMProj(t *testing.T) {
	t.Parallel()

	m := initialModel()
	m.inputs.model.SetValue("/tmp/model.gguf")
	m.inputs.host.SetValue("127.0.0.1")
	m.inputs.port.SetValue("11434")
	m.inputs.ngl.SetValue("0")
	m.inputs.parallel.SetValue("1")
	m.inputs.threads.SetValue("2")
	m.inputs.threadsBatch.SetValue("2")
	m.inputs.cacheTypeK.SetValue("q8_0")
	m.inputs.cacheTypeV.SetValue("q4_0")
	m.overflowMode = "reject"
	m.currentMMProjPath = "/tmp/mmproj-BF16.gguf"

	_, args := m.buildCommand()
	joined := strings.Join(args, " ")
	if !strings.Contains(joined, "--mmproj /tmp/mmproj-BF16.gguf") {
		t.Fatalf("args = %q", joined)
	}
	if !strings.Contains(joined, "--parallel 1") || !strings.Contains(joined, "--no-context-shift") {
		t.Fatalf("args = %q", joined)
	}
	if !strings.Contains(joined, "--cache-type-k q8_0") || !strings.Contains(joined, "--cache-type-v q4_0") {
		t.Fatalf("args = %q", joined)
	}
}

func TestSanitizeLogName(t *testing.T) {
	t.Parallel()

	if got := sanitizeLogName("Foo / Bar.gguf"); got != "foo-bar-gguf" {
		t.Fatalf("sanitized = %q", got)
	}
}

func TestInstanceLogFilePath(t *testing.T) {
	t.Parallel()

	inst := managedInstance{ID: 3, DisplayName: "Foo / Bar.gguf"}
	path := instanceLogFilePath("/tmp/logs", inst, time.Date(2026, 4, 9, 12, 34, 56, 0, time.UTC))
	if !strings.Contains(path, "instance-03-20260409-123456-foo-bar-gguf.log") {
		t.Fatalf("path = %q", path)
	}
}

func TestInstanceLoggerWritesLine(t *testing.T) {
	root := t.TempDir()
	oldWd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	if err := os.Chdir(root); err != nil {
		t.Fatalf("chdir: %v", err)
	}
	defer func() {
		_ = os.Chdir(oldWd)
	}()

	inst := managedInstance{ID: 1, DisplayName: "Test Model"}
	logger, err := newInstanceLogger(inst)
	if err != nil {
		t.Fatalf("new logger: %v", err)
	}
	logger.WriteLine("hello")
	if err := logger.Close(); err != nil {
		t.Fatalf("close logger: %v", err)
	}
	content, err := os.ReadFile(logger.path)
	if err != nil {
		t.Fatalf("read logger file: %v", err)
	}
	if !strings.Contains(string(content), "hello") {
		t.Fatalf("content = %q", string(content))
	}
}

func TestBenchmarkRequestBody(t *testing.T) {
	t.Parallel()

	body := string(benchmarkRequestBody("/tmp/model.gguf"))
	if !strings.Contains(body, `"stream":true`) || !strings.Contains(body, `"include_usage":true`) {
		t.Fatalf("body = %s", body)
	}
}

func TestMeasureTokensPerSecond(t *testing.T) {
	t.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: {\"usage\":{\"completion_tokens\":10}}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer server.Close()

	result, err := measureTokensPerSecond(server.Client(), server.URL, "/tmp/model.gguf")
	if err != nil {
		t.Fatalf("measure tokens: %v", err)
	}
	if result.CompletionTokens != 10 {
		t.Fatalf("completion tokens = %d", result.CompletionTokens)
	}
	if result.TokensPerSecond <= 0 {
		t.Fatalf("tps = %f", result.TokensPerSecond)
	}
}

func TestFormatBenchmarkStatus(t *testing.T) {
	t.Parallel()

	status := formatBenchmarkStatus(benchmarkMeasurement{ColdStart: time.Second, TTFT: 2 * time.Second, TokensPerSecond: 12.5})
	if !strings.Contains(status, "12.5 tok/s") || !strings.Contains(status, "冷启动") {
		t.Fatalf("status = %q", status)
	}
}

func TestRunningInstanceIDs(t *testing.T) {
	t.Parallel()

	m := initialModel()
	m.instances = []managedInstance{
		{ID: 1, cmd: &exec.Cmd{}},
		{ID: 2, cmd: nil},
		{ID: 3, cmd: &exec.Cmd{}},
	}
	ids := m.runningInstanceIDs()
	if len(ids) != 2 || ids[0] != 1 || ids[1] != 3 {
		t.Fatalf("ids = %v", ids)
	}
}

func TestAppendBenchmarkSummary(t *testing.T) {
	t.Parallel()

	m := initialModel()
	m.instances = []managedInstance{
		{ID: 1, DisplayName: "Model A"},
		{ID: 2, DisplayName: "Model B"},
	}
	m.benchmarkResults[1] = benchmarkMeasurement{ColdStart: time.Second, TTFT: 2 * time.Second, TokensPerSecond: 10}
	m.benchmarkResults[2] = benchmarkMeasurement{ColdStart: 2 * time.Second, TTFT: 3 * time.Second, TokensPerSecond: 20}
	m.appendBenchmarkSummary()
	joined := strings.Join(m.logLines, "\n")
	if !strings.Contains(joined, "批量测速汇总排行") || !strings.Contains(joined, "1. 实例#2") {
		t.Fatalf("summary = %q", joined)
	}
}

func TestMakeWorkflowName(t *testing.T) {
	t.Parallel()

	name := makeWorkflowName([]managedInstance{{ModelPath: "/tmp/foo/bar/model-q6_k.gguf"}}, time.Date(2026, 4, 10, 8, 9, 10, 0, time.UTC))
	if !strings.Contains(name, "model-q6-k-20260410-080910") {
		t.Fatalf("name = %q", name)
	}
}

func TestSaveCurrentInstancesAsWorkflow(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)

	m := initialModel()
	m.instances = []managedInstance{{
		ID:        1,
		ModelPath: "/tmp/model.gguf",
		Spec:      LaunchSpec{ModelPath: "/tmp/model.gguf", Host: "127.0.0.1", Port: "11434"},
		cmd:       &exec.Cmd{},
	}}
	name, err := m.saveCurrentInstancesAsWorkflow()
	if err != nil {
		t.Fatalf("save workflow: %v", err)
	}
	if name == "" || len(m.cfg.Workflows) != 1 {
		t.Fatalf("name=%q workflows=%d", name, len(m.cfg.Workflows))
	}
}

func TestPlaygroundRequestBodyInheritsParams(t *testing.T) {
	t.Parallel()

	spec := LaunchSpec{
		ModelPath:     "/tmp/model.gguf",
		StopSequence:  "<end_of_turn>",
		Temperature:   "0.7",
		TopK:          "40",
		TopP:          "0.9",
		RepeatPenalty: "1.05",
	}
	body := string(playgroundRequestBody(spec, "hello"))
	if !strings.Contains(body, `"top_k":40`) || !strings.Contains(body, `"repeat_penalty":1.05`) || !strings.Contains(body, `<end_of_turn>`) {
		t.Fatalf("body = %s", body)
	}
}

func TestSendPlaygroundRequest(t *testing.T) {
	t.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"Hello from playground"}}]}`))
	}))
	defer server.Close()

	spec := LaunchSpec{ModelPath: "/tmp/model.gguf"}
	content, latency, err := sendPlaygroundRequest(server.Client(), server.URL, spec, "hi")
	if err != nil {
		t.Fatalf("playground request: %v", err)
	}
	if content != "Hello from playground" {
		t.Fatalf("content = %q", content)
	}
	if latency <= 0 {
		t.Fatalf("latency = %v", latency)
	}
}

func TestCleanupOldLogFiles(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	oldFile := filepath.Join(dir, "old.log")
	newFile := filepath.Join(dir, "new.log")
	if err := os.WriteFile(oldFile, []byte("old"), 0o644); err != nil {
		t.Fatalf("write old log: %v", err)
	}
	if err := os.WriteFile(newFile, []byte("new"), 0o644); err != nil {
		t.Fatalf("write new log: %v", err)
	}
	now := time.Date(2026, 4, 10, 12, 0, 0, 0, time.UTC)
	oldTime := now.Add(-8 * 24 * time.Hour)
	newTime := now.Add(-2 * 24 * time.Hour)
	if err := os.Chtimes(oldFile, oldTime, oldTime); err != nil {
		t.Fatalf("chtimes old: %v", err)
	}
	if err := os.Chtimes(newFile, newTime, newTime); err != nil {
		t.Fatalf("chtimes new: %v", err)
	}

	cleanupOldLogFiles(dir, now, 7)

	if _, err := os.Stat(oldFile); !os.IsNotExist(err) {
		t.Fatalf("expected old log removed, got %v", err)
	}
	if _, err := os.Stat(newFile); err != nil {
		t.Fatalf("expected new log kept, got %v", err)
	}
}

func buildTestGGUF(t *testing.T) []byte {
	t.Helper()

	var buf bytes.Buffer
	write := func(value any) {
		if err := binary.Write(&buf, binary.LittleEndian, value); err != nil {
			t.Fatalf("binary write: %v", err)
		}
	}
	writeString := func(value string) {
		write(uint64(len(value)))
		if _, err := buf.WriteString(value); err != nil {
			t.Fatalf("write string: %v", err)
		}
	}

	buf.WriteString("GGUF")
	write(uint32(3))
	write(uint64(0))
	write(uint64(3))

	writeString("general.architecture")
	write(uint32(ggufTypeString))
	writeString("gemma4")

	writeString("gemma4.context_length")
	write(uint32(ggufTypeUint32))
	write(uint32(262144))

	writeString("tokenizer.chat_template")
	write(uint32(ggufTypeString))
	writeString("chat-template")

	return buf.Bytes()
}
