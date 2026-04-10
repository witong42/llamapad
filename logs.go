package main

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

type instanceLogger struct {
	path   string
	file   *os.File
	writer *bufio.Writer
	mu     sync.Mutex
}

const logRetentionDays = 7

func logsDirPath() string {
	wd, err := os.Getwd()
	if err == nil {
		return filepath.Join(wd, "logs")
	}
	return filepath.Join(configRootPath(), "logs")
}

func sanitizeLogName(value string) string {
	value = strings.TrimSpace(strings.ToLower(value))
	if value == "" {
		return "instance"
	}
	var b strings.Builder
	lastDash := false
	for _, r := range value {
		isSafe := (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9')
		if isSafe {
			b.WriteRune(r)
			lastDash = false
			continue
		}
		if !lastDash {
			b.WriteByte('-')
			lastDash = true
		}
	}
	name := strings.Trim(b.String(), "-")
	if name == "" {
		return "instance"
	}
	return name
}

func instanceLogFilePath(baseDir string, inst managedInstance, now time.Time) string {
	name := sanitizeLogName(inst.DisplayName)
	stamp := now.Format("20060102-150405")
	return filepath.Join(baseDir, fmt.Sprintf("instance-%02d-%s-%s.log", inst.ID, stamp, name))
}

func newInstanceLogger(inst managedInstance) (*instanceLogger, error) {
	dir := logsDirPath()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	cleanupOldLogFiles(dir, time.Now(), logRetentionDays)
	path := instanceLogFilePath(dir, inst, time.Now())
	file, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, err
	}
	logger := &instanceLogger{
		path:   path,
		file:   file,
		writer: bufio.NewWriterSize(file, 32*1024),
	}
	return logger, nil
}

func cleanupOldLogFiles(dir string, now time.Time, retentionDays int) {
	if retentionDays <= 0 {
		return
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	cutoff := now.Add(-time.Duration(retentionDays) * 24 * time.Hour)
	type candidate struct {
		path string
		mod  time.Time
	}
	var candidates []candidate
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(strings.ToLower(entry.Name()), ".log") {
			continue
		}
		fullPath := filepath.Join(dir, entry.Name())
		info, err := entry.Info()
		if err != nil {
			continue
		}
		candidates = append(candidates, candidate{path: fullPath, mod: info.ModTime()})
	}
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].mod.Before(candidates[j].mod)
	})
	for _, item := range candidates {
		if item.mod.Before(cutoff) {
			_ = os.Remove(item.path)
		}
	}
}

func (l *instanceLogger) WriteLine(line string) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	_, _ = l.writer.WriteString(line + "\n")
	_ = l.writer.Flush()
}

func (l *instanceLogger) Close() error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	_ = l.writer.Flush()
	return l.file.Close()
}
