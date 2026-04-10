package main

import (
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
)

type discoveredModel struct {
	path       string
	display    string
	mmprojPath string
}

func hfCacheDir() string {
	if v := os.Getenv("LLAMA_CACHE"); v != "" {
		return v
	}
	if v := os.Getenv("HF_HUB_CACHE"); v != "" {
		return v
	}
	if v := os.Getenv("HUGGINGFACE_HUB_CACHE"); v != "" {
		return v
	}
	if v := os.Getenv("HF_HOME"); v != "" {
		return filepath.Join(v, "hub")
	}
	if v := os.Getenv("XDG_CACHE_HOME"); v != "" {
		return filepath.Join(v, "huggingface", "hub")
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".cache", "huggingface", "hub")
}

func llamaCacheDir() string {
	if v := os.Getenv("LLAMA_CACHE"); v != "" {
		return v
	}
	home, _ := os.UserHomeDir()
	if runtime.GOOS == "darwin" {
		return filepath.Join(home, "Library", "Caches", "llama.cpp")
	}
	return filepath.Join(home, ".cache", "llama.cpp")
}

func scanGGUF(dir string, seen map[string]bool) []discoveredModel {
	var models []discoveredModel
	_ = filepath.Walk(dir, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return nil
		}
		name := info.Name()
		if info.Mode()&os.ModeSymlink != 0 {
			resolved, err := filepath.EvalSymlinks(path)
			if err != nil {
				return nil
			}
			info, err = os.Stat(resolved)
			if err != nil {
				return nil
			}
		}
		if info.IsDir() {
			return nil
		}
		if !strings.HasSuffix(strings.ToLower(name), ".gguf") {
			return nil
		}
		real, err := filepath.EvalSymlinks(path)
		if err != nil {
			real = path
		}
		if seen[real] {
			return nil
		}
		seen[real] = true
		models = append(models, discoveredModel{
			path:    path,
			display: formatModelName(path, dir),
		})
		return nil
	})
	return models
}

func isMMProjFile(path string) bool {
	name := strings.ToLower(filepath.Base(path))
	return strings.HasSuffix(name, ".gguf") && strings.Contains(name, "mmproj")
}

func matchMMProjForModel(modelPath string, mmprojPaths []string) string {
	if len(mmprojPaths) == 0 {
		return ""
	}
	modelDir := filepath.Dir(modelPath)
	bestPath := ""
	bestScore := -1
	for _, mmprojPath := range mmprojPaths {
		score := 0
		if filepath.Dir(mmprojPath) == modelDir {
			score += 100
		}
		modelName := strings.ToLower(filepath.Base(modelPath))
		projName := strings.ToLower(filepath.Base(mmprojPath))
		for _, token := range []string{"qwen", "llava", "gemma", "vision", "vl", "claude"} {
			if strings.Contains(modelName, token) && strings.Contains(projName, token) {
				score += 5
			}
		}
		if score > bestScore {
			bestScore = score
			bestPath = mmprojPath
		}
	}
	if bestScore <= 0 {
		return ""
	}
	return bestPath
}

func inferMMProjForPath(path string, discovered []discoveredModel) string {
	for _, model := range discovered {
		if model.path == path {
			return model.mmprojPath
		}
	}
	mmprojPaths := collectMMProjPaths(discovered)
	if len(mmprojPaths) == 0 {
		entries, _ := filepath.Glob(filepath.Join(filepath.Dir(path), "*.gguf"))
		for _, entry := range entries {
			if isMMProjFile(entry) {
				mmprojPaths = append(mmprojPaths, entry)
			}
		}
	}
	return matchMMProjForModel(path, mmprojPaths)
}

func collectMMProjPaths(models []discoveredModel) []string {
	var mmprojPaths []string
	for _, model := range models {
		if isMMProjFile(model.path) {
			mmprojPaths = append(mmprojPaths, model.path)
		}
	}
	return mmprojPaths
}

func formatModelName(path, baseDir string) string {
	rel, err := filepath.Rel(baseDir, path)
	if err != nil {
		return filepath.Base(path)
	}
	parts := strings.Split(rel, string(filepath.Separator))
	if len(parts) >= 1 && strings.HasPrefix(parts[0], "models--") {
		repoStr := strings.TrimPrefix(parts[0], "models--")
		repoStr = strings.ReplaceAll(repoStr, "--", "/")
		return repoStr + " / " + filepath.Base(path)
	}
	return rel
}

func discoverModels() []discoveredModel {
	seen := make(map[string]bool)
	var all []discoveredModel

	hfDir := hfCacheDir()
	all = append(all, scanGGUF(hfDir, seen)...)

	llDir := llamaCacheDir()
	if llDir != hfDir {
		all = append(all, scanGGUF(llDir, seen)...)
	}

	home, _ := os.UserHomeDir()
	userModels := filepath.Join(home, "models")
	if info, err := os.Stat(userModels); err == nil && info.IsDir() {
		all = append(all, scanGGUF(userModels, seen)...)
	}

	lmStudioModels := filepath.Join(home, ".lmstudio", "models")
	if info, err := os.Stat(lmStudioModels); err == nil && info.IsDir() {
		all = append(all, scanGGUF(lmStudioModels, seen)...)
	}

	mmprojPaths := collectMMProjPaths(all)
	filtered := make([]discoveredModel, 0, len(all))
	for _, model := range all {
		if isMMProjFile(model.path) {
			continue
		}
		model.mmprojPath = matchMMProjForModel(model.path, mmprojPaths)
		filtered = append(filtered, model)
	}

	sort.Slice(filtered, func(i, j int) bool {
		return strings.ToLower(filtered[i].display) < strings.ToLower(filtered[j].display)
	})
	return filtered
}
