package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"

	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
)

// --- Config persistence ---

const configDir = ".config/llamapad"
const configFile = "config.json"

type config struct {
	Model     string   `json:"model"`
	Host      string   `json:"host"`
	Port      string   `json:"port"`
	NGL       string   `json:"ngl"`
	CtxIndex  int      `json:"ctx_index"`
	SWAFull   bool     `json:"swa_full"`
	FlashAttn bool     `json:"flash_attn"`
	Favorites []string `json:"favorites"`
}

var ctxSizes = []int{2048, 4096, 8192, 16384, 32768, 65536, 131072}

func configPath() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, configDir, configFile)
}

func loadConfig() config {
	cfg := config{
		Host:      "0.0.0.0",
		Port:      "11434",
		NGL:       "99",
		CtxIndex:  4, // 32768
		SWAFull:   false,
		FlashAttn: true,
	}
	data, err := os.ReadFile(configPath())
	if err != nil {
		return cfg
	}
	_ = json.Unmarshal(data, &cfg)
	return cfg
}

func saveConfig(cfg config) {
	p := configPath()
	_ = os.MkdirAll(filepath.Dir(p), 0o755)
	data, _ := json.MarshalIndent(cfg, "", "  ")
	_ = os.WriteFile(p, data, 0o644)
}

// --- Model discovery ---

type discoveredModel struct {
	path    string
	display string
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

	sort.Slice(all, func(i, j int) bool {
		return strings.ToLower(all[i].display) < strings.ToLower(all[j].display)
	})
	return all
}

// --- Messages ---

type logLineMsg string
type processExitMsg struct{ err error }
type modelsScannedMsg struct{ models []discoveredModel }

// --- Focus fields ---

const (
	fieldModel = iota
	fieldHost
	fieldPort
	fieldNGL
	fieldCtx
	fieldSWAFull
	fieldFlashAttn
	fieldLaunch
	fieldStop
	fieldCount
)

// --- Styles ---

var (
	titleStyle    = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("39"))
	labelStyle    = lipgloss.NewStyle().Width(16).Foreground(lipgloss.Color("245"))
	activeLabel   = lipgloss.NewStyle().Width(16).Foreground(lipgloss.Color("39")).Bold(true)
	toggleOn      = lipgloss.NewStyle().Foreground(lipgloss.Color("42")).Bold(true)
	toggleOff     = lipgloss.NewStyle().Foreground(lipgloss.Color("241"))
	btnStyle      = lipgloss.NewStyle().Padding(0, 2).Background(lipgloss.Color("236")).Foreground(lipgloss.Color("252"))
	btnActive     = lipgloss.NewStyle().Padding(0, 2).Background(lipgloss.Color("39")).Foreground(lipgloss.Color("0")).Bold(true)
	btnDanger     = lipgloss.NewStyle().Padding(0, 2).Background(lipgloss.Color("196")).Foreground(lipgloss.Color("0")).Bold(true)
	btnDisabled   = lipgloss.NewStyle().Padding(0, 2).Background(lipgloss.Color("236")).Foreground(lipgloss.Color("240"))
	statusRunning = lipgloss.NewStyle().Foreground(lipgloss.Color("42")).Bold(true)
	statusStopped = lipgloss.NewStyle().Foreground(lipgloss.Color("241"))
	errorStyle    = lipgloss.NewStyle().Foreground(lipgloss.Color("196")).Bold(true)
	logBorder     = lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).BorderForeground(lipgloss.Color("236"))
	helpStyle     = lipgloss.NewStyle().Foreground(lipgloss.Color("241"))
	favStyle      = lipgloss.NewStyle().Foreground(lipgloss.Color("214"))
	hintStyle     = lipgloss.NewStyle().Foreground(lipgloss.Color("241")).Italic(true)
)

// --- Model ---

type model struct {
	inputs    [4]textinput.Model // model, host, port, ngl
	ctxIndex  int
	swaFull   bool
	flashAttn bool
	focus     int
	viewport  viewport.Model
	logLines  []string
	running   bool
	cmd       *exec.Cmd
	mu        sync.Mutex
	err       string
	width     int
	height    int
	program   *tea.Program
	favorites []string
	showFavs  bool
	favCursor int

	// Autoloaded models
	localModels   []discoveredModel
	modelIndex    int  // -1 = custom/typed, 0..n = index into localModels
	modelsLoading bool
}

func initialModel() *model {
	cfg := loadConfig()

	mkInput := func(placeholder, value string) textinput.Model {
		ti := textinput.New()
		ti.Placeholder = placeholder
		ti.SetValue(value)
		ti.CharLimit = 256
		return ti
	}

	m := &model{
		inputs: [4]textinput.Model{
			mkInput("model path (up/down to browse local models)", cfg.Model),
			mkInput("0.0.0.0", cfg.Host),
			mkInput("11434", cfg.Port),
			mkInput("99", cfg.NGL),
		},
		ctxIndex:   cfg.CtxIndex,
		swaFull:    cfg.SWAFull,
		flashAttn:  cfg.FlashAttn,
		focus:      fieldModel,
		favorites:  cfg.Favorites,
		modelIndex: -1,
	}
	m.inputs[0].Width = 60
	m.inputs[1].Width = 20
	m.inputs[2].Width = 10
	m.inputs[3].Width = 10
	m.inputs[0].Focus()
	return m
}

func (m *model) Init() tea.Cmd {
	return tea.Batch(textinput.Blink, tea.WindowSize(), m.scanModelsCmd())
}

func (m *model) scanModelsCmd() tea.Cmd {
	m.modelsLoading = true
	return func() tea.Msg {
		return modelsScannedMsg{models: discoverModels()}
	}
}

// syncModelIndex sets modelIndex to match current input value, or -1 if no match.
func (m *model) syncModelIndex() {
	val := m.inputs[0].Value()
	for i, dm := range m.localModels {
		if dm.path == val {
			m.modelIndex = i
			return
		}
	}
	m.modelIndex = -1
}

func (m *model) currentConfig() config {
	return config{
		Model:     m.inputs[0].Value(),
		Host:      m.inputs[1].Value(),
		Port:      m.inputs[2].Value(),
		NGL:       m.inputs[3].Value(),
		CtxIndex:  m.ctxIndex,
		SWAFull:   m.swaFull,
		FlashAttn: m.flashAttn,
		Favorites: m.favorites,
	}
}

func (m *model) addFavorite() {
	val := m.inputs[0].Value()
	if val == "" {
		return
	}
	for _, f := range m.favorites {
		if f == val {
			return
		}
	}
	m.favorites = append(m.favorites, val)
	saveConfig(m.currentConfig())
}

func (m *model) removeFavorite(idx int) {
	if idx < 0 || idx >= len(m.favorites) {
		return
	}
	m.favorites = append(m.favorites[:idx], m.favorites[idx+1:]...)
	saveConfig(m.currentConfig())
}

func (m *model) focusInput() {
	for i := range m.inputs {
		m.inputs[i].Blur()
	}
	if m.focus >= 0 && m.focus < len(m.inputs) {
		m.inputs[m.focus].Focus()
	}
}

func (m *model) buildCommand() (string, []string) {
	bin := "llama-server"
	args := []string{
		"--model", m.inputs[0].Value(),
		"--host", m.inputs[1].Value(),
		"--port", m.inputs[2].Value(),
		"-ngl", m.inputs[3].Value(),
		"-c", strconv.Itoa(ctxSizes[m.ctxIndex]),
	}
	if m.swaFull {
		args = append(args, "--swa-full")
	}
	if m.flashAttn {
		args = append(args, "--flash-attn", "on")
	}
	return bin, args
}

func (m *model) launch() tea.Cmd {
	bin, args := m.buildCommand()

	if _, err := exec.LookPath(bin); err != nil {
		m.err = "llama-server not found in PATH"
		return nil
	}

	if m.inputs[0].Value() == "" {
		m.err = "Model cannot be empty"
		return nil
	}

	m.err = ""
	m.logLines = []string{}
	m.running = true

	cmd := exec.Command(bin, args...)
	m.cmd = cmd

	saveConfig(m.currentConfig())
	m.addFavorite()

	stdout, _ := cmd.StdoutPipe()
	stderr, _ := cmd.StderrPipe()

	if err := cmd.Start(); err != nil {
		m.running = false
		m.err = fmt.Sprintf("Failed to start: %s", err)
		return nil
	}

	cmdLine := fmt.Sprintf("$ %s %s", bin, strings.Join(args, " "))
	m.logLines = append(m.logLines, cmdLine, "")

	p := m.program

	go func() {
		scanner := bufio.NewScanner(stdout)
		scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
		for scanner.Scan() {
			if p != nil {
				p.Send(logLineMsg(scanner.Text()))
			}
		}
	}()

	go func() {
		scanner := bufio.NewScanner(stderr)
		scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
		for scanner.Scan() {
			if p != nil {
				p.Send(logLineMsg(scanner.Text()))
			}
		}
	}()

	go func() {
		err := cmd.Wait()
		if p != nil {
			p.Send(processExitMsg{err: err})
		}
	}()

	return nil
}

func (m *model) stop() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cmd != nil && m.cmd.Process != nil {
		_ = m.cmd.Process.Signal(syscall.SIGINT)
	}
}

func (m *model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	var cmds []tea.Cmd

	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = msg.Width
		m.height = msg.Height
		logHeight := m.height - 18
		if logHeight < 4 {
			logHeight = 4
		}
		logWidth := m.width - 4
		if logWidth < 20 {
			logWidth = 20
		}
		m.viewport = viewport.New(logWidth, logHeight)
		m.viewport.SetContent(strings.Join(m.logLines, "\n"))
		m.viewport.GotoBottom()
		return m, nil

	case logLineMsg:
		m.logLines = append(m.logLines, string(msg))
		m.viewport.SetContent(strings.Join(m.logLines, "\n"))
		m.viewport.GotoBottom()
		return m, nil

	case processExitMsg:
		m.running = false
		m.cmd = nil
		exitMsg := "Process exited"
		if msg.err != nil {
			exitMsg = fmt.Sprintf("Process exited: %s", msg.err)
		}
		m.logLines = append(m.logLines, "", exitMsg)
		m.viewport.SetContent(strings.Join(m.logLines, "\n"))
		m.viewport.GotoBottom()
		return m, nil

	case modelsScannedMsg:
		m.modelsLoading = false
		m.localModels = msg.models
		m.syncModelIndex()
		return m, nil

	case tea.KeyMsg:
		key := msg.String()

		// Global keys
		switch key {
		case "ctrl+c":
			if m.running {
				m.stop()
			}
			saveConfig(m.currentConfig())
			return m, tea.Quit
		case "esc":
			if m.showFavs {
				m.showFavs = false
				return m, nil
			}
		}

		// Favorites overlay
		if m.showFavs {
			switch key {
			case "up", "k":
				if m.favCursor > 0 {
					m.favCursor--
				}
			case "down", "j":
				if m.favCursor < len(m.favorites)-1 {
					m.favCursor++
				}
			case "enter":
				if m.favCursor < len(m.favorites) {
					m.inputs[0].SetValue(m.favorites[m.favCursor])
					m.syncModelIndex()
					m.showFavs = false
				}
			case "d", "backspace":
				m.removeFavorite(m.favCursor)
				if m.favCursor >= len(m.favorites) && m.favCursor > 0 {
					m.favCursor--
				}
				if len(m.favorites) == 0 {
					m.showFavs = false
				}
			}
			return m, nil
		}

		// Model field: up/down cycle through discovered models
		if m.focus == fieldModel && len(m.localModels) > 0 {
			switch key {
			case "up":
				if m.modelIndex <= 0 {
					m.modelIndex = len(m.localModels) - 1
				} else {
					m.modelIndex--
				}
				m.inputs[0].SetValue(m.localModels[m.modelIndex].path)
				return m, nil
			case "down":
				if m.modelIndex >= len(m.localModels)-1 {
					m.modelIndex = 0
				} else {
					m.modelIndex++
				}
				m.inputs[0].SetValue(m.localModels[m.modelIndex].path)
				return m, nil
			}
		}

		// Form navigation
		switch key {
		case "tab":
			m.focus++
			if m.focus >= fieldCount {
				m.focus = 0
			}
			m.focusInput()
			return m, nil
		case "shift+tab":
			m.focus--
			if m.focus < 0 {
				m.focus = fieldCount - 1
			}
			m.focusInput()
			return m, nil
		case "ctrl+f":
			if m.focus == fieldModel && len(m.favorites) > 0 {
				m.showFavs = true
				m.favCursor = 0
				return m, nil
			}
		}

		// Field-specific keys
		switch m.focus {
		case fieldCtx:
			switch key {
			case "left", "h", "down":
				if m.ctxIndex > 0 {
					m.ctxIndex--
				}
			case "right", "l", "up":
				if m.ctxIndex < len(ctxSizes)-1 {
					m.ctxIndex++
				}
			}
			return m, nil
		case fieldSWAFull:
			if key == "enter" || key == " " || key == "up" || key == "down" {
				m.swaFull = !m.swaFull
				return m, nil
			}
		case fieldFlashAttn:
			if key == "enter" || key == " " || key == "up" || key == "down" {
				m.flashAttn = !m.flashAttn
				return m, nil
			}
		case fieldLaunch:
			if key == "enter" && !m.running {
				cmd := m.launch()
				return m, cmd
			}
		case fieldStop:
			if key == "enter" && m.running {
				m.stop()
				return m, nil
			}
		}
	}

	// Update focused text input
	if m.focus >= 0 && m.focus < len(m.inputs) {
		var cmd tea.Cmd
		m.inputs[m.focus], cmd = m.inputs[m.focus].Update(msg)
		cmds = append(cmds, cmd)

		// If user typed in the model field, sync index
		if m.focus == fieldModel {
			m.syncModelIndex()
		}
	}

	// Update viewport (for scroll)
	if m.focus >= fieldLaunch {
		var cmd tea.Cmd
		m.viewport, cmd = m.viewport.Update(msg)
		cmds = append(cmds, cmd)
	}

	return m, tea.Batch(cmds...)
}

func (m *model) View() string {
	if m.width == 0 {
		return "Loading..."
	}

	var b strings.Builder

	// Title
	b.WriteString(titleStyle.Render("  llamapad"))
	b.WriteString("  ")
	if m.running {
		b.WriteString(statusRunning.Render("running"))
	} else {
		b.WriteString(statusStopped.Render("stopped"))
	}
	b.WriteString("\n\n")

	// Model field with hint
	{
		lbl := labelStyle.Render("Model")
		if m.focus == fieldModel {
			lbl = activeLabel.Render("Model")
		}
		hint := ""
		if m.modelsLoading {
			hint = hintStyle.Render(" scanning...")
		} else if len(m.localModels) > 0 {
			if m.modelIndex >= 0 {
				hint = hintStyle.Render(fmt.Sprintf(" (%d/%d) %s",
					m.modelIndex+1, len(m.localModels),
					m.localModels[m.modelIndex].display))
			} else {
				hint = hintStyle.Render(fmt.Sprintf(" (%d local)", len(m.localModels)))
			}
		}
		b.WriteString("  " + lbl + m.inputs[0].View() + "\n")
		if hint != "" {
			b.WriteString("  " + labelStyle.Render("") + hint + "\n")
		}
	}

	// Other form fields
	otherFields := []struct {
		label string
		view  string
		idx   int
	}{
		{"Host", m.inputs[1].View(), fieldHost},
		{"Port", m.inputs[2].View(), fieldPort},
		{"GPU Layers", m.inputs[3].View(), fieldNGL},
	}
	for _, f := range otherFields {
		lbl := labelStyle.Render(f.label)
		if m.focus == f.idx {
			lbl = activeLabel.Render(f.label)
		}
		b.WriteString("  " + lbl + f.view + "\n")
	}

	// Context size selector
	{
		lbl := labelStyle.Render("Context Size")
		if m.focus == fieldCtx {
			lbl = activeLabel.Render("Context Size")
		}
		var ctxParts []string
		for i, s := range ctxSizes {
			label := strconv.Itoa(s)
			if i == m.ctxIndex {
				ctxParts = append(ctxParts, lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("39")).Render("["+label+"]"))
			} else {
				ctxParts = append(ctxParts, lipgloss.NewStyle().Foreground(lipgloss.Color("241")).Render(" "+label+" "))
			}
		}
		b.WriteString("  " + lbl + strings.Join(ctxParts, " ") + "\n")
	}

	// Toggle: SWA Full
	{
		lbl := labelStyle.Render("--swa-full")
		if m.focus == fieldSWAFull {
			lbl = activeLabel.Render("--swa-full")
		}
		tog := toggleOff.Render("[ off ]")
		if m.swaFull {
			tog = toggleOn.Render("[  on ]")
		}
		b.WriteString("  " + lbl + tog + "\n")
	}

	// Toggle: Flash Attn
	{
		lbl := labelStyle.Render("--flash-attn")
		if m.focus == fieldFlashAttn {
			lbl = activeLabel.Render("--flash-attn")
		}
		tog := toggleOff.Render("[ off ]")
		if m.flashAttn {
			tog = toggleOn.Render("[  on ]")
		}
		b.WriteString("  " + lbl + tog + "\n")
	}

	b.WriteString("\n")

	// Buttons
	{
		launch := btnStyle.Render("Launch")
		if m.focus == fieldLaunch && !m.running {
			launch = btnActive.Render("Launch")
		} else if m.running {
			launch = btnDisabled.Render("Launch")
		}

		stop := btnDisabled.Render("Stop")
		if m.running && m.focus == fieldStop {
			stop = btnDanger.Render("Stop")
		} else if m.running {
			stop = btnStyle.Render("Stop")
		}

		b.WriteString("  " + launch + "  " + stop)
	}

	// Error
	if m.err != "" {
		b.WriteString("  " + errorStyle.Render(m.err))
	}
	b.WriteString("\n\n")

	// Log viewport
	logWidth := m.width - 4
	if logWidth < 20 {
		logWidth = 20
	}
	m.viewport.Width = logWidth
	b.WriteString("  " + logBorder.Width(logWidth).Render(m.viewport.View()))
	b.WriteString("\n")

	// Help line
	help := "tab: next field  shift+tab: prev"
	if m.focus == fieldModel {
		if len(m.localModels) > 0 {
			help += "  up/down: browse models"
		}
		if len(m.favorites) > 0 {
			help += "  ctrl+f: favorites"
		}
	}
	if m.focus == fieldCtx {
		help += "  left/right: select"
	}
	help += "  ctrl+c: quit"
	b.WriteString("  " + helpStyle.Render(help))

	// Favorites overlay
	if m.showFavs && len(m.favorites) > 0 {
		b.WriteString("\n\n")
		b.WriteString("  " + favStyle.Render("Favorites") + "  " + helpStyle.Render("enter: select  d: delete  esc: close") + "\n")
		for i, f := range m.favorites {
			prefix := "   "
			if i == m.favCursor {
				prefix = " > "
			}
			style := lipgloss.NewStyle().Foreground(lipgloss.Color("252"))
			if i == m.favCursor {
				style = lipgloss.NewStyle().Foreground(lipgloss.Color("214")).Bold(true)
			}
			b.WriteString(prefix + style.Render(f) + "\n")
		}
	}

	return b.String()
}

func main() {
	m := initialModel()
	p := tea.NewProgram(m, tea.WithAltScreen(), tea.WithMouseCellMotion())
	m.program = p

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sigCh
		if m.running {
			m.stop()
		}
		p.Quit()
	}()

	if _, err := p.Run(); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}
