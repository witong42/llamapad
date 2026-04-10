package main

import (
	"fmt"
	"path/filepath"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

type workflowDef struct {
	Name      string       `json:"name"`
	CreatedAt string       `json:"created_at"`
	Instances []LaunchSpec `json:"instances"`
}

func makeWorkflowName(instances []managedInstance, now time.Time) string {
	if len(instances) == 0 {
		return "workflow-" + now.Format("20060102-150405")
	}
	base := strings.TrimSuffix(filepath.Base(instances[0].ModelPath), filepath.Ext(instances[0].ModelPath))
	base = sanitizeLogName(base)
	if len(instances) == 1 {
		return fmt.Sprintf("%s-%s", base, now.Format("20060102-150405"))
	}
	return fmt.Sprintf("%s-plus-%d-%s", base, len(instances)-1, now.Format("20060102-150405"))
}

func (m *model) saveCurrentInstancesAsWorkflow() (string, error) {
	var running []managedInstance
	for _, inst := range m.instances {
		if inst.cmd != nil {
			running = append(running, inst)
		}
	}
	if len(running) == 0 {
		return "", fmt.Errorf("当前没有运行中的实例可保存")
	}
	name := makeWorkflowName(running, time.Now())
	workflow := workflowDef{
		Name:      name,
		CreatedAt: time.Now().Format(time.RFC3339),
		Instances: make([]LaunchSpec, 0, len(running)),
	}
	for _, inst := range running {
		workflow.Instances = append(workflow.Instances, inst.Spec)
	}
	m.cfg.Workflows = append(m.cfg.Workflows, workflow)
	saveConfig(m.currentConfig())
	return name, nil
}

func (m *model) removeWorkflow(index int) {
	if index < 0 || index >= len(m.cfg.Workflows) {
		return
	}
	m.cfg.Workflows = append(m.cfg.Workflows[:index], m.cfg.Workflows[index+1:]...)
	saveConfig(m.currentConfig())
}

func (m *model) launchWorkflow(index int) tea.Cmd {
	if index < 0 || index >= len(m.cfg.Workflows) {
		return nil
	}
	workflow := m.cfg.Workflows[index]
	var cmds []tea.Cmd
	m.logLines = append(m.logLines, "", fmt.Sprintf("开始启动工作流：%s（%d 个实例）", workflow.Name, len(workflow.Instances)))
	for _, spec := range workflow.Instances {
		if cmd := m.launchSpec(spec); cmd != nil {
			cmds = append(cmds, cmd)
		}
	}
	m.viewport.SetContent(strings.Join(m.logLines, "\n"))
	m.viewport.GotoBottom()
	return tea.Batch(cmds...)
}
