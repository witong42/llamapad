# llamapad

`llamapad` 是一个面向本地 `llama.cpp` / `llama-server` 的终端控制台，用来管理 GGUF 模型、启动多个实例、自动匹配多模态 `mmproj`、导出命令和查看实时日志。

它适合这些场景：

- 本地维护很多 GGUF 模型，希望统一浏览和启动
- 同时运行多个模型实例，并自动分配空闲端口
- 使用 Hugging Face / LM Studio 下载的模型，希望自动读取元数据
- 运行多模态模型，希望主模型和 `mmproj` 自动配对
- 想导出可复用的 `llama-server` 启动命令和 `curl` 调用示例

## 功能总览

- 自动扫描本地 GGUF 模型目录
- 自动读取 GGUF 元数据，缺失时用 Hugging Face API / README 补充
- 自动识别模型架构、上下文长度、聊天模板、推荐采样参数
- 自动匹配多模态 `mmproj` 文件，并以 `--mmproj` 启动
- 支持同时管理多个 `llama-server` 实例
- 端口冲突时自动分配空闲端口
- 支持每个模型单独保存配置
- 支持工作流保存与一键恢复一组实例
- 支持自动推荐：`GPU Layers`、`Parallel`、`Threads`、`Threads Batch`
- 支持 `Cache-K` / `Cache-V` 量化选择与 KV 内存预估
- 支持上下文溢出策略、`SWA Full`、`Flash Attention`
- 提供启动后健康检查：`/health` 和 `/v1/models`
- 支持单实例 / 批量 Tokens/s 测速
- 支持最小 Prompt Playground（继承当前实例参数）
- 支持实时日志、导出命令、复制日志到剪贴板

## 当前支持的主要能力

### 1. 模型发现

启动时会递归扫描以下目录中的 `.gguf` 文件：

- `~/.cache/huggingface/hub/`
- `~/Library/Caches/llama.cpp/`（macOS）
- `~/.cache/llama.cpp/`（Linux）
- `~/.lmstudio/models/`
- `~/models/`

同时也兼容这些环境变量：

- `LLAMA_CACHE`
- `HF_HUB_CACHE`
- `HUGGINGFACE_HUB_CACHE`
- `HF_HOME`
- `XDG_CACHE_HOME`

### 2. 多模态模型支持

程序不会把单独的 `mmproj-*.gguf` 当成“主模型”显示在可启动列表里。

对于带视觉投影文件的模型：

- 自动隐藏独立的 `mmproj`
- 自动为主模型寻找匹配的 `mmproj`
- 启动时自动追加 `--mmproj <path>`

这意味着多模态模型的正确使用方式已经内置，不需要手工再拼 `--mmproj`。

### 3. 多实例管理

同一个 `llamapad` 界面里可以同时启动多个 `llama-server` 实例。

支持：

- 同时运行多个模型
- 自动分配空闲端口
- 在实例列表里查看状态、端口、健康检查结果
- 选中某个实例后单独停止它

### 4. 自动参数推荐

以下参数支持手动填写整数，也支持填写 `auto`：

- `GPU Layers`
- `Parallel`
- `Threads`
- `Threads Batch`

当使用 `auto` 时，程序会结合这些信息估算推荐值：

- 模型文件大小
- 量化类型
- 当前上下文长度
- 本机总内存
- 本机 CPU 核数

注意：

- 推荐值是经验型默认值，不是绝对最优值
- 大模型 + 长上下文下，推荐会偏保守，以优先保证稳定性

### 5. 元数据和推荐值

程序优先从本地 GGUF 读取这些信息：

- 架构
- 上限上下文长度
- chat template

如果本地 GGUF 没有完整信息，会继续尝试从 Hugging Face API / README 补充：

- 停止词
- `temperature`
- `top-k`
- `top-p`
- `repeat penalty`

### 6. 健康检查

实例启动后会自动检查：

- `GET /health`
- `GET /v1/models`

如果进程已启动但 API 不可用，界面会直接显示 `检查失败`，并把失败信息写入日志。

### 7. Tokens/s 测速

支持两种测速方式：

- 单实例测速
- 批量顺序测速（逐个执行，不并发压测）

测速结果会显示：

- 冷启动
- TTFT
- TPS（tokens/sec）

批量测速结束后，还会给出一个按 TPS 排序的汇总排行。

### 8. Prompt Playground

内置了一个最小 Playground，用来直接对当前选中的运行实例发起一条聊天请求。

特点：

- 继承实例当前启动参数
- 不额外维护第二套采样参数状态
- 适合快速验证模型是否能正常回答

### 9. 导出与日志

支持：

- 导出当前启动命令
- 导出 OpenAI 兼容 `curl` 示例
- 如果模型带有 chat template，会自动导出成 `--chat-template-file`
- 复制当前日志到剪贴板
- 每个实例独立日志持久化
- 只保留最近 7 天实例日志

## 运行要求

### 必需

- `llama-server` 已安装并在 `PATH` 中可执行
- Go `1.21+`（从源码构建时需要）

### 推荐

- 使用较新的 `llama.cpp` 版本，尤其是运行较新架构（例如 `gemma4`）时
- 如果模型来自 Hugging Face，保留原目录结构有助于自动补充元数据

## 安装

### 从源码安装

```sh
git clone https://github.com/witong42/llamapad.git
cd llamapad
make install
```

默认会把二进制复制到 `/usr/local/bin`，通常需要 `sudo`。

### 安装到自定义目录

```sh
make install PREFIX=~/.local/bin
```

### 卸载

```sh
make uninstall
```

## 构建

```sh
make        # 构建 llamapad
make clean  # 删除构建产物
```

## 快速开始

### 1. 启动

```sh
llamapad
```

或者在仓库目录中运行：

```sh
./llamapad
```

### 2. 选择模型

- 焦点停留在“模型”字段时
- 使用 `上/下` 键浏览扫描到的本地模型
- 也可以直接手动输入一个 `.gguf` 路径

### 3. 调整参数

可配置项包括：

- `地址`
- `端口`
- `GPU层`
- `并发预测`
- `CPU线程`
- `批处理线程`
- `Cache-K`
- `Cache-V`
- `停止词`
- `温度`
- `Top-K`
- `Top-P`
- `重复惩罚`
- `上下文长度`
- `上下文溢出`
- `--swa-full`
- `--flash-attn`

### 4. 启动模型

- 将焦点切到 `启动`
- 按 `Enter`

程序会：

- 校验输入参数
- 自动分配空闲端口（如果当前端口被占用）
- 启动 `llama-server`
- 对新实例做健康检查
- 在实例列表和日志区显示结果
- 为实例创建独立日志文件

### 5. 查看实例

实例列表会显示：

- 实例编号
- 模型名
- `host:port`
- 运行状态
- API 健康状态

### 6. 停止实例

- `Tab` 到 `实例列表`
- 用 `上/下` 键选中目标实例
- 再 `Tab` 到 `停止`
- 按 `Enter`

### 7. 保存工作流

当你已经启动了一组实例后，可以：

- 按 `ctrl+w`
- 将当前所有运行中的实例保存成一个工作流

工作流会保存每个实例的 `LaunchSpec`，包括：

- 模型路径
- host / port
- GPU层 / 并发 / 线程
- Cache-K / Cache-V
- 采样参数
- 上下文与溢出策略
- 多模态 `mmproj`

### 8. 恢复工作流

- 按 `ctrl+g` 打开工作流面板
- 用 `上/下` 键选择一个工作流
- 按 `Enter` 批量恢复启动

如果端口冲突，仍会自动重新分配空闲端口。

## 界面字段说明

### 模型

- 当前选中的主模型 `.gguf`
- 如果已匹配多模态投影文件，会显示 `多模态: 已匹配 mmproj`

### 地址 / 端口

- `地址` 是 `llama-server` 监听地址
- `端口` 是 API 服务端口
- 如果端口已被占用，程序会自动向后寻找空闲端口

### GPU层

- 对应 `-ngl`
- 可手动填整数，也可用 `auto`
- `auto` 会根据模型大小、上下文和机器内存估算建议值

### 并发预测

- 对应 `--parallel`
- 影响同时处理的预测槽位数量
- 大模型或长上下文时建议较小，一般 `1` 或 `2`

### CPU线程 / 批处理线程

- 分别对应 `--threads` 和 `--threads-batch`
- 可手动填写，也可以使用 `auto`

### Cache-K / Cache-V

- 分别对应 `--cache-type-k` 和 `--cache-type-v`
- 用来控制 KV Cache 的量化类型
- 对长上下文下的内存压力影响很大
- 默认 `auto` 会解析为较稳妥的默认值

### 停止词

- 主要用于导出的 `curl` 示例
- 更适合在 API 请求的 `stop` 字段中使用

### 温度 / Top-K / Top-P / 重复惩罚

- 这些是采样参数
- 可以手工填写，也可能由模型元数据自动推荐

### 上下文长度

- 当前实例使用的 `ctx` 大小
- 如果模型元数据里带有更大的最大上下文，会自动高亮匹配档位

### 上下文溢出

有两种模式：

- `滑窗`：启用 context shift
- `拒绝`：关闭 context shift，超出后由服务拒绝

### SWA Full

- 对应 `--swa-full`
- 对长上下文模型可能有帮助，但会增加资源压力

### Flash Attention

- 对应 `--flash-attn`
- 某些模型和平台组合下可以改善速度和内存表现

## 快捷键

| 快捷键 | 功能 |
|---|---|
| `tab` / `shift+tab` | 在字段之间切换焦点 |
| `up` / `down` | 在模型字段浏览模型；在实例列表切换实例 |
| `left` / `right` | 调整上下文长度 |
| `enter` | 启动实例 / 停止当前选中的实例 / 切换开关项 |
| `ctrl+f` | 打开收藏夹 |
| `ctrl+e` | 导出启动命令和 `curl` 示例 |
| `ctrl+y` | 复制当前日志到剪贴板 |
| `ctrl+t` | 测速当前选中的实例 |
| `ctrl+b` | 逐个测速所有运行中的实例 |
| `ctrl+p` | 打开 / 关闭 Prompt Playground |
| `ctrl+w` | 保存当前运行实例为工作流 |
| `ctrl+g` | 打开 / 关闭工作流面板 |
| `ctrl+c` | 停止所有运行中的实例并退出 |

## 收藏夹与每模型配置

程序会为每个模型路径保存独立配置，包括：

- 地址
- 端口
- GPU层
- 并发预测
- CPU线程
- 批处理线程
- Cache-K
- Cache-V
- 停止词
- 采样参数
- 上下文长度
- 上下文溢出模式
- `SWA Full`
- `Flash Attention`

这意味着你切回某个模型时，它会恢复上次保存的参数。

## 配置文件位置

配置默认保存在：

```sh
~/.config/llamapad/config.json
```

其中也包含：

- per-model profile
- favorites
- workflows

导出的聊天模板文件位于：

```sh
~/.config/llamapad/templates/
```

实例日志默认位于当前项目目录下：

```sh
./logs/
```

并自动只保留最近 7 天。

## 导出功能

按 `ctrl+e` 后，日志区会追加：

- 当前实例对应的 `llama-server` 启动命令
- 一个 OpenAI 兼容的 `curl /v1/chat/completions` 示例

如果模型有聊天模板：

- 不会把模板原文直接塞到命令行里
- 会先写入本地模板文件
- 再导出 `--chat-template-file` 版本命令

## Playground 使用方式

1. 启动并选中一个运行中的实例
2. 按 `ctrl+p`
3. 输入一条提示词
4. 按 `Enter`

Playground 会：

- 调用当前实例的 `/v1/chat/completions`
- 继承实例已有采样参数
- 在界面中显示模型回复
- 将请求结果写入实例日志

## 工作流使用方式

### 保存工作流

1. 启动一组你想保留的实例
2. 按 `ctrl+w`
3. 当前所有运行中实例会保存为一个工作流

### 查看 / 启动工作流

1. 按 `ctrl+g`
2. 进入工作流面板
3. 使用 `上/下` 选择一个工作流
4. 按 `Enter` 启动

### 删除工作流

在工作流面板中：

- 按 `d` 或 `backspace`

## 测速使用方式

### 单实例测速

1. 在实例列表选中一个运行中的实例
2. 按 `ctrl+t`

### 批量测速

1. 保证有多个运行中的实例
2. 按 `ctrl+b`

说明：

- 批量测速会逐个执行，不会并发测速
- 这样可以避免显存 / 统一内存同时被多个 benchmark 压爆
- 测速完成后会输出汇总排行

## 多模态模型使用方式

对于包含 `主模型 + mmproj` 的目录：

1. 在列表里选择主模型 `.gguf`
2. 程序自动匹配 `mmproj`
3. 启动时自动追加 `--mmproj`

你不需要单独选择 `mmproj-BF16.gguf`。

如果你手工输入的是 `mmproj` 文件，程序会直接拒绝启动，因为它不能作为主模型单独运行。

## 常见问题

### 1. 为什么模型在日志里显示“架构不支持”？

通常是 `llama.cpp` 版本过旧，不支持当前模型架构。升级 `llama.cpp` / `llama-server` 后再试。

### 2. 为什么端口会自动变成别的值？

因为原端口已经被占用。程序会自动寻找下一个空闲端口，避免实例启动失败。

### 3. 为什么有风险提示？

程序会根据：

- 模型大小
- 量化类型
- Cache-K / Cache-V
- 当前上下文长度
- GPU层

给出经验型预警，帮助你避免启动失败或内存压力过大。

### 4. 为什么 `mmproj` 不在模型列表里？

因为它不是主模型。程序会自动把它配给对应的多模态主模型，而不是把它当成可单独启动的模型。

### 5. 为什么 API 健康检查失败？

通常有几类原因：

- 模型加载失败
- 端口没真正监听成功
- 实例在健康检查前已经退出

这时请优先查看日志区里更靠前的报错，而不是只看最后的 `connection refused`。

## 开发说明

当前代码已经按职责拆分：

- `main.go`：TUI 状态、交互、实例管理、界面渲染
- `launch.go`：启动参数解析、自动推荐、命令生成
- `discovery.go`：模型扫描、目录发现、`mmproj` 配对
- `metadata.go`：GGUF 元数据解析、Hugging Face 元数据补充

## License

MIT
