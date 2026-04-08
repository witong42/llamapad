# llamapad

A terminal UI for launching [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` with your local GGUF models.

```
  llamapad  stopped

  Model           > ~/.cache/huggingface/hub/models--nohurry--gemma-4-.../gemma-4-26b-a4b-it-heretic.q4_k_m.gguf
                   (1/2) nohurry/gemma-4-26B-A4B-it-heretic-GUFF / gemma-4-26b-a4b-it-heretic.q4_k_m.gguf
  Host            > 0.0.0.0
  Port            > 11434
  GPU Layers      > 99
  Context Size     2048   4096   8192   16384  [32768]  65536   131072
  --swa-full      [ off ]
  --flash-attn    [  on ]

    Launch    Stop
```

## Features

- **Auto-discovers local GGUF models** from HuggingFace hub cache, llama.cpp cache, and `~/models`
- **Browse models with arrow keys** -- up/down on the Model field cycles through discovered files
- **Configure everything** -- host, port, GPU layers, context size, SWA, flash attention
- **Live log streaming** -- stdout/stderr from `llama-server` displayed in real time
- **Favorites** -- save and recall frequently used models with `ctrl+f`
- **Persistent config** -- settings saved to `~/.config/llamapad/config.json`

## Requirements

- [llama-server](https://github.com/ggml-org/llama.cpp) in your `PATH`
- Go 1.21+ (to build)

## Install

```sh
git clone https://github.com/witong42/llamapad.git
cd llamapad
make install
```

This builds the binary and copies it to `/usr/local/bin` (requires `sudo`).

To install elsewhere:

```sh
make install PREFIX=~/.local/bin
```

## Uninstall

```sh
make uninstall
```

## Usage

```sh
llamapad
```

### Controls

| Key | Action |
|---|---|
| `tab` / `shift+tab` | Move between fields |
| `up` / `down` | Browse local models (on Model field) |
| `up` / `down` | Toggle options (on toggle fields) |
| `left` / `right` | Change context size |
| `enter` | Launch / Stop server |
| `ctrl+f` | Open favorites |
| `ctrl+c` | Quit |

### Model discovery

llamapad scans these directories for `.gguf` files on startup:

| Directory | Description |
|---|---|
| `~/.cache/huggingface/hub/` | HuggingFace hub cache (default) |
| `~/Library/Caches/llama.cpp/` | llama.cpp native cache (macOS) |
| `~/.cache/llama.cpp/` | llama.cpp native cache (Linux) |
| `~/models/` | User models directory |

Respects `LLAMA_CACHE`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_HOME`, and `XDG_CACHE_HOME` environment variables.

## Build

```sh
make        # build
make clean  # remove binary
```

## License

MIT
