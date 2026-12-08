# 实时扬声器字幕（Qwen3-ASR + Hy-MT3 StreamRevise）

捕获扬声器输出（PipeWire/PulseAudio monitor）→ 流式识别 → 增量修正翻译 → 浏览器 / 桌面实时字幕。

- 识别：`Qwen/Qwen3-ASR-1.7B`，`qwen-asr` vLLM 流式接口（1 秒一个增量）
- 翻译：`febilly/Hy-MT3-1.8B-StreamRevise-Q4_K_M`，llama.cpp + 前缀 KV 复用
- 界面：FastAPI + WebSocket，单页字幕，已定稿行保留，当前行随 ASR 修订

## 快速开始

```bash
cd /home/hsin/repo/voxen
scripts/run.sh               # 自动拉起 llama-server，然后启动字幕服务
```

浏览器打开 <http://127.0.0.1:8765>。播放任意系统声音即可看到字幕；建议拖到副屏后按 `F11`。

## 桌面 GUI（推荐）

```bash
scripts/gui.sh
```

- 深色字幕窗口，底部对齐显示当前句；布局参考 LiveCaptions
- 首选项（`Ctrl+,`）：音频源、目标语言、显示原文、字号、不透明度
- 历史窗口（`Ctrl+H`）：本次会话的原文与译文，可一键复制
- `F11` 全屏；`Ctrl+Q` 退出
- 若后台未运行，`gui.sh` 会自动拉起 `scripts/run.sh`，GUI 退出时一并关闭

> 窗口置顶 / 浮动由桌面环境控制。Hyprland 可用 `hyprctl dispatch togglefloating`，GNOME 可右键标题栏或使用 "Always on Top" 扩展。

若翻译服务已经在跑（端口 8080），`run.sh` 会直接复用：

```bash
scripts/serve_mt.sh           # 单独启动 Hy-MT3
.venv/bin/python -m app.server
```

## 常用参数

```bash
scripts/run.sh --device=default     # 默认输出设备的 monitor（系统声音）
scripts/run.sh --device=mic         # 默认麦克风
scripts/run.sh --device=WM_LoopBack.monitor   # 指定 Pulse/PipeWire source
scripts/run.sh --target=zh          # 固定翻译为中文
scripts/run.sh --target=auto        # 中文/粤语 -> 英语，其它 -> 中文（默认）
scripts/run.sh --chunk-sec=0.5      # 更快的首个增量（延迟更低，GPU 压力更大）
```

查看可捕获的 monitor：

```bash
pactl list short sources | grep monitor
```

配置文件：`config.toml`。命令行参数优先于配置文件。

## 组成

| 路径 | 作用 |
|---|---|
| `app/audio.py` | `parec` 抓取 monitor/mic，固定 16 kHz 单声道 |
| `app/vad.py` | Silero VAD 切句，300 ms 预卷、800 ms 静音收句 |
| `app/asr.py` | Qwen3-ASR vLLM 流式状态封装 |
| `app/mt.py` | StreamRevise prompt + llama-server `/completion` |
| `app/pipeline.py` | 采集/识别/翻译三线程与修订链 |
| `app/server.py` | 实时字幕 FastAPI、`/ws`、`/api/status` |
| `app/static/index.html` | 浏览器字幕界面 |
| `gui/` | GTK4/libadwaita 桌面字幕窗口 |
| `scripts/gui.sh` | 桌面 GUI 启动脚本（必要时拉起后台） |
| `models/` | ASR 权重与 MT GGUF |
| `bin/llama-b13043/` | llama.cpp CUDA 13.5 预编译二进制 |

## 运行要求

- NVIDIA GPU（当前 16 GB RTX 3080 Laptop 足够）：ASR 预留约 11 GB，MT 约 1.8 GB
- PipeWire 或 PulseAudio（`parec`、`pactl`）
- 桌面 GUI 需要系统 GTK 4.10+ 与 libadwaita（本项目使用 GTK 4.24 / Adw 1.10）
- CUDA 13.5 二进制自带 cudart；无需系统 CUDA toolkit
- 依赖已装进 `.venv`（Python 3.12，vLLM 0.14 / torch 2.9.1+cu128）

重装环境：

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
scripts/download_models.sh
```

## 延迟与调参

- 首个原文：约 1.0 s 音频 + ASR 解码；首个译文约 2 s（自动方向需两段确认语言）；之后每 1 s 更新
- 翻译修订：Q4_K_M 约 200 tok/s；一次修订通常 0.2–0.5 s
- 首次启动：约 20–40 s（vLLM 加载 + torch.compile）；之后有编译缓存
- ASR 队列积压（长句被反复整段重编码）时，降低 `max_utt_sec` 或增大 `asr_chunk_sec`
- 静音切句太长/太短：调 `vad_silence_ms`（默认 800）
- 显存不足：降低 `asr_gpu_memory`（默认 0.7）；或 `MT_NGL=0 scripts/serve_mt.sh` 让翻译走 CPU

## 故障排查

| 现象 | 处理 |
|---|---|
| `audio source ... not found` | 用 `pactl list short sources` 找 monitor 名，传 `--device=` |
| 没有字幕、`parec` 正常 | 确认默认 sink 就是正在播放的设备：`pactl get-default-sink` |
| `translation server not reachable` | 先跑 `scripts/serve_mt.sh`，看 `mt-server.log` |
| 字幕只出原文 | 看服务日志中 `translation failed`；检查 8080 端口与 GGUF 路径 |
| 启动 OOM | 调低 `--gpu-mem`；确认没有其它进程占用显存 |
| 音频中断 / 切换输出设备后无字幕 | 服务会自动重连（0.5–5 s 退避）；持续失败时检查 `pactl list short sources` 与默认 sink |

停止：`Ctrl-C`（`run.sh` 会一并关掉它拉起的 llama-server）。
