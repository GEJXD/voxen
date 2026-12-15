# Voxen · 本地实时翻译与双语字幕

系统声音、麦克风或本地录音 → Qwen3-ASR 流式识别 → Hy-MT3 StreamRevise 增量修订 → 浏览器 / GTK 桌面同步字幕。

- `Qwen/Qwen3-ASR-1.7B` 通过 vLLM 流式识别，支持增量音频编码、动态识别间隔和可选的 TensorRT 加速。
- `febilly/Hy-MT3-1.8B-StreamRevise-Q4_K_M` 通过 llama.cpp 流式推送译文，支持前缀 KV 复用。
- 界面：FastAPI + WebSocket，无前端构建步骤；重新连接时恢复当前会话

## 快速开始

```bash
# 在仓库根目录运行，环境与模型准备见下方「运行要求」
scripts/run.sh               # 自动拉起 llama-server，然后启动字幕服务
```

浏览器打开 <http://127.0.0.1:8765>。默认捕获系统声音，也可在底部切换音源和目标语言。

## 浏览器与会话

- 实时字幕：向上滚动暂停跟随，点击「回到最新」恢复。`F` 专注模式，`B` 切换双语/译文/原文，`+`/`-` 调字号，`Esc` 返回，`?` 查看快捷键。显示偏好保存在当前浏览器。
- 空格暂停/继续。**实时模式暂停会关闭采集，丢弃未定稿的语音**；定稿译文可继续返回。切换音源同样丢弃当前草稿。切换语言不重译历史。
- 术语表：选目标语言，每行 `原词 = 译法`；自动互译时分别设置中文和英语。命中的词作为提示提供给模型，并非强制替换。每种语言最多 50 条、合计 800 字符。
- 会话记录：`/` 搜索，星标仅在当前页面保留，复制应用当前筛选。下载 TXT、SRT、WebVTT 时包含所有已定稿句，按需选择原文、译文或双语；未完成或失败的译文不写入。时间轴来自采集音频样本，包含预卷和收句静音，不含暂停时间，不是逐词对齐。
- 当前服务在内存中保留最近 500 句（含当前句），服务重启清空记录与术语。长会话请及时导出。清空会话同时清除翻译上下文，保留术语和采集时间轴；不会删除已下载文件或既有日志。
- **音源、暂停、目标语言、术语和清空会话对全部客户端生效**。服务无登录认证，默认只监听本机，不要直接向公网开放。使用远程 `mt_url` 将向该服务发送原文、上下文和命中术语。

## 从录音生成字幕

```bash
scripts/run.sh --input '/path/to/meeting.wav' --target zh
```

按原速处理本地录音，不播放录音、不启动 `parec`，暂停后从原位置继续。支持 libsndfile 可读的 WAV、FLAC、OGG 等格式，自动混为单声道并重采样。完成后服务继续运行，在「会话记录」导出；也可 `curl -o meeting.srt http://127.0.0.1:8765/api/export/srt`。换文件需重启。`--device` 和 `--input` 互斥。

## 桌面 GUI（推荐）

```bash
scripts/gui.sh
```

- 深色字幕窗口，底部对齐显示当前句；布局参考 LiveCaptions
- 首选项（`Ctrl+,`）：音频源、目标语言、显示原文、字号、不透明度
- `Ctrl+P` 暂停/继续；`Ctrl+H` 查看记录、搜索、复制或保存筛选结果为 TXT、SRT、VTT
- `scripts/gui.sh --url http://127.0.0.1:8765` 或指定 `LIVE_SUBTITLE_URL` 时只连接、不拉起服务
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
scripts/run.sh --source en          # 已知输入是英语，首个有效原文即可送译
scripts/run.sh --source en --target zh --asr-rollback 3  # 英文课程，偏重速度
MT_SPEC=0 scripts/run.sh            # 新启动的本地翻译服务禁用推测解码
```

查看可捕获的 monitor：

```bash
pactl list short sources | grep monitor
```

默认读取仓库根目录 `config.toml`，`--config` 可指定其他文件。命令行参数优先；`MT_PORT` 覆盖文件里的翻译地址，显式 `--mt-url` 优先级更高。仅默认本机 HTTP 地址（127.0.0.1 或 localhost，需带端口）自动拉起翻译服务。`scripts/run.sh --help` 查看目标语言和完整选项。

## 选择音频编码后端

默认 `cached` 会比较实际音频特征，复用内容一致的卷积块和完整注意力窗口。新语音改变了历史特征时，从最早的变化重新编码。`native` 使用原始 Qwen 编码器，适合对照或排障。

`TensorRT` 模式在增量缓存基础上加速音频编码器的注意力层和输出投影。卷积仍由 PyTorch 计算，文本解码保留 vLLM。该模式需要本地 BF16 权重、支持原生 BF16 的 NVIDIA 显卡和 CUDA 12 运行库。先在本机安装并构建一次。

```bash
uv pip install --python .venv/bin/python -r requirements-trt.txt
.venv/bin/python -m app.trt_encoder
scripts/run.sh --asr-backend tensorrt
```

桌面端可以在 `config.toml` 设置 `asr_backend = "tensorrt"`，随后正常运行 `scripts/gui.sh`。构建和加载都使用项目根目录下的 `engines/audio-v1-*.plan`。移动项目时一起保留 `engines/`、模型文件及其修改时间即可复用匹配的引擎。

换显卡、模型或 TensorRT 版本后重新构建。自定义模型要给构建命令加 `--model 模型目录`。若驱动升级造成旧引擎失效，用 `--force` 重建。显式选择 `tensorrt` 时，缺少引擎会提示构建命令。

## 组成

| 路径 | 作用 |
|---|---|
| `app/audio.py` | `parec` 抓取 monitor/mic，固定 16 kHz 单声道 |
| `app/vad.py` | Silero VAD 切句，300 ms 预卷、800 ms 静音收句 |
| `app/asr.py` | Qwen3-ASR vLLM 流式状态封装 |
| `app/encoder.py` | 增量卷积块和注意力窗口缓存 |
| `app/trt_encoder.py` | 构建、加载本机 TensorRT 音频引擎 |
| `app/mt.py` | StreamRevise prompt + llama-server `/completion` |
| `app/pipeline.py` | 采集/识别/翻译三线程与修订链 |
| `app/server.py` | 实时字幕 FastAPI、`/ws`、`/api/status` |
| `app/file_input.py` | 本地音频分块、混音与重采样 |
| `app/transcript.py` | 会话快照、字幕定稿及导出 |
| `app/static/` | 浏览器字幕工作台 |
| `gui/` | GTK4/libadwaita 桌面字幕窗口 |
| `scripts/gui.sh` | 桌面 GUI 启动脚本（必要时拉起后台） |
| `models/` | ASR 权重与 MT GGUF |
| `bin/llama-b13043/` | llama.cpp CUDA 13.5 预编译二进制 |

## 运行要求

- NVIDIA GPU（当前 16 GB RTX 3080 Laptop 足够）：内置 Qwen3-ASR-1.7B 默认按约 6.4 GiB 计算 vLLM 预算，另需 CUDA 运行开销，MT 约 1.8 GB
- 实时输入需要 PipeWire 或 PulseAudio（`parec`、`pactl`）；录音模式使用 SoundFile、SoXR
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

- 默认以 1 秒为基准，首轮收集约 650 ms 音频，遇到句末候选时缩短下一次复核间隔。解码太慢或队列积压时延长间隔，负载回落后逐步恢复。用 `--no-adaptive-asr` 或 `adaptive_asr = false` 切回固定间隔。源语言和目标语言均自动时等待两次一致的语种结果，短句定稿无需等待。指定任一方向可在首次有效解码后翻译。
- 连续两次识别出相同完整句子、句尾有明确标点且停顿达到 320 ms 时可提前收句。普通静音和最长句限制仍有效。需要减少提前切句时，用 `--no-semantic-split` 或 `semantic_split = false`。
- Hy-MT3 返回新文本后立即推送首段，后续草稿每 40 ms 最多刷新一次。修订时跳过重复前缀。被取代或中断的草稿不会进入上下文和字幕导出。
- 网页和桌面字幕显示识别间隔和首段耗时。网页页脚还显示后端、识别和翻译耗时。首段耗时从本轮翻译开始算到第一次提前推送，若未提前推送则不显示。`/api/status` 还提供 `semantic_splits`、`asr_interval_sec` 和 `mt_first_ms`。这些推理耗时不含采集和排队时间。
- 已知原声语种可用 `--source en`、`--source ja` 等固定输入；多语种内容保留 `auto`。`--asr-rollback 3` 减少重复生成，但可能固化早期识别错误，默认 5。对应 TOML：`asr_source`、`asr_rollback`。
- 内置 GPU 翻译服务默认用 n-gram 推测解码复用上一版译文，仍由 Hy-MT3 校验，不需要第二个模型。短句收益不稳定。`MT_SPEC=0` 关闭；指定 `LLAMA_BIN` 或 `MT_NGL=0` 默认关闭，兼容的版本可用 `MT_SPEC=1` 开启。已运行的服务需重启才会改变解码模式。
- 首次启动：约 20–40 s（vLLM 加载 + torch.compile）；之后有编译缓存
- ASR 队列持续积压时，降低 `max_utt_sec` 或增大 `asr_chunk_sec`
- 静音切句太长/太短：调 `vad_silence_ms`（默认 800）
- `--gpu-mem` 或 `asr_gpu_memory` 显式指定显存比例（0.1–0.9）。自定义模型默认 0.7。提示 KV cache 容量不足时调高比例；如果显卡空闲空间不足，先释放其他进程显存或用 `MT_NGL=0 scripts/serve_mt.sh` 让翻译走 CPU。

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
