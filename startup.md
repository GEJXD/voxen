# 启动

所有命令在仓库根目录执行。启动器默认读取 `config.toml`，命令行优先。

## 1. ASR 字幕服务（后台）

```bash
scripts/run.sh
```

- 自动先拉起 Hy-MT3 翻译服务（`127.0.0.1:8080`）；若该端口已有服务则直接复用
- 浏览器打开 <http://127.0.0.1:8765>；桌面 GUI 连接同一地址
- 首次启动约 20–40 秒（加载 ASR、vLLM 编译缓存）；以后更快
- 停止：`Ctrl-C`（会一并关闭它拉起的翻译服务）
- 常用参数：`--device=mic`（麦克风）、`--target=zh`（固定中文）、`--input meeting.wav`（按原速处理文件，不采集设备）
- 网页：空格暂停，`F` 专注模式，`/` 搜索，点击「会话记录」导出。服务仅保留最近 500 句，重启前请保存。
- 默认启用增量音频缓存、动态识别间隔、语义断句和译文流式推送。可用 `--asr-backend native --no-adaptive-asr --no-semantic-split` 对照原始识别行为。
- 可选 TensorRT 加速的安装步骤见 README。运行 `.venv/bin/python -m app.trt_encoder` 构建本机引擎，再运行 `scripts/run.sh --asr-backend tensorrt`。

## 2. 桌面 GUI

```bash
scripts/gui.sh
```

- 后台未运行时会自动启动 `scripts/run.sh` 并等待就绪；退出 GUI 时一并关闭
- 后台已在运行时只连接，不重复启动、退出时也不动它
- `Ctrl+,` 首选项 · `Ctrl+P` 暂停/继续 · `Ctrl+H` 搜索、复制、导出 · `F11` 全屏 · `Ctrl+Q` 退出
- 连接其他后端：`scripts/gui.sh --url http://<host>:<port>`
