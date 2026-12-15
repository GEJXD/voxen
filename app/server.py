from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from .audio import list_sources
from .config import Config
from .pipeline import EventBus, Pipeline
from .prompts import ASR_SOURCES, TARGETS, target_name_zh
from .transcript import MAX_ROWS, render_export

STATIC = Path(__file__).parent / "static"


def create_app(cfg: Config, pipeline: Pipeline, bus: EventBus) -> FastAPI:
    session = uuid.uuid4().hex[:8]
    languages = {key: "自动互译" if key == "auto" else target_name_zh(key) for key in TARGETS}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        bus.bind(asyncio.get_running_loop())
        pipeline.start()
        try:
            yield
        finally:
            pipeline.stop()

    app = FastAPI(title="Voxen", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    async def status():
        return pipeline.status()

    @app.get("/api/history")
    async def history(response: Response):
        response.headers["Cache-Control"] = "no-store"
        return {"session": session, "rows": bus.transcript.snapshot()}

    @app.get("/api/export/{fmt}")
    async def export(fmt: str, mode: str = "both"):
        try:
            content = render_export(bus.transcript.rows.values(), fmt, mode)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return PlainTextResponse(content, headers={
            "Content-Disposition": f'attachment; filename="voxen-{session}.{fmt}"',
            "Cache-Control": "no-store",
        }, media_type="text/vtt" if fmt == "vtt" else "text/plain")

    @app.post("/api/clear")
    async def clear(payload: dict = Body(...)):
        pipeline.clear()
        return {"ok": True}

    @app.post("/api/pause")
    def pause(paused: bool = Body(..., embed=True, strict=True)):
        try:
            pipeline.set_paused(paused)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"ok": True, "paused": paused}

    @app.get("/api/glossary/{target}")
    async def glossary(target: str, response: Response):
        response.headers["Cache-Control"] = "no-store"
        if target not in TARGETS or target == "auto":
            raise HTTPException(400, "请选择术语对应的目标语言")
        return pipeline.glossary(target)

    @app.put("/api/glossary/{target}")
    async def set_glossary(target: str, entries: dict[str, str]):
        try:
            pipeline.set_glossary(target, entries)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "count": len(entries)}

    # Sync endpoints: pactl subprocess calls and capture restarts block for
    # seconds; FastAPI runs them in the threadpool instead of the event loop.
    @app.get("/api/devices")
    def devices():
        return {
            "devices": [] if cfg.input_file else list_sources(),
            "active": pipeline.capture.device,
            "requested": pipeline.capture.requested,
        }

    @app.post("/api/device")
    def set_device(device: str = Body(..., embed=True)):
        device = device.strip()
        if not device:
            raise HTTPException(status_code=400, detail="device is required")
        try:
            resolved = pipeline.set_device(device)
        except Exception as exc:  # noqa: BLE001 - return a usable error to the GUI
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "device": resolved, "requested": device}

    @app.post("/api/target")
    async def set_target(target: str = Body(..., embed=True)):
        target = target.strip()
        try:
            pipeline.set_target(target)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "target": target}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        origin = websocket.headers.get("origin")
        if origin and urlsplit(origin).netloc != websocket.headers.get("host"):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        key, queue = bus.subscribe()

        async def watch_disconnect() -> None:
            # Without a concurrent receive, a handler parked on queue.get()
            # never notices a gone client and leaks its subscription.
            try:
                while True:
                    message = await websocket.receive()
                    if message["type"] == "websocket.disconnect":
                        return
            except (WebSocketDisconnect, RuntimeError):
                return

        watcher = asyncio.create_task(watch_disconnect())
        getter: asyncio.Task | None = None
        try:
            status = pipeline.status()
            await websocket.send_json({
                "type": "init", "session": session, "languages": languages,
                "asr": cfg.asr_model, "chunk_sec": cfg.asr_chunk_sec, **status,
                "rows": bus.transcript.snapshot(), "max_rows": MAX_ROWS,
            })
            await websocket.send_json({"type": "status", **status})
            while not watcher.done():
                if getter is None:
                    getter = asyncio.create_task(queue.get())
                await asyncio.wait([getter, watcher], return_when=asyncio.FIRST_COMPLETED)
                if watcher.done():
                    break
                event = getter.result()
                getter = None
                if event is None:
                    await websocket.close(code=1013, reason="resync")
                    return
                await websocket.send_json(event)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            bus.unsubscribe(key)
            watcher.cancel()
            if getter is not None:
                getter.cancel()

    return app


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Live speaker-audio subtitles with Qwen3-ASR + Hy-MT3 StreamRevise")
    p.add_argument("--config", type=Path, help="TOML config file")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--device", help="audio source: default (speaker monitor), mic, or an explicit Pulse source")
    source.add_argument("--input", help="transcribe a local recording (WAV, FLAC, OGG, etc.) instead of live capture")
    p.add_argument("--target", choices=TARGETS, help="target language; auto swaps zh<->en")
    p.add_argument("--source", choices=ASR_SOURCES, help="spoken language (auto by default); pin to skip language detection")
    p.add_argument("--asr-rollback", type=int, help="tokens Qwen can revise per update (default 5, faster 3)")
    p.add_argument("--asr-backend", choices=("native", "cached", "tensorrt"), help="Qwen audio encoder implementation")
    p.add_argument("--adaptive-asr", action=argparse.BooleanOptionalAction, help="adapt ASR interval to decode load")
    p.add_argument("--semantic-split", action=argparse.BooleanOptionalAction, help="finish sentences at confirmed pauses")
    p.add_argument("--asr-model", help="Qwen3-ASR model path or HF repo id")
    p.add_argument("--mt-url", help="llama-server base URL")
    p.add_argument("--chunk-sec", type=float, help="streaming ASR decode chunk in seconds")
    p.add_argument("--gpu-mem", type=float, help="vLLM GPU memory utilization for ASR")
    p.add_argument("--host", help="bind address for the subtitle UI")
    p.add_argument("--port", type=int, help="port for the subtitle UI")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p


def config_from_args(args: argparse.Namespace) -> Config:
    overrides = {
        "device": args.device,
        "input_file": "" if args.device else args.input,
        "target": args.target,
        "asr_model": args.asr_model,
        "asr_backend": args.asr_backend,
        "adaptive_asr": args.adaptive_asr,
        "semantic_split": args.semantic_split,
        "asr_source": args.source,
        "asr_rollback": args.asr_rollback,
        "mt_url": args.mt_url,
        "asr_chunk_sec": args.chunk_sec,
        "asr_gpu_memory": args.gpu_mem,
        "host": args.host,
        "port": args.port,
    }
    default = Path("config.toml")
    return Config.load(args.config or (default if default.is_file() else None), overrides)


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        cfg = config_from_args(args)
    except (OSError, ValueError) as exc:
        logging.error("invalid configuration: %s", exc)
        sys.exit(2)

    bus = EventBus()
    try:
        pipeline = Pipeline(cfg, bus)
        pipeline.load()
    except Exception as exc:  # noqa: BLE001 - startup should fail with a readable message
        logging.error("startup failed: %s", exc)
        sys.exit(1)

    app = create_app(cfg, pipeline, bus)
    logging.info("UI: http://%s:%d", cfg.host, cfg.port)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning")


if __name__ == "__main__":
    main()
