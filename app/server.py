from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from .audio import list_sources
from .config import Config
from .pipeline import EventBus, Pipeline

STATIC = Path(__file__).parent / "static"
TARGETS = ("auto", "zh", "en", "ja", "ko", "fr", "de", "es", "ru", "pt", "it")


def create_app(cfg: Config, pipeline: Pipeline, bus: EventBus) -> FastAPI:
    session = uuid.uuid4().hex[:8]
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        bus.bind(asyncio.get_running_loop())
        pipeline.start()
        logging.info("capturing %s", pipeline.capture.device)
        try:
            yield
        finally:
            pipeline.stop()

    app = FastAPI(title="Live Subtitle", lifespan=lifespan)

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    async def status():
        return JSONResponse({
            "state": pipeline.state,
            "device": pipeline.capture.device,
            "device_requested": pipeline.capture.requested,
            "target": pipeline.requested_target(),
            "speaking": pipeline.speaking,
            "level": round(pipeline.level, 4),
            "error": pipeline.last_error,
            "asr_model": cfg.asr_model,
            "asr_chunk_sec": cfg.asr_chunk_sec,
        })

    # Sync endpoints: pactl subprocess calls and capture restarts block for
    # seconds; FastAPI runs them in the threadpool instead of the event loop.
    @app.get("/api/devices")
    def devices():
        return {
            "devices": list_sources(),
            "active": pipeline.capture.device,
            "requested": pipeline.capture.requested,
        }

    @app.post("/api/device")
    def set_device(payload: dict = Body(...)):
        device = str(payload.get("device", "")).strip()
        if not device:
            raise HTTPException(status_code=400, detail="device is required")
        try:
            resolved = pipeline.set_device(device)
        except Exception as exc:  # noqa: BLE001 - return a usable error to the GUI
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "device": resolved, "requested": device}

    @app.post("/api/target")
    async def set_target(payload: dict = Body(...)):
        target = str(payload.get("target", "")).strip()
        try:
            pipeline.set_target(target)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "target": target}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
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
            await websocket.send_json({
                "type": "init",
                "session": session,
                "device": pipeline.capture.device,
                "device_requested": pipeline.capture.requested,
                "target": pipeline.requested_target(),
                "asr": cfg.asr_model,
                "chunk_sec": cfg.asr_chunk_sec,
            })
            await websocket.send_json({
                "type": "status",
                "state": pipeline.state,
                "error": pipeline.last_error,
            })
            while not watcher.done():
                if getter is None:
                    getter = asyncio.create_task(queue.get())
                await asyncio.wait([getter, watcher], return_when=asyncio.FIRST_COMPLETED)
                if watcher.done():
                    break
                event = getter.result()
                getter = None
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
    p.add_argument("--device", help="audio source: default (speaker monitor), mic, or an explicit Pulse source")
    p.add_argument("--target", choices=TARGETS, help="target language; auto swaps zh<->en")
    p.add_argument("--asr-model", help="Qwen3-ASR model path or HF repo id")
    p.add_argument("--mt-url", help="llama-server base URL")
    p.add_argument("--chunk-sec", type=float, help="streaming ASR decode chunk in seconds")
    p.add_argument("--gpu-mem", type=float, help="vLLM GPU memory utilization for ASR")
    p.add_argument("--host", help="bind address for the subtitle UI")
    p.add_argument("--port", type=int, help="port for the subtitle UI")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    overrides = {
        "device": args.device,
        "target": args.target,
        "asr_model": args.asr_model,
        "mt_url": args.mt_url,
        "asr_chunk_sec": args.chunk_sec,
        "asr_gpu_memory": args.gpu_mem,
        "host": args.host,
        "port": args.port,
    }
    try:
        cfg = Config.load(args.config, overrides)
    except (OSError, ValueError) as exc:
        logging.error("invalid configuration: %s", exc)
        sys.exit(2)

    bus = EventBus()
    pipeline = Pipeline(cfg, bus)
    try:
        pipeline.load()
    except Exception as exc:  # noqa: BLE001 - startup should fail with a readable message
        logging.error("startup failed: %s", exc)
        sys.exit(1)

    app = create_app(cfg, pipeline, bus)
    logging.info("UI: http://%s:%d", cfg.host, cfg.port)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning")


if __name__ == "__main__":
    main()
