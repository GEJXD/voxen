from __future__ import annotations

import asyncio
import json
import logging
import threading
import urllib.error
import urllib.request

import websockets
from gi.repository import GLib

log = logging.getLogger(__name__)


class ApiError(RuntimeError):
    pass


class Backend:
    """WebSocket subtitle feed + small HTTP control client."""

    def __init__(self, base_url: str, on_event, on_connection):
        self.base_url = base_url.rstrip("/")
        self.ws_url = self.base_url.replace("http://", "ws://", 1).replace("https://", "wss://", 1) + "/ws"
        self.on_event = on_event
        self.on_connection = on_connection
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="backend-client", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass  # Event loop already closed.
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _run(self) -> None:
        try:
            asyncio.run(self._main())
        except asyncio.CancelledError:
            pass

    async def _main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        delay = 1
        while not self._stop.is_set():
            try:
                async with websockets.connect(
                    self.ws_url, proxy=None, ping_interval=20, open_timeout=5,
                    close_timeout=1, max_size=16 * 1024 * 1024,
                ) as conn:
                    GLib.idle_add(self.on_connection, True)
                    async for raw in conn:
                        try:
                            event = json.loads(raw)
                        except ValueError:
                            continue
                        if isinstance(event, dict):
                            delay = 1
                            GLib.idle_add(self.on_event, event)
            except (OSError, TimeoutError, websockets.WebSocketException) as exc:
                log.debug("websocket disconnected: %s", exc)
            GLib.idle_add(self.on_connection, False)
            await asyncio.sleep(delay)
            delay = min(10, delay * 2)

    # ------------------------------------------------------------------ REST
    def _request(self, method: str, path: str, payload: dict | None = None, timeout: float = 5.0):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                body = resp.read()
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read()).get("detail", str(exc))
            except Exception:  # noqa: BLE001
                detail = str(exc)
            raise ApiError(detail) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ApiError(f"无法连接字幕服务: {exc}") from exc

    def status(self) -> dict:
        return self._request("GET", "/api/status")

    def devices(self) -> dict:
        return self._request("GET", "/api/devices")

    def set_device(self, device: str) -> dict:
        # Server-side capture stop can take up to ~6 s (terminate + kill waits).
        return self._request("POST", "/api/device", {"device": device}, timeout=10.0)

    def set_paused(self, paused: bool) -> dict:
        return self._request("POST", "/api/pause", {"paused": paused}, timeout=10.0)

    def clear_history(self) -> dict:
        return self._request("POST", "/api/clear", {})

    def set_target(self, target: str) -> dict:
        return self._request("POST", "/api/target", {"target": target})

    def call_async(self, fn, *args, on_success=None, on_error=None, **kwargs) -> None:
        """Run a blocking REST call off the GTK main thread; marshal results back."""
        def worker() -> None:
            try:
                result = fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
                if on_error is not None:
                    GLib.idle_add(on_error, exc)
            else:
                if on_success is not None:
                    GLib.idle_add(on_success, result)
        threading.Thread(target=worker, name="backend-rest", daemon=True).start()
