from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Callable

import httpx

log = logging.getLogger(__name__)

BOS = "<｜hy_begin▁of▁sentence｜>"
USER = "<｜hy_User｜>"
ASSISTANT = "<｜hy_Assistant｜>"
# All Hy control tokens, including numbered placeholders. A token can span
# multiple SSE events; withhold unfinished control sequences as well.
_CONTROL = re.compile(r"<｜hy_[^<>]*?(?:｜>|\Z)|<｜(?:h|hy)?\Z")
_SURROGATE = re.compile(r"[\ud800-\udfff]")  # json.loads accepts lone escaped surrogates


def clean_translation(text: str) -> str:
    return (_CONTROL.sub("", text) if "<｜" in text else text).strip()


async def _events(response: httpx.Response) -> AsyncIterator[dict]:
    if response.headers.get("content-type", "").partition(";")[0].strip().lower() == "application/json":
        # A server that ignores stream=true may return a single completion.
        data = json.loads(await response.aread())
        if isinstance(data, dict) and "content" in data:
            data.setdefault("stop", True)
        yield data
        return

    # llama-server emits one JSON object per data line. Split on LF *before*
    # strict UTF-8 decoding: a transport chunk can end inside a code point,
    # and U+2028 inside a translation is not an SSE line break.
    tail = b""
    async for chunk in response.aiter_bytes():
        lines = (tail + chunk).split(b"\n")
        tail = lines.pop()
        for line in lines:
            field, _, value = line.partition(b":")
            if field == b"event" and value.strip() == b"error":
                raise ValueError("llama-server reported a stream error")
            if field == b"data" and value.strip():
                yield json.loads(value.decode("utf-8"))


class Translator:
    """Synchronous, single-worker llama-server client for Hy-MT3-StreamRevise."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._client = httpx.AsyncClient(
            base_url=cfg.mt_url.rstrip("/"),
            timeout=httpx.Timeout(cfg.mt_timeout, connect=3.0),
            trust_env=False,  # never route localhost through http_proxy
        )
        self._runner: asyncio.Runner | None = None

    def health(self) -> bool:
        # Startup runs outside the MT worker and its event loop.
        try:
            r = httpx.get(self._client.base_url.join("health"), timeout=self._client.timeout, trust_env=False)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def close(self) -> None:
        if self._runner is not None:
            with self._runner as runner:
                runner.run(self._client.aclose())
            self._runner = None

    def translate(
        self, prompt: str, *, on_partial: Callable[[str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> str | None:
        """Emit cumulative drafts, then return completed text, or None if superseded."""
        payload = {
            "prompt": BOS + USER + prompt + ASSISTANT,
            "n_predict": self.cfg.mt_n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "cache_prompt": True,
            "stream": True,
        }
        if self._runner is None:
            self._runner = asyncio.Runner()
        return self._runner.run(self._translate(payload, on_partial, cancelled))

    async def _translate(self, payload, on_partial, cancelled) -> str | None:
        if cancelled is None:
            return await self._complete(payload, on_partial, cancelled)
        # Interrupt even a stalled read or a request still waiting for headers.
        # Cancelling the task unwinds the HTTP stream before the next request.
        request = asyncio.create_task(self._complete(payload, on_partial, cancelled))
        try:
            while not request.done():
                if cancelled():
                    request.cancel()
                    break
                await asyncio.wait((request,), timeout=0.02)
            return await request
        except asyncio.CancelledError:
            return None

    async def _complete(self, payload, on_partial, cancelled) -> str | None:
        for attempt in range(2):
            if cancelled and cancelled():
                return None
            text = last = ""
            try:
                async with self._client.stream("POST", "/completion", json=payload) as response:
                    response.raise_for_status()
                    async for data in _events(response):
                        if cancelled and cancelled():
                            return None
                        if not isinstance(data, dict) or "error" in data:
                            raise ValueError("invalid llama-server completion")
                        if data.get("truncated") or data.get("stopped_limit") or data.get("stop_type") == "limit":
                            raise ValueError("llama-server truncated the completion")
                        delta = data.get("content", "")
                        if not isinstance(delta, str) or _SURROGATE.search(delta):
                            raise ValueError("invalid llama-server content")
                        text += delta
                        if data.get("stop") is True:
                            return clean_translation(text)
                        if delta and on_partial:
                            # A trailing '<' may be the start of a control token.
                            draft = clean_translation(text).rstrip("<").rstrip()
                            if draft and draft != last:
                                on_partial(draft)
                                last = draft
                    raise ValueError("llama-server stream ended without stop=true")
            except (httpx.HTTPError, ValueError) as exc:
                if attempt or text or (isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500):
                    raise
                log.warning("MT request failed (%s); retrying", exc)
