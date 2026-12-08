from __future__ import annotations

import logging

import httpx

log = logging.getLogger(__name__)

BOS = "<｜hy_begin▁of▁sentence｜>"
USER = "<｜hy_User｜>"
ASSISTANT = "<｜hy_Assistant｜>"
SPECIALS = (BOS, USER, ASSISTANT, "<｜hy_place▁holder▁no▁2｜>", "<｜hy_end▁of▁sentence｜>")


def clean_translation(text: str) -> str:
    text = text.strip()
    for token in SPECIALS:
        text = text.replace(token, "")
    # The adapter sometimes leaks a newline after the prompt; trim only edges.
    return text.strip().strip("\r\n").strip()


class Translator:
    """Client for llama-server running Hy-MT3-1.8B-StreamRevise (GGUF)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._client = httpx.Client(
            base_url=cfg.mt_url.rstrip("/"),
            timeout=httpx.Timeout(cfg.mt_timeout, connect=3.0),
            trust_env=False,  # never route localhost through http_proxy
        )

    def health(self) -> bool:
        try:
            r = self._client.get("/health")
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def close(self) -> None:
        self._client.close()

    def translate(self, prompt: str) -> str:
        payload = {
            "prompt": BOS + USER + prompt + ASSISTANT,
            "n_predict": self.cfg.mt_n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "cache_prompt": True,
        }
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                r = self._client.post("/completion", json=payload)
                r.raise_for_status()
                data = r.json()
                return clean_translation(data.get("content", ""))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500:
                    raise  # permanent request error; a retry cannot help
                last_error = exc
                if attempt == 0:
                    log.warning("MT request failed (%s); retrying", exc)
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                if attempt == 0:
                    log.warning("MT request failed (%s); retrying", exc)
        assert last_error is not None
        raise last_error
