from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from .asr import StreamingASR
from .audio import AudioCapture, CaptureError, check_device, resolve_device
from .config import Config
from .mt import Translator
from .prompts import asr_lang_code, display_name, refine_language, render_streaming_prompt, target_code
from .vad import AudioEvent, SpeechSegmenter

log = logging.getLogger(__name__)


class EventBus:
    """Thread-safe fan-out of pipeline events to WebSocket clients."""

    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self._clients: dict[int, asyncio.Queue] = {}

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def subscribe(self) -> tuple[int, asyncio.Queue]:
        q: asyncio.Queue = asyncio.Queue(maxsize=512)
        key = id(q)
        self._clients[key] = q
        return key, q

    def unsubscribe(self, key: int) -> None:
        self._clients.pop(key, None)

    def publish(self, event: dict) -> None:
        if self.loop is None:
            return
        self.loop.call_soon_threadsafe(self._fanout, event)

    def _fanout(self, event: dict) -> None:
        disposable = event.get("type") == "level"
        for q in self._clients.values():
            if q.full():
                # Meter updates are disposable: never evict a structural event
                # (start/final/drop/reset) to make room for one.
                if disposable:
                    continue
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(event)


def _src_key(text: str) -> str:
    return text.strip().rstrip("，。！？,.!?、；;:：… ")


def _is_extension(prev_source: str, current_source: str) -> bool:
    prev = _src_key(prev_source)
    cur = _src_key(current_source)
    return bool(prev) and cur.startswith(prev)


@dataclass
class MTItem:
    utt: int
    text: str
    lang: str
    target: str
    is_final: bool


class Pipeline:
    def __init__(self, cfg: Config, bus: EventBus):
        self.cfg = cfg
        self.bus = bus
        self.asr = StreamingASR(cfg)
        self.mt = Translator(cfg)
        self.capture = AudioCapture(cfg.device, cfg.frame_ms)

        self._segmenter: SpeechSegmenter | None = None
        self._asr_q: queue.Queue[AudioEvent] = queue.Queue(maxsize=600)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._restart_capture = threading.Event()
        self._target_lock = threading.Lock()
        self._target = cfg.target
        self._target_gen = 0

        self._mt_cond = threading.Condition()
        self._mt_items: deque[MTItem] = deque()
        self._prev_tgt: dict[int, str] = {}
        self._prev_src: dict[int, str] = {}
        self._history: list[str] = []

        self.state = "loading"
        self.level = 0.0
        self.speaking = False
        self.last_error = ""

    def load(self) -> None:
        if not self.mt.health():
            raise RuntimeError(
                f"translation server not reachable at {self.cfg.mt_url}; "
                "start it with scripts/serve_mt.sh"
            )
        self.asr.load()

        from silero_vad import load_silero_vad

        vad = load_silero_vad(onnx=True)
        self._segmenter = SpeechSegmenter(
            vad,
            frame_ms=self.cfg.frame_ms,
            threshold=self.cfg.vad_threshold,
            silence_ms=self.cfg.vad_silence_ms,
            preroll_ms=self.cfg.vad_preroll_ms,
            min_utt_sec=self.cfg.min_utt_sec,
            max_utt_sec=self.cfg.max_utt_sec,
        )
        self.state = "ready"

    def start(self) -> None:
        if self._segmenter is None:
            raise RuntimeError("pipeline.load() must run first")
        # Resolve and open the capture stream in the main thread so config errors surface early.
        self.capture.start()
        self.state = "running"
        self.bus.publish({
            "type": "init",
            "device": self.capture.device,
            "device_requested": self.capture.requested,
            "target": self.requested_target(),
            "asr": self.cfg.asr_model,
            "chunk_sec": self.cfg.asr_chunk_sec,
        })
        for target, name in (
            (self._audio_loop, "capture"),
            (self._asr_loop, "asr"),
            (self._mt_loop, "mt"),
        ):
            t = threading.Thread(target=target, name=f"pipeline-{name}", daemon=True)
            t.start()
            self._threads.append(t)

    def requested_target(self) -> str:
        with self._target_lock:
            return self._target

    def set_target(self, target: str) -> str:
        if target not in ("auto", "zh", "en", "ja", "ko", "fr", "de", "es", "ru", "pt", "it"):
            raise ValueError(f"unsupported target language: {target!r}")
        with self._target_lock:
            if target == self._target:
                return target
            self._target = target
            self._target_gen += 1
        self.bus.publish({"type": "target", "target": target})
        return target

    def set_device(self, device: str) -> str:
        resolved = resolve_device(device)
        check_device(resolved)
        # Keep the requested alias (e.g. "default") so a later start re-resolves it.
        self.capture.requested = device
        self._restart_capture.set()
        self.capture.stop()
        self.bus.publish({"type": "device", "device": resolved, "requested": device, "pending": True})
        return resolved

    def _publish_device(self, pending: bool = False) -> None:
        self.bus.publish({
            "type": "device",
            "device": self.capture.device,
            "requested": self.capture.requested,
            "pending": pending,
        })

    def _flush_asr(self) -> None:
        while True:
            try:
                self._asr_q.get_nowait()
            except queue.Empty:
                break
        try:
            self._asr_q.put_nowait(AudioEvent("cancel"))
        except queue.Full:
            pass
        self.bus.publish({"type": "reset"})

    def _retry_capture(self, exc: Exception, failures: int) -> None:
        """parec dies on sink changes / PipeWire restarts; back off and reopen.

        The requested alias is re-resolved on every start, so "default" follows
        the new default sink instead of staying dead until a manual restart.
        """
        delay = min(5.0, 0.5 * 2 ** min(failures - 1, 4))
        log.warning("capture failed (%s); retrying in %.1fs", exc, delay)
        self.last_error = str(exc)
        self.state = "error"
        self.capture.stop()
        self._flush_asr()
        if self._segmenter is not None:
            self._segmenter.reset()
        self.speaking = False
        self.bus.publish({"type": "speech", "active": False})
        self.bus.publish({
            "type": "error",
            "message": f"音频采集中断：{exc}；{delay:.1f} 秒后自动重试",
        })
        deadline = time.monotonic() + delay
        while not self._stop.is_set() and not self._restart_capture.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self._stop.wait(min(0.1, remaining))

    def stop(self) -> None:
        self._stop.set()
        self.capture.stop()
        with self._mt_cond:
            self._mt_cond.notify_all()
        for t in self._threads:
            t.join(timeout=3)
        self.mt.close()
        self.state = "stopped"

    # ---------------------------------------------------------------- capture
    def _audio_loop(self) -> None:
        last_level = 0.0
        last_speaking = False
        segmenter = self._segmenter
        if segmenter is None:
            return
        failures = 0
        need_start = False
        self._publish_device()
        while not self._stop.is_set():
            if self._restart_capture.is_set():
                self._restart_capture.clear()
                self.capture.stop()
                self._flush_asr()
                segmenter.reset()
                self.speaking = False
                last_speaking = False
                self.bus.publish({"type": "speech", "active": False})
                need_start = True
            if need_start:
                try:
                    self.capture.start()
                except Exception as exc:  # noqa: BLE001 - report and retry, never die silently
                    if self._stop.is_set():
                        return
                    failures += 1
                    self._retry_capture(exc, failures)
                    continue
                need_start = False
                failures = 0
                self.state = "running"
                self.last_error = ""
                self.bus.publish({"type": "status", "state": "running", "error": ""})
                self._publish_device()
                if self._restart_capture.is_set():
                    continue
            try:
                for frame in self.capture.frames():
                    if self._stop.is_set():
                        return
                    self.level = float(np.sqrt(np.dot(frame, frame) / frame.size))
                    events = segmenter.push(frame)
                    for ev in events:
                        try:
                            self._asr_q.put_nowait(ev)
                        except queue.Full:
                            log.error("ASR queue full; dropping audio (model is falling behind)")
                    now = time.monotonic()
                    if now - last_level > 0.2:
                        last_level = now
                        if segmenter.active != last_speaking:
                            last_speaking = segmenter.active
                            self.speaking = last_speaking
                            self.bus.publish({"type": "speech", "active": last_speaking})
                        self.bus.publish({"type": "level", "value": round(self.level, 4)})
            except Exception as exc:  # noqa: BLE001 - restart or report, never die silently
                if self._stop.is_set():
                    return
                if self._restart_capture.is_set():
                    need_start = True
                    continue
                failures += 1
                self._retry_capture(exc, failures)
                need_start = True
                continue
            if not self._stop.is_set() and not self._restart_capture.is_set():
                failures += 1
                self._retry_capture(CaptureError("audio stream ended"), failures)
                need_start = True

    # -------------------------------------------------------------------- ASR
    def _asr_loop(self) -> None:
        state = None
        utt = 0
        last_text = ""
        lang_code = "unknown"
        target = "zh"
        lang_updates = 0
        mt_target: str | None = None
        requested = self.requested_target()
        target_gen = self._target_gen

        def apply_lang(raw_lang: str, text: str, final: bool) -> None:
            nonlocal lang_code, target, lang_updates
            if raw_lang:
                code = refine_language(asr_lang_code(raw_lang), text)
            elif text:
                code = refine_language("unknown", text)
            else:
                return
            if code == "unknown":
                return
            lang_updates += 1
            lang_code = code
            new_target = target_code(code, requested)
            # One 1 s chunk is often too little for language ID; wait for a second
            # update before switching the auto direction (avoids cross-language flips).
            if requested == "auto" and not final and lang_updates < 2:
                return
            target = new_target

        def submit(text: str, final: bool) -> None:
            nonlocal mt_target
            if not text.strip() or not target:
                return
            if requested == "auto" and not final and lang_updates < 2:
                return
            if mt_target is not None and mt_target != target:
                self._reset_mt_chain(utt)
            mt_target = target
            self._submit_mt(utt, text, lang_code, target, final)

        while not self._stop.is_set():
            try:
                ev = self._asr_q.get(timeout=0.5)
            except queue.Empty:
                ev = None
            try:
                if self._target_gen != target_gen:
                    target_gen = self._target_gen
                    requested = self.requested_target()
                    target = (
                        target_code(lang_code, requested) if lang_code != "unknown"
                        else ("" if requested == "auto" else requested)
                    )
                    self._reset_mt_chain(utt)
                    if last_text:
                        submit(last_text, False)
                if ev is None:
                    continue

                if ev.kind == "start":
                    utt += 1
                    state = self.asr.begin()
                    last_text = ""
                    lang_updates = 0
                    mt_target = None
                    lang_code = "unknown"
                    target = "" if requested == "auto" else requested
                    lead = ev.audio if ev.audio is not None else np.zeros(0, dtype=np.float32)
                    text, raw_lang = self.asr.feed(state, lead)
                    apply_lang(raw_lang, text, False)
                    self.bus.publish({
                        "type": "start", "id": utt, "lang": lang_code,
                        "lang_label": display_name(lang_code), "target": target,
                    })
                    if text:
                        last_text = text
                        self._emit_asr(utt, text, lang_code, target, False)
                        submit(text, False)
                    continue

                if state is None:
                    continue

                if ev.kind == "audio":
                    if ev.audio is None:
                        continue
                    text, raw_lang = self.asr.feed(state, ev.audio)
                    apply_lang(raw_lang, text, False)
                    if text and text != last_text:
                        last_text = text
                        self._emit_asr(utt, text, lang_code, target, False)
                        submit(text, False)
                    continue

                if ev.kind == "cancel":
                    self._cancel_mt(utt)
                    self.bus.publish({"type": "drop", "id": utt})
                    state = None
                    last_text = ""
                    continue

                if ev.kind == "end":
                    text, raw_lang = self.asr.finish(state)
                    apply_lang(raw_lang, text, True)
                    if not target:
                        target = requested if requested != "auto" else "zh"
                    state = None
                    if not text:
                        self._cancel_mt(utt)
                        self.bus.publish({"type": "drop", "id": utt})
                        continue
                    if text != last_text:
                        self._emit_asr(utt, text, lang_code, target, True)
                    else:
                        self.bus.publish({
                            "type": "final", "id": utt, "text": text,
                            "lang": lang_code, "lang_label": display_name(lang_code),
                            "target": target,
                        })
                    log.info("[%s→%s] %s", display_name(lang_code), display_name(target), text)
                    submit(text, True)
                    last_text = ""
            except Exception as exc:  # noqa: BLE001 - one bad utterance must not kill subtitles
                log.exception("ASR event failed (utterance %d)", utt)
                self.last_error = str(exc)
                self.bus.publish({"type": "error", "message": f"ASR failed: {exc}"})
                self._cancel_mt(utt)
                self.bus.publish({"type": "drop", "id": utt})
                state = None
                last_text = ""
                mt_target = None

    def _emit_asr(self, utt: int, text: str, lang: str, target: str, final: bool) -> None:
        self.bus.publish({
            "type": "asr", "id": utt, "text": text, "final": final,
            "lang": lang, "lang_label": display_name(lang), "target": target,
        })
        if final:
            self.bus.publish({
                "type": "final", "id": utt, "text": text,
                "lang": lang, "lang_label": display_name(lang), "target": target,
            })

    # --------------------------------------------------------------------- MT
    def _submit_mt(self, utt: int, text: str, lang: str, target: str, is_final: bool) -> None:
        item = MTItem(utt=utt, text=text, lang=lang, target=target, is_final=is_final)
        with self._mt_cond:
            if is_final:
                self._mt_items = deque(
                    it for it in self._mt_items
                    if not (it.utt == utt and not it.is_final)
                )
                self._mt_items.append(item)
            else:
                replaced = False
                for i, it in enumerate(self._mt_items):
                    if it.utt == utt and not it.is_final:
                        self._mt_items[i] = item
                        replaced = True
                        break
                if not replaced:
                    if len(self._mt_items) >= 3:
                        for i, it in enumerate(self._mt_items):
                            if not it.is_final:
                                del self._mt_items[i]
                                break
                    self._mt_items.append(item)
            self._mt_cond.notify()

    def _cancel_mt(self, utt: int) -> None:
        with self._mt_cond:
            self._mt_items = deque(it for it in self._mt_items if it.utt != utt)
            self._prev_tgt.pop(utt, None)
            self._prev_src.pop(utt, None)

    def _reset_mt_chain(self, utt: int) -> None:
        """Drop queued partials and the prior translation when the target changes."""
        with self._mt_cond:
            self._mt_items = deque(
                it for it in self._mt_items
                if not (it.utt == utt and not it.is_final)
            )
            self._prev_tgt.pop(utt, None)
            self._prev_src.pop(utt, None)

    def _mt_loop(self) -> None:
        while not self._stop.is_set():
            with self._mt_cond:
                while not self._mt_items and not self._stop.is_set():
                    self._mt_cond.wait(timeout=0.5)
                if self._stop.is_set():
                    return
                item = self._mt_items.popleft()
                prev = self._prev_tgt.get(item.utt, "")
                prev_src = self._prev_src.get(item.utt, "")

            # ASR corrections (not extensions) invalidate the old translation:
            # passing a stale translation makes the model preserve the stale error.
            # A pure extension (incl. the final completing the partial) keeps the
            # prefix so StreamRevise can reuse it instead of re-translating.
            if prev and prev_src and not _is_extension(prev_src, item.text):
                prev = ""

            try:
                prompt = render_streaming_prompt(
                    target_language=item.target,
                    current_source=item.text,
                    is_final=item.is_final,
                    history=self._history,
                    previous_translation=prev,
                )
                out = self.mt.translate(prompt)
            except Exception as exc:  # noqa: BLE001 - a failed revision must not kill subtitles
                log.warning("translation failed for utterance %d: %s", item.utt, exc)
                out = ""

            if item.is_final:
                self._prev_tgt.pop(item.utt, None)
                self._prev_src.pop(item.utt, None)
                if item.text and (not self._history or self._history[-1] != item.text):
                    self._history.append(item.text)
                    if self.cfg.history_size:
                        self._history = self._history[-self.cfg.history_size:]
                    else:
                        self._history.clear()
            elif out:
                self._prev_tgt[item.utt] = out
                self._prev_src[item.utt] = item.text

            if out:
                self.bus.publish({
                    "type": "mt", "id": item.utt, "text": out,
                    "final": item.is_final, "target": item.target,
                    "target_label": display_name(item.target),
                })
                if item.is_final:
                    log.info("[%s] %s", display_name(item.target), out)
            elif item.is_final:
                log.warning("empty final translation for utterance %d", item.utt)
