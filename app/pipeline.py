from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .asr import StreamingASR
from .audio import SAMPLE_RATE, AudioCapture, CaptureError, check_device, resolve_device
from .config import Config
from .file_input import FileInput
from .mt import Translator
from .prompts import TARGETS, asr_lang_code, display_name, refine_language, render_streaming_prompt, target_code
from .transcript import Transcript
from .vad import AudioEvent, SpeechSegmenter

log = logging.getLogger(__name__)


class EventBus:
    """Thread-safe producer, single-loop transcript and WebSocket subscribers."""

    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.transcript = Transcript()
        self._clients: dict[int, asyncio.Queue] = {}

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def subscribe(self) -> tuple[int, asyncio.Queue]:
        q: asyncio.Queue = asyncio.Queue(maxsize=128)
        self._clients[id(q)] = q
        return id(q), q

    def unsubscribe(self, key: int) -> None:
        self._clients.pop(key, None)

    def publish(self, event: dict) -> None:
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._fanout, event)

    def _fanout(self, event: dict) -> None:
        if not self.transcript.apply(event) or not self._clients:
            return
        if event["type"] in ("start", "asr", "final", "mt"):
            event = {**event, "row": self.transcript.rows[event["id"]].copy()}
        for q in self._clients.values():
            if event["type"] == "level" and q.qsize() >= 2:
                continue
            if q.full():
                # Lost structural events require a snapshot, not a corrupt transcript.
                while not q.empty():
                    q.get_nowait()
                q.put_nowait(None)
            else:
                q.put_nowait(event)


def _is_extension(prev_source: str, current_source: str) -> bool:
    prev = prev_source.strip().rstrip("，。！？,.!?、；;:：… ")
    return bool(prev) and current_source.strip().startswith(prev)


@dataclass
class _Utterance:
    id: int
    decoder: Any
    start_ms: int
    text: str = ""
    lang: str = "unknown"
    target: str = ""
    confirmations: int = 0
    semantic_end: int | None = None

    def event(self, kind: str) -> dict:
        return {
            "type": kind, "id": self.id, "text": self.text, "lang": self.lang,
            "lang_label": display_name(self.lang), "start_ms": self.start_ms,
            "target": self.target, "target_label": display_name(self.target),
            "final": kind == "final",
        }


@dataclass(frozen=True)
class MTItem:
    utt: int
    text: str
    target: str
    is_final: bool
    glossary: tuple[tuple[str, str], ...]

    def result(self, text: str) -> dict:
        return {
            "type": "mt", "id": self.utt, "text": text, "final": self.is_final,
            "target": self.target, "target_label": display_name(self.target), "failed": not text,
        }


class Pipeline:
    """Capture, ASR and MT workers. No model work or process I/O under the state lock."""

    def __init__(self, cfg: Config, bus: EventBus):
        self.cfg = cfg
        self.bus = bus
        self.asr = StreamingASR(cfg)
        self.capture = FileInput(cfg.input_file, cfg.frame_ms) if cfg.input_file else AudioCapture(cfg.device, cfg.frame_ms)
        self.mt = Translator(cfg)
        self._segmenter: SpeechSegmenter | None = None
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._lock = threading.Condition()
        self._controls = threading.Lock()
        self._restart = threading.Event()
        self._paused = False
        self._generation = 0
        self._samples = 0
        self._asr_q: queue.Queue[tuple[int, AudioEvent]] = queue.Queue(maxsize=12000 // cfg.frame_ms)
        self._live: _Utterance | None = None
        self._target = cfg.target
        self._glossaries: dict[str, tuple[tuple[str, str], ...]] = {}
        self._pending: dict[int, MTItem] = {}
        self._inflight: MTItem | None = None
        self._history: deque[str] = deque(maxlen=cfg.history_size)
        self._eof = False
        self._asr_ms = self._mt_ms = 0
        self._mt_first_ms: int | None = None
        self._asr_interval = cfg.asr_chunk_sec
        self._semantic_splits = 0
        self.state = "loading"
        self.level = 0.0
        self.speaking = False
        self.last_error = ""

    def load(self) -> None:
        if not self.mt.health():
            raise RuntimeError(f"translation server not reachable at {self.cfg.mt_url}; start scripts/serve_mt.sh")
        self.asr.load()
        from silero_vad import load_silero_vad

        self._segmenter = SpeechSegmenter(
            load_silero_vad(onnx=True), frame_ms=self.cfg.frame_ms,
            threshold=self.cfg.vad_threshold, silence_ms=self.cfg.vad_silence_ms,
            preroll_ms=self.cfg.vad_preroll_ms, min_utt_sec=self.cfg.min_utt_sec,
            max_utt_sec=self.cfg.max_utt_sec,
        )
        self.state = "ready"

    def start(self) -> None:
        if self._segmenter is None:
            raise RuntimeError("pipeline.load() must run first")
        self.state = "running"
        for target, name in ((self._audio_loop, "capture"), (self._asr_loop, "asr"), (self._mt_loop, "mt")):
            thread = threading.Thread(target=target, name=f"pipeline-{name}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()
        self._restart.set()
        with self._lock:
            self._lock.notify_all()
        if isinstance(self.capture, AudioCapture):
            self.capture.stop()
        for thread in self._threads:
            thread.join(timeout=3)
        self.state = "stopped"

    def _metrics(self) -> dict:
        return {
            "elapsed_ms": self._samples * 1000 // SAMPLE_RATE,
            "asr_ms": self._asr_ms, "mt_ms": self._mt_ms, "mt_first_ms": self._mt_first_ms,
            "asr_interval_sec": round(self._asr_interval, 3), "semantic_splits": self._semantic_splits,
            "asr_queue": self._asr_q.qsize(), "mt_queue": len(self._pending) + int(self._inflight is not None),
        }

    def status(self) -> dict:
        with self._lock:
            return {
                "state": self.state, "speaking": self.speaking, "level": round(self.level, 4),
                "device": self.capture.device, "device_requested": self.capture.requested,
                "target": self._target, "error": self.last_error,
                "asr_model": self.cfg.asr_model, "asr_chunk_sec": self.cfg.asr_chunk_sec,
                "asr_source": self.cfg.asr_source, "asr_rollback": self.cfg.asr_rollback,
                "asr_backend": self.cfg.asr_backend, "adaptive_asr": self.cfg.adaptive_asr,
                "semantic_split": self.cfg.semantic_split,
                "duration_ms": self.capture.duration_ms if isinstance(self.capture, FileInput) else None,
                **self._metrics(),
            }

    def _status(self, state: str, error: str = "") -> None:
        self.state = state
        self.last_error = error
        if state != "running":
            self.level = 0.0
            self.speaking = False
        self.bus.publish({"type": "status", "state": state, "error": error,
                          "speaking": self.speaking, **self._metrics()})

    def set_target(self, target: str) -> None:
        if target not in TARGETS:
            raise ValueError(f"unsupported target language: {target!r}")
        with self._lock:
            if target != self._target:
                self._target = target
                self.bus.publish({"type": "target", "target": target})
                if self._live:
                    self._revise(self._live)

    def glossary(self, target: str) -> dict:
        with self._lock:
            return dict(self._glossaries.get(target, ()))

    def set_glossary(self, target: str, entries: dict[str, str]) -> None:
        if target not in TARGETS or target == "auto":
            raise ValueError("请选择术语对应的目标语言")
        terms = tuple((key.strip(), value.strip()) for key, value in entries.items())
        if len(terms) > 50 or sum(len(k) + len(v) for k, v in terms) > 800:
            raise ValueError("单个语言最多 50 条术语、共 800 字符")
        if len({k.casefold() for k, _ in terms}) != len(terms):
            raise ValueError("术语不能重复")
        if any("=" in key for key, _ in terms):
            raise ValueError("术语原词不能包含等号")
        if any(not word or len(word) > 80 or not word.isprintable() or "<｜" in word for pair in terms for word in pair):
            raise ValueError("术语和译法应为 1–80 个可打印字符")
        with self._lock:
            self._glossaries[target] = terms
            self.bus.publish({"type": "glossary", "target": target, "count": len(terms)})
            if self._live and self._live.target == target:
                self._revise(self._live)

    def _drop_draft(self) -> None:
        if self._live is None:
            return
        key = self._live.id
        self._pending.pop(key, None)
        if self._inflight and self._inflight.utt == key:
            self._inflight = None

    def _invalidate_audio(self) -> None:
        # A GPU call already in progress can outlive a device change or pause.
        self._generation += 1
        self._drop_draft()
        self._live = None
        self.level = 0.0
        self.speaking = False
        while True:
            try:
                self._asr_q.get_nowait()
            except queue.Empty:
                break
        self.bus.publish({"type": "reset"})

    def clear(self) -> None:
        with self._lock:
            self._invalidate_audio()
            self._pending.clear()
            self._inflight = None
            self._history.clear()
            self.bus.publish({"type": "clear"})
            self._lock.notify_all()
            if self.state == "draining":
                self._status("finished")

    def set_paused(self, paused: bool) -> None:
        with self._controls:
            with self._lock:
                if self.state in ("finished", "draining") or (self.cfg.input_file and self.state == "error"):
                    raise ValueError("录音已停止")
                if self._paused == paused:
                    return
                self._paused = paused
                if isinstance(self.capture, AudioCapture):
                    self._restart.set()
                    self._invalidate_audio()
                self._status("paused" if paused else "running")
                self._lock.notify_all()
            if paused and isinstance(self.capture, AudioCapture):
                self.capture.stop()

    def set_device(self, device: str) -> str:
        if not isinstance(self.capture, AudioCapture):
            raise ValueError("文件模式下无法切换音源")
        resolved = resolve_device(device)
        check_device(resolved)
        with self._controls:
            with self._lock:
                self.capture.requested = device
                self.capture.device = resolved
                self._restart.set()
                self._invalidate_audio()
                self.bus.publish({"type": "device", "device": resolved, "requested": device,
                                  "pending": not self._paused})
            self.capture.stop()
        return resolved

    # -------------------------------------------------------------- capture
    def _audio_loop(self) -> None:
        capture = self.capture
        if isinstance(capture, FileInput):
            try:
                self._consume(capture.frames(), file=True)
            except (OSError, RuntimeError, ValueError) as exc:
                with self._lock:
                    self._status("error", f"读取录音失败：{exc}")
            return
        delay = 0.5
        while not self._stop.is_set():
            with self._lock:
                self._lock.wait_for(lambda: not self._paused or self._stop.is_set())
                if self._stop.is_set():
                    return
                self._restart.clear()
            started = time.monotonic()
            try:
                capture.start()
                with self._lock:
                    if self._restart.is_set() or self._stop.is_set():
                        continue
                    self._status("running")
                    self.bus.publish({"type": "device", "device": capture.device, "requested": capture.requested})
                self._consume(capture.frames(), file=False)
                raise CaptureError("audio stream ended")
            except (OSError, RuntimeError, ValueError) as exc:
                with self._lock:
                    if self._restart.is_set() or self._stop.is_set():
                        continue
                    self._invalidate_audio()
                    self._status("error", f"采集失败：{exc}，正在重试")
                log.warning("capture error: %s", exc)
            finally:
                capture.stop()
            if time.monotonic() - started > 5:
                delay = 0.5
            self._restart.wait(delay)
            delay = min(5, delay * 2)

    def _consume(self, frames, *, file: bool) -> None:
        segmenter = self._segmenter
        assert segmenter is not None
        current = -1
        base = 0
        deadline = time.monotonic()
        meter_at = 0.0
        for frame in frames:
            with self._lock:
                if file:
                    while not self._stop.is_set():
                        if self._paused:
                            self._lock.wait()
                            deadline = time.monotonic()
                        elif (remaining := deadline - time.monotonic()) > 0:
                            self._lock.wait(remaining)
                        else:
                            break
                    deadline += frame.size / SAMPLE_RATE
                if self._stop.is_set() or self._restart.is_set():
                    return
                if current != self._generation:
                    current = self._generation
                    base = self._samples
                    segmenter.reset()
                endpoint = self._live.semantic_end if self.cfg.semantic_split and self._live else None
                self._samples += frame.size
            events = segmenter.push(frame, semantic_end=None if endpoint is None else endpoint - base)
            now = time.monotonic()
            with self._lock:
                if current != self._generation:
                    continue
                self._enqueue(events, current, base)
                if self.speaking != segmenter.active:
                    self.speaking = segmenter.active
                    self.bus.publish({"type": "speech", "active": self.speaking})
                if now >= meter_at and not self._paused:
                    meter_at = now + 0.15
                    self.level = float(np.sqrt(np.dot(frame, frame) / frame.size))
                    self.bus.publish({"type": "level", "value": round(self.level, 5), **self._metrics()})
        if file and not self._stop.is_set():
            with self._lock:
                self._lock.wait_for(lambda: not self._paused or self._stop.is_set())
                if self._stop.is_set():
                    return
                self._status("draining")
                if current == self._generation:
                    self._enqueue(segmenter.finish(), current, base)
                self._enqueue([AudioEvent("eof")], self._generation, 0)

    def _enqueue(self, events: list[AudioEvent], generation: int, base: int) -> None:
        for event in events:
            event.offset += base
            while self._asr_q.full() and self.cfg.input_file and not self._stop.is_set():
                self._lock.wait(timeout=0.1)
            if generation != self._generation or self._stop.is_set():
                return
            try:
                self._asr_q.put_nowait((generation, event))
                if event.reason == "semantic":
                    self._semantic_splits += 1
            except queue.Full:
                self._invalidate_audio()
                self.bus.publish({"type": "error", "message": "识别速度落后，已跳过积压音频，请调大识别间隔"})
                return

    # ------------------------------------------------------------------ ASR
    def _tune_interval(self, live: _Utterance, lag_samples: int, elapsed: float = 0.0, *,
                       first: bool = False, confirm: bool = False) -> None:
        """Update only at stream start or after a real decode, never on buffered frames."""
        base = self.cfg.asr_chunk_sec
        previous = base if first else self._asr_interval
        desired = base
        if first:
            desired = min(base, max(0.55, 0.65 * base))
        elif confirm and previous <= base:
            # One quicker recheck of a tentative sentence, not a permanent speedup.
            desired = min(base, max(0.4, 0.45 * base))

        # Budget at most ~60% of a chunk for its decode. Lag is audio already
        # waiting *before* inference, not audio captured while the GPU was busy.
        lag = lag_samples / SAMPLE_RATE
        if lag > max(0.25, 2 * self.cfg.frame_ms / 1000):
            desired = base + lag / 2
        ceiling = min(4.0, max(1.0, 2 * base))
        interval = min(ceiling, max(desired, elapsed / 0.6))
        if previous > base:
            interval = max(interval, previous - base / 4)
        if interval != previous:
            self.asr.set_interval(live.decoder, interval)
        self._asr_interval = interval

    def _asr_loop(self) -> None:
        key = 0
        candidate = ""
        candidate_end = 0
        source = self.cfg.asr_source
        initial_lang = "unknown" if source == "auto" else source
        while not self._stop.is_set():
            try:
                generation, ev = self._asr_q.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                with self._lock:
                    if generation != self._generation:
                        continue
                    if ev.kind == "eof":
                        self._eof = True
                        self._finish_file()
                        continue
                    captured = self._samples
                    if ev.kind == "start":
                        key += 1
                        self._live = _Utterance(key, self.asr.begin(), ev.offset * 1000 // SAMPLE_RATE,
                                                lang=initial_lang, target=target_code(initial_lang, self._target))
                        candidate = ""
                        if self.cfg.adaptive_asr:
                            assert ev.audio is not None
                            self._tune_interval(self._live, captured - ev.offset - ev.audio.size, first=True)
                        self.bus.publish(self._live.event("start"))
                    live = self._live
                    if not live:
                        continue
                    if ev.kind == "cancel":
                        self._discard(live)
                        continue
                start = time.monotonic()
                final = ev.kind == "end"
                if final:
                    result = self.asr.finish(live.decoder)
                else:
                    assert ev.audio is not None
                    result = self.asr.feed(live.decoder, ev.audio)
                if result is None:
                    continue
                elapsed = time.monotonic() - start
                text, raw_lang = result
                complete = not final and self.cfg.semantic_split and SpeechSegmenter.sentence_complete(text)
                with self._lock:
                    if live is not self._live:
                        continue
                    self._asr_ms = round(elapsed * 1000)
                    if not final:
                        assert ev.audio is not None
                        # Anchor the hint to the *first* observation. Repeating old
                        # text after speech resumes cannot move it to a new pause.
                        stable = complete and text == candidate
                        live.semantic_end = candidate_end if stable else None
                        if self.cfg.adaptive_asr:
                            lag = captured - ev.offset - ev.audio.size
                            self._tune_interval(live, lag, elapsed, confirm=complete and not candidate)
                        if complete and not stable:
                            candidate_end = ev.offset + ev.audio.size - live.decoder.buffered_samples
                        candidate = text if complete else ""
                    if not text:
                        if final:
                            self._discard(live)
                        continue
                    before = (live.text, live.lang)
                    if source == "auto":
                        lang = refine_language(asr_lang_code(raw_lang), text)
                        if lang != "unknown":
                            live.confirmations = live.confirmations + 1 if lang == live.lang else 1
                            live.lang = lang
                    live.text = text
                    if final:
                        self._revise(live, end_ms=max(live.start_ms + 1, ev.offset * 1000 // SAMPLE_RATE))
                        self._live = None
                    elif before != (text, live.lang) or (not live.target and live.confirmations >= 2):
                        self._revise(live)
            except Exception as exc:  # One failed model call must not terminate the worker.
                log.exception("ASR failed for utterance %s", key)
                with self._lock:
                    if generation == self._generation:
                        if self._live:
                            self._discard(self._live)
                        self.bus.publish({"type": "error", "message": f"语音识别失败：{exc}"})

    def _discard(self, live: _Utterance) -> None:
        self._drop_draft()
        self._live = None
        self.bus.publish({"type": "drop", "id": live.id})

    def _revise(self, live: _Utterance, end_ms: int | None = None) -> None:
        final = end_ms is not None
        self._drop_draft()
        live.target = target_code(live.lang, self._target)
        if final:
            live.target = live.target or "zh"
        elif self.cfg.asr_source == "auto" and self._target == "auto" and live.confirmations < 2:
            live.target = ""
        event = live.event("final" if final else "asr")
        if final:
            event["end_ms"] = end_ms
        self.bus.publish(event)
        if not live.text or not live.target:
            return
        item = MTItem(live.id, live.text, live.target, final, self._glossaries.get(live.target, ()))
        if len(self._pending) >= 32:
            if final:
                self.bus.publish(item.result(""))
                self.bus.publish({"type": "error", "message": "翻译积压，已保留原文，请检查翻译服务"})
            return
        self._pending[live.id] = item
        self._lock.notify_all()

    # ------------------------------------------------------------------- MT
    def _finish_file(self) -> None:
        if self._eof and not self._pending and not self._inflight:
            self._status("finished")

    def _mt_loop(self) -> None:
        try:
            self._mt_worker()
        finally:
            # Close the pooled HTTP connection on its own worker loop, not
            # on FastAPI's event loop during shutdown.
            self.mt.close()

    def _mt_worker(self) -> None:
        previous: tuple[MTItem, str] | None = None
        shown = ""
        shown_for = None
        while not self._stop.is_set():
            with self._lock:
                self._lock.wait_for(lambda: self._pending or self._stop.is_set())
                if self._stop.is_set():
                    return
                item = self._pending.pop(next(iter(self._pending)))
                self._inflight = item
                history = tuple(self._history)
            prefix = ""
            if previous:
                last, translation = previous
                if (last.utt == item.utt and last.target == item.target and last.glossary == item.glossary
                        and _is_extension(last.text, item.text)):
                    prefix = translation
            previous = None
            # Visible text can include an interrupted draft. Never put it in a prompt.
            if shown_for != (item.utt, item.target):
                shown_for = (item.utt, item.target)
                shown = ""
            next_update = 0.0
            first_update = None

            def cancelled() -> bool:
                with self._lock:
                    return self._stop.is_set() or self._inflight is not item

            def partial(text: str) -> None:
                nonlocal shown, next_update, first_update
                # Revisions regenerate from token zero. Don't flash a shorter
                # version while replaying the prefix of the line on screen.
                if shown.startswith(text):
                    return
                now = time.monotonic()
                if now < next_update:
                    return
                with self._lock:
                    if self._inflight is item and not self._stop.is_set():
                        self.bus.publish({**item.result(text), "final": False})
                        if first_update is None:
                            first_update = round((now - start) * 1000)
                        shown = text
                        next_update = now + 0.04

            start = time.monotonic()
            try:
                prompt = render_streaming_prompt(
                    target_language=item.target, current_source=item.text, is_final=item.is_final,
                    history=history, previous_translation=prefix, glossary=item.glossary,
                )
                out = self.mt.translate(prompt, on_partial=partial, cancelled=cancelled)
            except Exception as exc:  # Keep the source and allow subsequent requests to recover.
                log.warning("translation %d failed: %s", item.utt, exc)
                out = ""
            with self._lock:
                if self._inflight is not item or self._stop.is_set():
                    continue
                self._inflight = None
                self._mt_ms = round((time.monotonic() - start) * 1000)
                self._mt_first_ms = first_update
                if out:
                    if item.is_final:
                        if not self._history or self._history[-1] != item.text:
                            self._history.append(item.text)
                    else:
                        previous = (item, out)
                    if item.is_final or out != shown:
                        self.bus.publish(item.result(out))
                        shown = out
                elif item.is_final:
                    self.bus.publish({**item.result(""), "final": False})
                self._finish_file()
