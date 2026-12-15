from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE

WINDOW = 512  # Silero VAD window at 16 kHz (32 ms)
_SEMANTIC_PAUSE = 10 * WINDOW    # 320 ms of continuous Silero silence
_ENDPOINT_LEAD = 8 * WINDOW      # tolerate 256 ms of speech after initial punctuation
_ABBREVIATION = re.compile(
    r"(?:[.\d]|\b(?:[a-z]|mr|mrs|ms|dr|prof|rev|sr|jr|st|vs|etc|eg|ie|fig|no|vol|inc|ltd|co|dept|approx))\.$",
    re.IGNORECASE,
)
_INTERJECTION = re.compile(r"(?:o+h+|a+h+|u+h+|u+m+|h+m+|wow|ok(?:ay)?|yeah|[嗯啊哦呃哈]+|好的)")


@dataclass
class AudioEvent:
    kind: str                       # start | audio | end | cancel
    audio: np.ndarray | None = None
    reason: str = ""
    offset: int = 0                 # first sample, or exclusive end, since reset


class SpeechSegmenter:
    """Run Silero on contiguous windows, independently of capture frame size."""

    def __init__(
        self,
        model,
        *,
        frame_ms: int,
        threshold: float = 0.5,
        silence_ms: int = 800,
        preroll_ms: int = 300,
        min_utt_sec: float = 0.45,
        max_utt_sec: float = 24.0,
    ):
        self.model = model
        self.frame_ms = frame_ms
        self.threshold = threshold
        self.off_threshold = max(0.05, threshold - 0.15)
        self.silence_samples = silence_ms * SAMPLE_RATE // 1000
        self.min_samples = round(SAMPLE_RATE * min_utt_sec)
        self.max_samples = round(SAMPLE_RATE * max_utt_sec)
        if self.max_samples <= 0 or self.min_samples < 0 or self.min_samples > self.max_samples:
            raise ValueError("invalid speech duration limits")
        # Leave room for the two onset windows and minimum speech in the first cut.
        self.preroll = max(0, min(preroll_ms * SAMPLE_RATE // 1000,
                                  self.max_samples - max(2 * WINDOW, self.min_samples)))
        self._history: deque[tuple[int, np.ndarray]] = deque()
        self._tail = np.empty(WINDOW, dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        reset_states = getattr(self.model, "reset_states", None)
        if reset_states is not None:
            reset_states()
        self._history.clear()
        self._pending = 0
        self._position = 0
        self._idle_since = 0
        self._high = False
        self._start: int | None = None
        self._continuing = False
        self._voiced = 0
        self._silence = 0
        self._speech_since = 0

    @property
    def active(self) -> bool:
        return self._start is not None or self._continuing

    def _prob(self, window: np.ndarray) -> float:
        import torch

        with torch.inference_mode():
            return float(self.model(torch.from_numpy(window), SAMPLE_RATE))

    @staticmethod
    def sentence_complete(text: str) -> bool:
        """Conservative terminal check for a potential sentence boundary."""
        text = text.rstrip(" \t\n\"'”’»）)]」』】")
        if not text.endswith((".", "!", "?", "。", "！", "？", "؟", "।")) or _ABBREVIATION.search(text):
            return False
        # Judge only the final sentence: a long prefix must not turn “Uh!”
        # into a reliable boundary. Space-separated languages need two words.
        clause = re.split(r"[.!?。！？؟।…]", text[:-1])[-1]
        words = re.findall(r"[^\W\d_]+", clause.casefold())
        if not words or _INTERJECTION.fullmatch(words[-1]):
            return False
        if len(words) == 1 and not re.search(r"[\u3040-\u30ff\u3400-\u9fff]", words[0]):
            return False
        return sum(map(len, words)) >= 4

    def push(self, frame: np.ndarray, *, semantic_end: int | None = None) -> list[AudioEvent]:
        """semantic_end marks first detection of a confirmed ending since reset."""
        frame = np.asarray(frame, dtype=np.float32)
        if frame.ndim != 1:
            raise ValueError("expected mono audio")
        size = self._pending + frame.size
        if size < WINDOW:
            self._tail[self._pending:size] = frame
            self._pending = size
            return []

        # At most one join per push, never one per window. Keep only the unscored
        # suffix in reusable storage; no event may reference that mutable buffer.
        if self._pending:
            frame = np.concatenate((self._tail[:self._pending], frame))
        elif not frame.flags.c_contiguous or not frame.flags.writeable:
            frame = frame.copy()
        self._pending = size % WINDOW
        complete = size - self._pending
        self._tail[:self._pending] = frame[complete:]
        return self._process(frame[:complete], final=False, semantic_end=semantic_end)

    def finish(self) -> list[AudioEvent]:
        """Drain an active utterance without scoring or emitting synthetic padding."""
        tail = self._tail[:self._pending]
        self._pending = 0
        return self._process(tail.copy() if self.active else tail, final=True)

    def _process(self, block: np.ndarray, *, final: bool, semantic_end: int | None = None) -> list[AudioEvent]:
        base = self._position
        events: list[AudioEvent] = []
        if self._start is not None and block.size:
            events.append(AudioEvent("audio", offset=base))
        for i in range(0, block.size, WINDOW):
            window = block[i:i + WINDOW]
            # A partial EOF window inherits the last decision, never starts speech.
            if final:
                if self.active:
                    self._append(events, self._position, window.size, self._silence == 0)
            else:
                self._decide(events, self._prob(window))
                if semantic_end is not None and self._can_split(semantic_end):
                    self._close(events, self._position + WINDOW, "semantic")
            self._position += window.size
        if final:
            if self._start is not None:
                self._close(events, self._position, "finish")
            self._continuing = self._high = False
            self._idle_since = self._position

        # Only boundaries enter the ASR queue: a whole uninterrupted run in this
        # push is one view, even when it contains many VAD decisions.
        data, origin = block, base
        if events and events[0].offset < base:
            parts = [chunk for _, chunk in self._history]
            parts.append(block)
            data = np.concatenate(parts)
            origin = self._position - data.size
        for i, event in enumerate(events):
            if event.kind in ("start", "audio"):
                end = events[i + 1].offset if i + 1 < len(events) else self._position
                event.audio = data[event.offset - origin:end - origin]

        if events or final:
            self._history.clear()
        if self._start is None and not final:
            # Keep just the possible lead-in. After a forced cut, defer a short
            # pause until speech resumes or a full silence confirms the ending.
            first = self._idle_since
            if not self._continuing:
                first = max(first, self._position - self.preroll - self._high * WINDOW)
            while self._history and self._history[0][0] <= first:
                self._history.popleft()
            if first < self._position:
                self._history.append((self._position, block[max(0, first - base):]))
        return events

    def _decide(self, events: list[AudioEvent], probability: float) -> None:
        pos = self._position
        if not self.active:
            high = probability >= self.threshold
            if not (high and self._high):
                self._high = high
                return
            self._high = False
            onset = pos - WINDOW
            self._begin(events, max(self._idle_since, onset - self.preroll))
            self._append(events, onset, 2 * WINDOW, True)
            return
        self._append(events, pos, WINDOW, probability >= self.off_threshold)

    def _can_split(self, semantic_end: int) -> bool:
        # Ordinary silence and exact max-length cuts have already taken priority.
        # Even a late ASR result must belong to the current uninterrupted speech.
        return (self._start is not None and self._voiced >= self.min_samples
                and self._silence >= _SEMANTIC_PAUSE
                and self._speech_since < semantic_end <= self._position
                and self._position + WINDOW - self._silence <= semantic_end + _ENDPOINT_LEAD)

    def _begin(self, events: list[AudioEvent], offset: int) -> None:
        self._start = offset
        self._voiced = self._silence = 0
        self._speech_since = offset
        events.append(AudioEvent("start", offset=offset))

    def _append(self, events: list[AudioEvent], pos: int, size: int, voiced: bool) -> None:
        start, stop = pos, pos + size
        if voiced and self._silence:
            self._speech_since = pos
        self._silence = 0 if voiced else self._silence + size
        while pos < stop:
            if self._start is None:
                if not voiced:
                    break
                self._begin(events, self._idle_since)
                pos = self._idle_since
            limit = self._start + self.max_samples
            end = min(stop, limit)
            if voiced:
                self._voiced += max(0, end - max(pos, start))
            pos = end
            if end == stop and not voiced and self._silence >= self.silence_samples:
                self._close(events, end, "silence")
            elif end == limit:
                self._close(events, end, "max-length")
        if not voiced and self._silence >= self.silence_samples:
            self._continuing = False
            self._idle_since = stop

    def _close(self, events: list[AudioEvent], end: int, reason: str) -> None:
        # Neither pre-roll nor silence qualifies a short noise burst as speech.
        # A short continuation, however, belongs to already accepted speech.
        accepted = self._continuing or self._voiced >= self.min_samples
        events.append(AudioEvent("end" if accepted else "cancel", reason=reason, offset=end))
        self._start = None
        self._continuing = reason == "max-length" and accepted
        self._idle_since = end
