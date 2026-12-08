from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

WINDOW = 512  # Silero VAD window at 16 kHz (~32 ms)


@dataclass
class AudioEvent:
    kind: str                       # start | audio | end | cancel
    audio: np.ndarray | None = None
    reason: str = ""


class SpeechSegmenter:
    """Frame -> utterance events using Silero VAD, with pre-roll and forced max length."""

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
        self.silence_ms = silence_ms
        self.min_samples = int(16000 * min_utt_sec)
        self.max_samples = int(16000 * max_utt_sec)
        self.start_windows = max(1, int(64 / (WINDOW * 1000 / 16000)))
        self.window_ms = WINDOW / 16000 * 1000

        self._leftover = np.zeros(0, dtype=np.float32)
        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, preroll_ms // frame_ms))
        self._high_run = 0
        self._silence_run = 0.0
        self._utt_samples = 0
        self._active = False

    @torch.no_grad()
    def _prob(self, window: np.ndarray) -> float:
        return float(self.model(torch.from_numpy(window), 16000))

    def push(self, frame: np.ndarray) -> list[AudioEvent]:
        events: list[AudioEvent] = []

        leftover_before = self._leftover.shape[0]
        self._leftover = np.concatenate([self._leftover, frame])
        probs: list[float] = []
        while self._leftover.shape[0] >= WINDOW:
            probs.append(self._prob(self._leftover[:WINDOW]))
            self._leftover = self._leftover[WINDOW:]
        if leftover_before and not probs:
            # Frame smaller than a VAD window: collect it, keep audio contiguous.
            if not self._active:
                self._preroll.append(frame)
            else:
                events.append(AudioEvent("audio", frame))
                self._utt_samples += int(frame.shape[0])
            return events

        if not self._active:
            for p in probs:
                self._high_run = self._high_run + 1 if p >= self.threshold else 0
                if self._high_run >= self.start_windows:
                    break
            if self._high_run < self.start_windows:
                self._preroll.append(frame)
                return events

            lead = np.concatenate([*self._preroll, frame]) if self._preroll else frame
            self._preroll.clear()
            self._active = True
            self._high_run = 0
            self._silence_run = 0.0
            self._utt_samples = int(lead.shape[0])
            events.append(AudioEvent("start", lead.astype(np.float32, copy=False)))
        else:
            events.append(AudioEvent("audio", frame))
            self._utt_samples += int(frame.shape[0])

        for p in probs:
            self._silence_run = 0.0 if p >= self.off_threshold else self._silence_run + self.window_ms

        if self._silence_run >= self.silence_ms:
            reason = "silence"
        elif self._utt_samples >= self.max_samples:
            reason = "max-length"
        else:
            reason = ""

        if reason:
            self._active = False
            self._silence_run = 0.0
            self._high_run = 0
            kind = "cancel" if self._utt_samples < self.min_samples else "end"
            events.append(AudioEvent(kind, reason=reason))
            self._utt_samples = 0
        return events

    def reset(self) -> None:
        self._leftover = np.zeros(0, dtype=np.float32)
        self._preroll.clear()
        self._high_run = 0
        self._silence_run = 0.0
        self._utt_samples = 0
        self._active = False

    @property
    def active(self) -> bool:
        return self._active
