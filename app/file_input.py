from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from .audio import SAMPLE_RATE


class FileInput:
    """Read local recordings in bounded blocks; never open a sound device."""

    requested = "file"

    def __init__(self, path: str, frame_ms: int):
        self.path = Path(path)
        self.device = self.path.name
        self.frame_samples = frame_ms * SAMPLE_RATE // 1000
        info = sf.info(self.path)
        if not info.frames:
            raise ValueError("audio file is empty")
        self.duration_ms = round(info.frames * 1000 / info.samplerate)

    def frames(self) -> Iterator[np.ndarray]:
        with sf.SoundFile(self.path) as audio:
            resampler = None
            if audio.samplerate != SAMPLE_RATE:
                resampler = soxr.ResampleStream(audio.samplerate, SAMPLE_RATE, 1)
            block = max(1, round(self.frame_samples * audio.samplerate / SAMPLE_RATE))
            for samples in audio.blocks(blocksize=block, dtype="float32"):
                if audio.channels > 1:
                    samples = samples.mean(axis=1)
                if resampler is not None:
                    samples = resampler.resample_chunk(samples, last=audio.tell() == audio.frames)
                for offset in range(0, samples.size, self.frame_samples):
                    yield samples[offset:offset + self.frame_samples]
