from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Config:
    # Audio capture
    device: str = "default"          # "default" = monitor of default sink, "mic", or a Pulse/PipeWire source
    frame_ms: int = 100

    # Voice activity detection
    vad_threshold: float = 0.5
    vad_silence_ms: int = 800
    vad_preroll_ms: int = 300
    min_utt_sec: float = 0.45
    max_utt_sec: float = 24.0

    # Streaming ASR
    asr_model: str = "models/Qwen3-ASR-1.7B"
    asr_gpu_memory: float = 0.7
    asr_max_model_len: int = 8192
    asr_chunk_sec: float = 1.0
    asr_max_new_tokens: int = 80
    asr_context: str = ""

    # Streaming MT (llama-server)
    mt_url: str = "http://127.0.0.1:8080"
    mt_timeout: float = 20.0
    mt_n_predict: int = 160
    target: str = "auto"             # "auto" or zh/en/ja/ko/fr/de/es/ru/pt/it
    history_size: int = 5

    # Web UI
    host: str = "127.0.0.1"
    port: int = 8765

    @classmethod
    def load(cls, path: Path | None = None, overrides: dict[str, Any] | None = None) -> "Config":
        values: dict[str, Any] = {}
        if path is not None:
            with path.open("rb") as f:
                values = tomllib.load(f)
            known = {f.name for f in fields(cls)}
            unknown = set(values) - known
            if unknown:
                raise ValueError(f"unknown config keys: {sorted(unknown)}")
        values.update({k: v for k, v in (overrides or {}).items() if v is not None})
        cfg = cls(**values)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.target not in ("auto", "zh", "en", "ja", "ko", "fr", "de", "es", "ru", "pt", "it"):
            raise ValueError(f"unsupported target language: {self.target!r}")
        if self.frame_ms not in (20, 50, 100, 200):
            raise ValueError("frame_ms must be 20, 50, 100 or 200")
        if not 0.05 <= self.vad_threshold <= 0.95:
            raise ValueError("vad_threshold must be in [0.05, 0.95]")
        if not 0.2 <= self.asr_chunk_sec <= 4.0:
            raise ValueError("asr_chunk_sec must be in [0.2, 4.0]")
        if not 0.1 <= self.asr_gpu_memory <= 0.9:
            raise ValueError("asr_gpu_memory must be in [0.1, 0.9]")
        if self.asr_max_model_len < 2048:
            raise ValueError("asr_max_model_len must be >= 2048")
        if self.min_utt_sec < self.frame_ms / 1000:
            raise ValueError("min_utt_sec must be >= one frame")
        if self.max_utt_sec <= self.min_utt_sec:
            raise ValueError("max_utt_sec must be > min_utt_sec")
        if self.history_size < 0:
            raise ValueError("history_size must be >= 0")
        if self.vad_silence_ms < 100:
            raise ValueError("vad_silence_ms must be >= 100")
        if self.vad_preroll_ms < 0:
            raise ValueError("vad_preroll_ms must be >= 0")
        if self.asr_max_new_tokens < 16:
            raise ValueError("asr_max_new_tokens must be >= 16")
        if self.mt_timeout <= 0:
            raise ValueError("mt_timeout must be > 0")
        if self.mt_n_predict < 16:
            raise ValueError("mt_n_predict must be >= 16")
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be in [1, 65535]")
