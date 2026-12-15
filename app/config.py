from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from .prompts import ASR_SOURCES, TARGETS


@dataclass(frozen=True)
class Config:
    # Audio capture
    device: str = "default"          # "default" = monitor of default sink, "mic", or a Pulse/PipeWire source
    frame_ms: int = 100
    input_file: str = ""

    # Voice activity detection
    vad_threshold: float = 0.5
    vad_silence_ms: int = 800
    vad_preroll_ms: int = 300
    min_utt_sec: float = 0.45
    max_utt_sec: float = 24.0

    # Streaming ASR
    asr_model: str = "models/Qwen3-ASR-1.7B"
    asr_gpu_memory: float | None = None
    asr_max_model_len: int = 8192
    asr_chunk_sec: float = 1.0
    asr_max_new_tokens: int = 80
    asr_context: str = ""
    asr_source: str = "auto"
    asr_rollback: int = 5
    asr_backend: str = "cached"
    adaptive_asr: bool = True
    semantic_split: bool = True

    # Streaming MT (llama-server)
    mt_url: str = "http://127.0.0.1:8080"
    mt_timeout: float = 20.0
    mt_n_predict: int = 160
    target: str = "auto"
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
        if path and values.get("input_file") and not (overrides or {}).get("input_file"):
            values["input_file"] = str(path.parent / values["input_file"])
        cfg = cls(**values)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.asr_backend not in ("native", "cached", "tensorrt"):
            raise ValueError("asr_backend must be native, cached or tensorrt")
        if not isinstance(self.adaptive_asr, bool) or not isinstance(self.semantic_split, bool):
            raise ValueError("adaptive_asr and semantic_split must be booleans")
        if self.asr_source not in ASR_SOURCES:
            raise ValueError(f"unsupported ASR source language: {self.asr_source!r}")
        if type(self.asr_rollback) is not int or not 1 <= self.asr_rollback < self.asr_max_new_tokens:
            raise ValueError("asr_rollback must be a positive integer below asr_max_new_tokens")
        if self.target not in TARGETS:
            raise ValueError(f"unsupported target language: {self.target!r}")
        if self.frame_ms not in (20, 50, 100, 200):
            raise ValueError("frame_ms must be 20, 50, 100 or 200")
        if not 0.05 <= self.vad_threshold <= 0.95:
            raise ValueError("vad_threshold must be in [0.05, 0.95]")
        if not 0.2 <= self.asr_chunk_sec <= 4.0:
            raise ValueError("asr_chunk_sec must be in [0.2, 4.0]")
        if self.asr_gpu_memory is not None and not 0.1 <= self.asr_gpu_memory <= 0.9:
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
