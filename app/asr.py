from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .audio import SAMPLE_RATE
from .config import Config
from .prompts import ASR_SOURCES

log = logging.getLogger(__name__)


@dataclass
class _Stream:
    decoder: Any
    pending: list[np.ndarray] = field(default_factory=list)
    samples: int = 0

    @property
    def buffered_samples(self) -> int:
        return self.samples + self.decoder.buffer.size

    def take(self) -> np.ndarray:
        audio = self.pending[0] if len(self.pending) == 1 else np.concatenate(self.pending)
        self.pending.clear()
        self.samples = 0
        return audio


class StreamingASR:
    """Qwen3-ASR with vLLM-backed streaming state."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model: Any = None

    def load(self) -> None:
        import os

        import torch

        bundled = self.cfg.asr_model == Config.asr_model and os.path.isdir(self.cfg.asr_model)
        fraction = self.cfg.asr_gpu_memory
        if fraction is None:
            if bundled:
                total = torch.cuda.get_device_properties(0).total_memory
                fraction = min(0.9, max(0.1, 6.4 * 1024**3 / total))
            else:
                fraction = 0.7
        overrides = {}
        if os.path.isdir(self.cfg.asr_model):
            # Local weights: never let vLLM's safetensors probe hit the Hub.
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            # The bundled weights are BF16, but their config omits the dtype.
            # Without it vLLM probes the Hub twice even in offline mode.
            if bundled:
                bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
                overrides["dtype"] = torch.bfloat16 if bf16 else torch.float16
        engine = None
        if self.cfg.asr_backend == "tensorrt":
            from .trt_encoder import engine_path

            engine = engine_path(self.cfg.asr_model)
            if not engine.is_file():
                raise RuntimeError(f"Build the audio engine first: python -m app.trt_encoder --model {self.cfg.asr_model}")
        from qwen_asr import Qwen3ASRModel

        log.info("loading %s (vLLM, gpu_memory_utilization=%.2f)", self.cfg.asr_model, fraction)
        self.model = Qwen3ASRModel.LLM(
            model=self.cfg.asr_model,
            gpu_memory_utilization=fraction,
            max_model_len=self.cfg.asr_max_model_len,
            # Streaming Qwen feeds a single, growing waveform. Its content hash
            # changes every chunk, so caching old waveforms/prefixes doesn't help.
            max_num_seqs=1,
            worker_extension_cls="app.encoder.EncoderWorker" if self.cfg.asr_backend != "native" else "",
            limit_mm_per_prompt={"audio": 1},
            max_num_batched_tokens=1024,
            mm_processor_cache_gb=0,
            enable_prefix_caching=False,
            hf_overrides=overrides,
            # Capture batch-one decode and common prefill lengths, not 512 decoders.
            cudagraph_capture_sizes=[1, *range(8, 129, 8), 144, 160, 192, 224, 256, 320, 384, 448, 512],
            max_new_tokens=self.cfg.asr_max_new_tokens,
            disable_log_stats=True,
        )
        if self.cfg.asr_backend != "native":
            self.model.model.collective_rpc("install_voxen_encoder", args=(str(engine) if engine else None,))
            log.info("Qwen audio encoder: %s", self.cfg.asr_backend)
        # Compile the decode paths now so the first real utterance does not pay
        # torch.compile/cudagraph warmup latency.
        state = self.begin()
        self.feed(state, np.zeros(int(16000 * 1.2), dtype=np.float32))
        self.finish(state)
        log.info("ASR ready")

    def begin(self):
        if self.model is None:
            raise RuntimeError("ASR is not loaded")
        return _Stream(self.model.init_streaming_state(
            context=self.cfg.asr_context,
            language=ASR_SOURCES[self.cfg.asr_source],
            unfixed_chunk_num=1,
            unfixed_token_num=self.cfg.asr_rollback,
            chunk_size_sec=self.cfg.asr_chunk_sec,
        ))

    @staticmethod
    def set_interval(state: _Stream, seconds: float) -> None:
        # Preserve both Qwen's buffered tail and the frames pending in this adapter.
        state.decoder.chunk_size_sec = seconds
        state.decoder.chunk_size_samples = max(1, round(seconds * SAMPLE_RATE))

    def feed(self, state: _Stream, audio: np.ndarray) -> tuple[str, str] | None:
        # Qwen concatenates on every invocation, even if it cannot decode yet.
        state.pending.append(audio)
        state.samples += audio.size
        decoder = state.decoder
        if state.buffered_samples < decoder.chunk_size_samples:
            return None
        self.model.streaming_transcribe(state.take(), decoder)
        return self._text_language(decoder)

    def finish(self, state: _Stream) -> tuple[str, str]:
        if state.pending:
            self.model.streaming_transcribe(state.take(), state.decoder)
        self.model.finish_streaming_transcribe(state.decoder)
        return self._text_language(state.decoder)

    @staticmethod
    def _text_language(state) -> tuple[str, str]:
        text = (state.text or "").strip()
        lang = (state.language or "").strip()
        return text, lang
