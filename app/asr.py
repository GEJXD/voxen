from __future__ import annotations

import logging

import numpy as np

from .config import Config

log = logging.getLogger(__name__)


class StreamingASR:
    """Qwen3-ASR with vLLM-backed streaming state."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model = None

    def load(self) -> None:
        import os

        if os.path.isdir(self.cfg.asr_model):
            # Local weights: never let vLLM's safetensors probe hit the Hub.
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from qwen_asr import Qwen3ASRModel

        log.info("loading %s (vLLM, gpu_memory_utilization=%.2f)", self.cfg.asr_model, self.cfg.asr_gpu_memory)
        self.model = Qwen3ASRModel.LLM(
            model=self.cfg.asr_model,
            gpu_memory_utilization=self.cfg.asr_gpu_memory,
            max_model_len=self.cfg.asr_max_model_len,
            max_new_tokens=self.cfg.asr_max_new_tokens,
            disable_log_stats=True,
        )
        # Compile the decode paths now so the first real utterance does not pay
        # torch.compile/cudagraph warmup latency.
        state = self.begin()
        self.feed(state, np.zeros(int(16000 * 1.2), dtype=np.float32))
        self.finish(state)
        log.info("ASR ready")

    def begin(self):
        if self.model is None:
            raise RuntimeError("ASR is not loaded")
        return self.model.init_streaming_state(
            context=self.cfg.asr_context,
            unfixed_chunk_num=1,
            unfixed_token_num=5,
            chunk_size_sec=self.cfg.asr_chunk_sec,
        )

    def feed(self, state, audio: np.ndarray) -> tuple[str, str]:
        self.model.streaming_transcribe(audio, state)
        return self._text_language(state)

    def finish(self, state) -> tuple[str, str]:
        self.model.finish_streaming_transcribe(state)
        return self._text_language(state)

    @staticmethod
    def _text_language(state) -> tuple[str, str]:
        text = (state.text or "").strip()
        lang = (state.language or "").strip()
        return text, lang
