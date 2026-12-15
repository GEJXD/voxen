"""Single-waveform Qwen3-ASR encoder, installed inside the vLLM worker."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, cast

import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from qwen_asr.core.vllm_backend.qwen3_asr import Qwen3ASRAudioEncoder


class IncrementalEncoder(nn.Module):
    """Reuse only identical CNN chunks and complete local-attention windows.

    Extending the waveform can change *old* log-mels (dynamic range clipping,
    STFT boundary padding). Compare the actual tower input, not audio duration.
    Only the previous request is retained, never the entire session.
    """

    def __init__(self, tower: nn.Module, engine: Path | None = None):
        super().__init__()
        self.tower = cast('Qwen3ASRAudioEncoder', tower)
        self.chunk = int(self.tower.n_window) * 2
        self.tokens = (self.chunk + 7) // 8
        self.group = int(self.tower.n_window_infer) // self.chunk
        self.window = self.group * self.tokens
        self._features: torch.Tensor | None = None
        self._cnn: torch.Tensor
        self._encoded: torch.Tensor
        self.cnn_hits = self.window_hits = self.chunks = self.windows = 0
        self.trt = None
        if engine is not None:
            from .trt_encoder import TensorRTWindow

            self.trt = TensorRTWindow(engine)
            # Do not keep a second GPU copy of the transformer weights.
            del tower.layers, tower.ln_post, tower.proj1, tower.proj2

    @property
    def dtype(self):
        return self.tower.dtype

    @property
    def device(self):
        return self.tower.device

    def _identical_chunks(self, mel: torch.Tensor) -> int:
        if self._features is None:
            return 0
        n = min(mel.shape[1], self._features.shape[1]) // self.chunk
        if not n:
            return 0
        end = n * self.chunk
        changed = (mel[:, :end] != self._features[:, :end]).reshape(mel.shape[0], n, self.chunk)
        flags: list[bool] = changed.any(dim=(0, 2)).tolist()
        return flags.index(True) if True in flags else n

    def _convolve(self, mel: torch.Tensor, width: int) -> torch.Tensor:
        # As in Qwen: the last chunk is padded to the longest chunk of the
        # *whole* request, not to the longest uncached chunk.
        tower = self.tower
        pad = -mel.size(1) % width
        if pad:
            mel = F.pad(mel, (0, pad))
        x = mel.view(mel.size(0), -1, width).transpose(0, 1).unsqueeze(1)
        x = F.gelu(tower.conv2d1(x))
        x = F.gelu(tower.conv2d2(x))
        x = F.gelu(tower.conv2d3(x))
        x = tower.conv_out(x.permute(0, 3, 1, 2).flatten(2))
        positions = cast(torch.Tensor, tower.positional_embedding.positional_embedding)
        return (x + positions[:x.size(1)].to(x.dtype)).flatten(0, 1)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.trt is not None:
            if x.size(0) <= self.window:
                return self.trt(x)
            return torch.cat([self.trt(part) for part in x.split(self.window)])
        bounds = [*range(0, x.shape[0], self.window), x.shape[0]]
        cu = torch.tensor(bounds, dtype=torch.int32, device=x.device)
        maximum = self.tower.compute_attn_mask_seqlen(cu)
        for layer in self.tower.layers:
            x = layer(x, cu, maximum)
        return self.tower.proj2(self.tower.act(self.tower.proj1(self.tower.ln_post(x))))

    def forward(self, input_features, feature_lens, aftercnn_lens):
        if feature_lens.numel() != 1:
            raise ValueError("incremental encoding requires one audio stream")
        frames = input_features.shape[1]
        full, remainder = divmod(frames, self.chunk)
        valid = full * self.tokens + (remainder + 7) // 8
        same = self._identical_chunks(input_features)
        cached = same * self.tokens
        complete = (same // self.group) * self.window
        self.cnn_hits += same
        self.window_hits += same // self.group
        self.chunks += full + bool(remainder)
        self.windows += (valid + self.window - 1) // self.window

        if cached == valid:
            cnn = self._cnn[:cached]
        else:
            fresh = self._convolve(input_features[:, same * self.chunk:], min(frames, self.chunk))
            fresh = fresh[:valid - cached]
            cnn = torch.cat((self._cnn[:cached], fresh)) if cached else fresh
        if complete == valid:
            output = self._encoded[:complete]
        else:
            suffix = self._transform(cnn[complete:])
            output = torch.cat((self._encoded[:complete], suffix)) if complete else suffix
        # vLLM can recycle its input storage as soon as forward returns.
        self._features = input_features[:, :full * self.chunk].clone()
        self._cnn = cnn
        self._encoded = output
        return output


class EncoderWorker:
    """vLLM injects this mixin into the worker that owns the GPU model."""

    if TYPE_CHECKING:
        get_model: Callable[[], Any]

    def install_voxen_encoder(self, engine: str | None) -> None:
        model = self.get_model()
        model.audio_tower = IncrementalEncoder(model.audio_tower, Path(engine) if engine else None)
