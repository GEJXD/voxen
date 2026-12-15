"""Build and execute a BF16 TensorRT engine for one Qwen audio attention window."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch

from .config import Config


def _trt() -> Any:
    try:
        import tensorrt_bindings as trt
    except ImportError as exc:
        raise RuntimeError("TensorRT unavailable; install requirements-trt.txt before building") from exc
    return trt


def engine_path(model: str) -> Path:
    trt = _trt()
    root = Path(model).resolve()
    if not root.is_dir():
        raise ValueError("TensorRT requires a local Qwen safetensors model directory")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The TensorRT encoder requires native CUDA BF16 support")
    files = [root / 'config.json', *sorted(root.glob('*.safetensors'))]
    # Keep the key stable when the project and its weights move together.
    metadata = []
    for file in files:
        info = file.stat()
        metadata.append((file.name, info.st_size, info.st_mtime_ns))
    identity = [trt.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability(), metadata]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
    return Path(__file__).resolve().parents[1] / 'engines' / f'audio-v1-{key}.plan'


class TensorRTWindow:
    def __init__(self, path: Path):
        trt = _trt()
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"TensorRT engine incompatible; rebuild {path} with --force")
        self.context = self.engine.create_execution_context()
        self.width = self.engine.get_tensor_shape('encoded')[-1]
        self.stream = torch.cuda.Stream()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.bfloat16 or not x.is_cuda:
            raise ValueError('Expected BF16 CUDA audio features')
        x = x.contiguous()
        output = x.new_empty((x.size(0), self.width))
        ctx = self.context
        # TensorRT synchronizes the default stream internally. Order its work
        # with CUDA events so PyTorch can safely reuse both buffers on return.
        caller = torch.cuda.current_stream(x.device)
        self.stream.wait_stream(caller)
        if not (ctx.set_input_shape('hidden', tuple(x.shape))
                and ctx.set_tensor_address('hidden', x.data_ptr())
                and ctx.set_tensor_address('encoded', output.data_ptr())
                and ctx.execute_async_v3(self.stream.cuda_stream)):
            raise RuntimeError('TensorRT audio encoder execution failed')
        caller.wait_stream(self.stream)
        return output


def _weights(root: Path) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    result = {}
    prefix = 'thinker.audio_tower.'
    for shard in sorted(root.glob('*.safetensors')):
        with safe_open(shard, framework='pt', device='cpu') as f:
            for key in f.keys():
                if key.startswith(prefix) and not key.startswith(prefix + 'conv'):
                    result[key[len(prefix):]] = f.get_tensor(key).to(torch.bfloat16)
    return result


def build(model: str, *, force: bool = False) -> Path:
    path = engine_path(model)
    if path.exists() and not force:
        return path
    trt = _trt()
    root = Path(model)
    cfg = json.loads((root / 'config.json').read_text())['thinker_config']['audio_config']
    if cfg['activation_function'] != 'gelu':
        raise ValueError('Expected a GELU audio encoder')
    width, heads = cfg['d_model'], cfg['encoder_attention_heads']
    dim = width // heads
    chunk = cfg['n_window'] * 2
    max_tokens = (cfg['n_window_infer'] // chunk) * ((chunk + 7) // 8)
    weights = _weights(root)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 2
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
    profile = builder.create_optimization_profile()
    profile.set_shape('hidden', (1, width), (max_tokens // 2, width), (max_tokens, width))
    config.add_optimization_profile(profile)
    matrix = trt.MatrixOperation
    op = trt.ElementWiseOperation
    # TensorRT constants borrow weights until build_serialized_network returns.
    weights['scale'] = torch.tensor([dim ** -.5], dtype=torch.bfloat16)

    def constant(key, shape=None):
        value = weights[key]
        raw = trt.Weights(trt.bfloat16, value.data_ptr(), value.numel())
        return network.add_constant(shape or tuple(value.shape), raw).get_output(0)

    def add(a, b):
        return network.add_elementwise(a, b, op.SUM).get_output(0)

    def linear(x, key):
        y = network.add_matrix_multiply(x, matrix.NONE, constant(key + '.weight'), matrix.TRANSPOSE).get_output(0)
        return add(y, constant(key + '.bias', (1, weights[key + '.bias'].numel())))

    def norm(x, key):
        scale = constant(key + '.weight', (1, width))
        bias = constant(key + '.bias', (1, width))
        layer = network.add_normalization(x, scale, bias, 1 << 1)
        layer.epsilon = 1e-5
        return layer.get_output(0)

    def gelu(x):
        return network.add_activation(x, trt.ActivationType.GELU_ERF).get_output(0)

    def project(x, key):
        layer = network.add_shuffle(linear(x, key))
        layer.reshape_dims = (-1, heads, dim)
        layer.second_transpose = (1, 0, 2)
        return layer.get_output(0)

    def attention(x, key):
        q, k, v = [project(x, f'{key}.{part}_proj') for part in 'qkv']
        scores = network.add_matrix_multiply(q, matrix.NONE, k, matrix.TRANSPOSE).get_output(0)
        scores = network.add_elementwise(scores, constant('scale', (1, 1, 1)), op.PROD).get_output(0)
        softmax = network.add_softmax(scores)
        softmax.axes = 1 << 2
        values = network.add_matrix_multiply(softmax.get_output(0), matrix.NONE, v, matrix.NONE).get_output(0)
        merged = network.add_shuffle(values)
        merged.first_transpose = (1, 0, 2)
        merged.reshape_dims = (-1, width)
        return linear(merged.get_output(0), key + '.out_proj')

    x = network.add_input('hidden', trt.bfloat16, (-1, width))
    for i in range(cfg['encoder_layers']):
        key = f'layers.{i}.'
        x = add(x, attention(norm(x, key + 'self_attn_layer_norm'), key + 'self_attn'))
        hidden = gelu(linear(norm(x, key + 'final_layer_norm'), key + 'fc1'))
        x = add(x, linear(hidden, key + 'fc2'))
    output = linear(gelu(linear(norm(x, 'ln_post'), 'proj1')), 'proj2')
    output.name = 'encoded'
    network.mark_output(output)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError('Could not compile the TensorRT audio encoder')
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        built = Path(temp) / 'encoder.plan'
        built.write_bytes(plan)
        os.replace(built, path)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=Config.asr_model)
    parser.add_argument('--force', action='store_true', help='replace the cached engine')
    args = parser.parse_args()
    print(build(args.model, force=args.force))
