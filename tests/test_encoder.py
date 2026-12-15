import unittest
from types import SimpleNamespace

import torch
from torch import nn

from app.config import Config
from app.encoder import IncrementalEncoder
from app.server import build_parser, config_from_args


class LocalAttention(nn.Module):
    def forward(self, x, bounds, _maximum):
        # Every feature in one attention window depends on all other features there.
        return torch.cat([part + part.mean(0) for part in x.split(bounds.diff().tolist())])


class TinyTower(nn.Module):
    n_window = 50
    n_window_infer = 800

    def __init__(self):
        super().__init__()
        self.conv2d1 = nn.AvgPool2d(2, ceil_mode=True)
        self.conv2d2 = nn.AvgPool2d(2, ceil_mode=True)
        self.conv2d3 = nn.AvgPool2d(2, ceil_mode=True)
        self.positional_embedding = SimpleNamespace(positional_embedding=torch.linspace(0, 1, 13)[:, None])
        self.layers = nn.ModuleList([LocalAttention()])
        self.conv_out = self.proj1 = self.proj2 = self.ln_post = self.act = nn.Identity()

    def compute_attn_mask_seqlen(self, _bounds):
        return None


class EncoderTests(unittest.TestCase):
    @staticmethod
    def infer(encoder, mel):
        frames = mel.size(1)
        length = (frames // 100) * 13 + (frames % 100 + 7) // 8
        result = encoder(mel, torch.tensor([frames]), torch.tensor([length]))
        if result.shape != (length, 2):
            raise AssertionError(f"unexpected feature shape {result.shape} for {frames} frames")
        return result

    def test_history_mutation_and_truncated_requests(self):
        original = torch.linspace(0, 1, 16 * 1713).view(16, -1)
        cached = IncrementalEncoder(TinyTower())
        for n in (37, 99, 100, 101, 799, 800, 813, 1600, 1713, 800, 100, 35):
            with self.subTest(frames=n):
                mel = original[:, :n]
                expected = self.infer(IncrementalEncoder(TinyTower()), mel)
                torch.testing.assert_close(self.infer(cached, mel), expected)
        before = self.infer(cached, original)
        self.assertGreater(cached.window_hits, 0)
        # A reused buffer with new values must invalidate a completed window.
        original[:, 200:220] += 1
        after = self.infer(cached, original)
        self.assertFalse(torch.equal(before, after))
        torch.testing.assert_close(after, self.infer(IncrementalEncoder(TinyTower()), original))

    def test_incomplete_window_changes_while_closed_window_is_preserved(self):
        cached = IncrementalEncoder(TinyTower())
        mel = torch.ones((16, 1200))
        first = self.infer(cached, mel)
        mel[:, -50:] = 3
        second = self.infer(cached, mel)
        self.assertEqual(cached.window_hits, 1)
        self.assertEqual(cached.cnn_hits, 11)
        self.assertTrue(torch.equal(first[:104], second[:104]))
        self.assertFalse(torch.equal(first[104], second[104]))

    def test_backend_and_timing_overrides(self):
        cfg = config_from_args(build_parser().parse_args([
            '--asr-backend', 'native', '--no-adaptive-asr', '--no-semantic-split',
        ]))
        self.assertEqual((cfg.asr_backend, cfg.adaptive_asr, cfg.semantic_split), ('native', False, False))
        for opts in ({'asr_backend': 'unknown'}, {'adaptive_asr': 'false'}, {'semantic_split': 1}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                Config.load(overrides=opts)
