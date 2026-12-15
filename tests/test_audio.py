from __future__ import annotations

import io
import subprocess
import unittest
from unittest.mock import Mock, patch

import numpy as np

from app.audio import AudioCapture, CaptureError, list_sources, resolve_device, sources
from app.vad import WINDOW, SpeechSegmenter


class ScriptedSegmenter(SpeechSegmenter):
    """Check the exact model input stream, without loading a model or torch."""

    def __init__(self, decisions, **options):
        self.decisions = iter(decisions)
        self.scored = []
        super().__init__(Mock(), **{"frame_ms": 20, "silence_ms": 64,
                                    "min_utt_sec": 0.064, "preroll_ms": 0, **options})

    def _prob(self, window):
        self.scored.append(window.copy())
        return next(self.decisions)


def segments(events):
    return [(e.kind, e.offset, e.reason) for e in events if e.kind != "audio"]


class SegmenterTests(unittest.TestCase):
    def feed(self, vad, audio, frame_size):
        events = []
        for start in range(0, audio.size, frame_size):
            events.extend(vad.push(audio[start:start + frame_size]))
        events.extend(vad.finish())
        position = None
        for e in events:
            if e.kind == "start":
                self.assertIsNone(position)
                position = e.offset
            self.assertEqual(position, e.offset)
            if e.kind in ("audio", "start"):
                self.assertIsNotNone(e.audio)
                self.assertGreater(e.audio.size, 0)
                self.assertEqual(e.audio.dtype, np.float32)
                position += e.audio.size
                np.testing.assert_array_equal(e.audio, audio[e.offset:position])
            else:
                self.assertIsNone(e.audio)
                position = None
        self.assertIsNone(position)
        self.assertFalse(vad.active)
        self.assertEqual(vad.finish(), [])
        for i, window in enumerate(vad.scored):
            np.testing.assert_array_equal(window, audio[i * WINDOW:(i + 1) * WINDOW])
        self.assertEqual(len(vad.scored), audio.size // WINDOW)
        return segments(events)

    def test_onset_preroll_hysteresis_and_multiple_utterances_per_push(self):
        # One false onset; a pause interrupted by weak speech; two complete
        # utterances. The second pre-roll must not repeat the first ending.
        decisions = [0, 1, 0, 0, 1, 1, 0, .4, 0, 0, 0, 1, 1, 0, 0]
        audio = np.arange(len(decisions) * WINDOW, dtype=np.float32)
        for size in (80, 320, 512, 800, 1600, 3200, audio.size):
            for preroll in (0, 13, 45, 300):
                with self.subTest(size=size, preroll=preroll):
                    vad = ScriptedSegmenter(decisions, preroll_ms=preroll)
                    self.assertEqual(self.feed(vad, audio, size), [
                        ("start", max(0, 4 * WINDOW - preroll * 16), ""),
                        ("end", 10 * WINDOW, "silence"),
                        ("start", max(10 * WINDOW, 11 * WINDOW - preroll * 16), ""),
                        ("end", 15 * WINDOW, "silence"),
                    ])

    def test_minimum_counts_voice_not_padding_or_interrupted_silence(self):
        decisions = [0] * 6 + [1, 1, 0, 1, 0, 0, 0]
        audio = np.arange(len(decisions) * WINDOW, dtype=np.float32)
        for minimum, kind in ((.096, "end"), (.097, "cancel")):
            vad = ScriptedSegmenter(decisions, preroll_ms=200, silence_ms=65, min_utt_sec=minimum)
            self.assertEqual(self.feed(vad, audio, 320), [
                ("start", 0, ""), (kind, audio.size, "silence"),
            ])

    def test_max_length_cuts_are_contiguous_even_inside_a_window(self):
        decisions = [1, 1] + [.4] * 10
        audio = np.arange(len(decisions) * WINDOW + 275, dtype=np.float32)
        for size in (320, 512, 1600, audio.size):
            vad = ScriptedSegmenter(decisions, max_utt_sec=.1, preroll_ms=300)
            expected = []
            for i in range(0, audio.size, 1600):
                expected.append(("start", i, ""))
                expected.append(("end", min(i + 1600, audio.size),
                                 "max-length" if i + 1600 <= audio.size else "finish"))
            self.assertEqual(self.feed(vad, audio, size), expected)

    def test_short_pause_straddling_forced_cut_is_not_dropped(self):
        decisions = [1, 1, 1, 0, .4, 1, 0, 0]
        audio = np.arange(len(decisions) * WINDOW, dtype=np.float32)
        for size in (320, 1024, audio.size):
            vad = ScriptedSegmenter(decisions, max_utt_sec=.11)
            self.assertEqual(self.feed(vad, audio, size), [
                ("start", 0, ""), ("end", 1760, "max-length"),
                ("start", 1760, ""), ("end", 3520, "max-length"),
            ])

    def test_multiple_cuts_in_previous_onset_window(self):
        audio = np.arange(2 * WINDOW, dtype=np.float32)
        vad = ScriptedSegmenter([1, 1], max_utt_sec=.02, min_utt_sec=.02)
        self.assertEqual(self.feed(vad, audio, WINDOW), [
            ("start", 0, ""), ("end", 320, "max-length"),
            ("start", 320, ""), ("end", 640, "max-length"),
            ("start", 640, ""), ("end", 960, "max-length"),
            ("start", 960, ""), ("end", 1024, "finish"),
        ])

    def test_forced_boundary_followed_by_silence_has_no_phantom_utterance(self):
        decisions = [1] * 4 + [0, 0, 1, 0]
        audio = np.arange(len(decisions) * WINDOW, dtype=np.float32)
        vad = ScriptedSegmenter(decisions, max_utt_sec=.128)
        self.assertEqual(self.feed(vad, audio, 320), [
            ("start", 0, ""), ("end", 4 * WINDOW, "max-length"),
        ])

    def test_finish_drains_short_tail_and_preserves_timeline_until_reset(self):
        vad = ScriptedSegmenter([1, 1, 1, 1, 1, 1])
        self.assertEqual(vad.push(np.ones(700, dtype=np.float32)), [])
        self.assertEqual(vad.finish(), [])
        self.assertEqual(segments(vad.push(np.ones(1100))), [("start", 700, "")])
        self.assertTrue(vad.active)
        tail, end = vad.finish()
        self.assertEqual((tail.offset, tail.audio.size), (1724, 76))
        self.assertEqual((end.kind, end.offset), ("end", 1800))
        vad.push(np.zeros(512 + 76))
        np.testing.assert_array_equal(tail.audio, np.ones(76))
        vad.model.reset_states.reset_mock()
        vad.reset()
        vad.model.reset_states.assert_called_once_with()
        self.assertFalse(vad.active)
        self.assertEqual(vad.push(np.ones(WINDOW)), [])
        self.assertEqual(segments(vad.push(np.ones(WINDOW))), [("start", 0, "")])
        np.testing.assert_array_equal(vad.scored[-2], np.ones(WINDOW))

    def test_active_reset_discards_partial_window_and_speech(self):
        vad = ScriptedSegmenter([1, 1, 1, 0, 0])
        vad.push(np.ones(1111))
        self.assertTrue(vad.active)
        vad.reset()
        self.assertFalse(vad.active)
        self.assertEqual(vad.push(np.zeros(3 * WINDOW)), [])
        np.testing.assert_array_equal(vad.scored[-3], np.zeros(WINDOW))


@patch("app.audio.subprocess.run")
class DeviceTests(unittest.TestCase):
    def test_discovery_preserves_descriptions_and_order(self, run):
        run.return_value.stdout = '[{"name":"dev.monitor","description":"扬声器：音频"},{"name":"mic"}]'
        self.assertEqual(list_sources(), [
            {"name": "dev.monitor", "description": "扬声器：音频", "monitor": True},
            {"name": "mic", "description": "mic", "monitor": False},
        ])

    def test_legacy_discovery_uses_stable_locale(self, run):
        run.side_effect = [subprocess.CalledProcessError(1, "pactl"), Mock(stdout=(
            "Source #1\n\tName: dev.monitor\n\tDescription: 扬声器: stereo\n"
            "Source #2\n\tName: mic\n"))]
        self.assertEqual(list_sources(), [
            {"name": "dev.monitor", "description": "扬声器: stereo", "monitor": True},
            {"name": "mic", "description": "mic", "monitor": False},
        ])
        self.assertEqual(run.call_args.kwargs["env"]["LC_ALL"], "C")

    def test_short_listing_and_default_aliases(self, run):
        run.side_effect = [Mock(stdout="1\tdev.monitor\tfoo\n2  mic  bar\n"),
                           Mock(stdout="sink\n"), Mock(stdout="mic\n")]
        self.assertEqual(sources(), ["dev.monitor", "mic"])
        self.assertEqual(resolve_device(" default "), "sink.monitor")
        self.assertEqual(resolve_device("input"), "mic")
        self.assertEqual(resolve_device("custom.source"), "custom.source")

    def test_unavailable_pactl(self, run):
        run.side_effect = FileNotFoundError()
        self.assertEqual(list_sources(), [])
        self.assertEqual(sources(), [])
        with self.assertRaises(CaptureError):
            resolve_device("default")


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.capture = AudioCapture("mic.device", frame_ms=20)
        self.enterContext(patch("app.audio.sources", return_value=["mic.device"]))
        self.popen = self.enterContext(patch("app.audio.subprocess.Popen"))
        self.proc = self.popen.return_value
        self.proc.poll.return_value = None
        self.capture.start()
        self.addCleanup(self.capture.stop)

    def test_partial_reads_and_unexpected_eof(self):
        class FragmentedPipe(io.BytesIO):
            def readinto(self, dest):
                return super().readinto(dest[:33])

        samples = np.tile(np.array([-32768, 0, 32767, 1], dtype="<i2"), 80)
        self.proc.stdout = FragmentedPipe(samples.tobytes() + bytes(641))
        frames = self.capture.frames()
        first = next(frames)
        np.testing.assert_array_equal(next(frames), np.zeros(320))
        np.testing.assert_array_equal(first, samples.astype(np.float32) / 32768)
        with self.assertRaises(CaptureError):
            next(frames)

    def test_stop_during_read_and_immediate_restart(self):
        def interrupt(dest):
            self.capture.stop()
            self.popen.return_value = Mock(stdout=io.BytesIO(bytes(640)))
            self.capture.start()
            raise ValueError("closed")

        self.proc.stdout.readinto.side_effect = interrupt
        self.assertEqual(list(self.capture.frames()), [])
        self.proc.stdout.close.assert_called_once()
        np.testing.assert_array_equal(next(self.capture.frames()), np.zeros(320))

    def test_double_start_and_idempotent_forced_stop(self):
        with self.assertRaises(CaptureError):
            self.capture.start()
        self.proc.wait.side_effect = [subprocess.TimeoutExpired("parec", 1), -9]
        self.capture.stop()
        self.capture.stop()
        self.proc.terminate.assert_called_once()
        self.proc.kill.assert_called_once()
        self.proc.stdout.close.assert_called_once()
