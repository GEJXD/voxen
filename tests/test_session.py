import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.asr import StreamingASR
from app.config import Config
from app.file_input import FileInput
from app.pipeline import EventBus, Pipeline
from app.prompts import render_streaming_prompt
from app.server import build_parser, config_from_args, create_app
from app.transcript import Transcript, render_export
from app.vad import AudioEvent


def source(key=1, target="zh", **extra):
    return dict(id=key, lang="en", lang_label="English", target=target,
                target_label=target, start_ms=3723021, **extra)


class TranscriptTests(unittest.TestCase):
    def test_missing_and_late_translations(self):
        transcript = Transcript()
        transcript.apply(source(type="start"))
        transcript.apply(dict(type="mt", id=1, text="旧", target="zh", final=False))
        transcript.apply(source(type="asr", target="ja", text="hello"))
        transcript.apply(dict(type="mt", id=1, text="迟到", target="zh", final=True))
        self.assertEqual(transcript.rows[1]["tgt"], "")
        transcript.apply(source(type="final", target="ja", text="hello", end_ms=3723980))
        transcript.apply(source(2, type="start"))
        transcript.apply(dict(type="reset"))
        transcript.apply(dict(type="mt", id=1, text="こんにちは", target="ja", final=True))
        transcript.apply(dict(type="mt", id=1, text="古い", target="ja", final=False))
        self.assertEqual(list(transcript.rows), [1])
        self.assertEqual(render_export(transcript.rows.values(), "srt"),
                         "1\n01:02:03,021 --> 01:02:03,980\nhello\nこんにちは\n")

    def test_export_does_not_promote_drafts(self):
        transcript = Transcript()
        transcript.apply(source(type="start"))
        transcript.apply(dict(type="mt", id=1, text="草稿", target="zh", final=False))
        transcript.apply(source(type="final", text="<red> & blue", end_ms=3723980))
        self.assertEqual(render_export(transcript.rows.values(), "txt", "translation"), "")
        self.assertEqual(render_export(transcript.rows.values(), "vtt"),
                         "WEBVTT\n\n01:02:03.021 --> 01:02:03.980\n&lt;red&gt; &amp; blue\n")
        transcript.apply(dict(type="mt", id=1, text="", target="zh", final=True, failed=True))
        self.assertNotIn("草稿", render_export(transcript.rows.values(), "txt"))
        self.assertTrue(transcript.rows[1]["failed"])

    def test_glossary_is_scoped_to_current_source(self):
        prompt = render_streaming_prompt(target_language="zh", current_source="Voxen", history=["old"],
                                         is_final=True, glossary=(("VOXEN", "语音"), ("old", "旧")))
        self.assertIn("VOXEN → 语音", prompt)
        self.assertNotIn("旧", prompt)

    def test_default_config_and_cli_device_override_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.toml"
            path.write_text('input_file = "sound.wav"\ntarget = "nl"\n')
            parser = build_parser()
            cfg = config_from_args(parser.parse_args(["--config", str(path)]))
            self.assertEqual(cfg.input_file, str(path.parent / 'sound.wav'))
            self.assertEqual(cfg.target, 'nl')
            cfg = config_from_args(parser.parse_args(["--config", str(path), "--device=mic", "--target=de"]))
            self.assertEqual((cfg.input_file, cfg.device, cfg.target), ("", "mic", "de"))

    def test_invalid_recognition_options(self):
        for options in ({'asr_source': 'unsupported'}, {'asr_rollback': 0}, {'asr_rollback': 3.5},
                        {'asr_rollback': 32, 'asr_max_new_tokens': 32}, {'asr_gpu_memory': 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Config.load(overrides=options)

    def test_auto_waits_for_confirmation_but_forced_source_translates_immediately(self):
        for source, expected in [('auto', ['', 'zh']), ('en', ['zh']), ('yue', ['en'])]:
            with self.subTest(source=source):
                args = build_parser().parse_args(['--source', source, '--target', 'auto', '--asr-rollback', '3'])
                cfg = config_from_args(args)
                bus = EventBus()
                pipeline = Pipeline(cfg, bus)
                pipeline.asr = Mock()
                pipeline.asr.feed.return_value = ('Good morning', 'English')
                pipeline.mt.translate = Mock(return_value='翻译')
                pipeline._segmenter = Mock()
                pipeline._audio_loop = lambda: None
                with TestClient(create_app(cfg, pipeline, bus)) as client, client.websocket_connect('/ws') as ws:
                    init = ws.receive_json()
                    self.assertEqual((init['asr_source'], init['asr_rollback']), (source, 3))
                    self.assertEqual(ws.receive_json()['type'], 'status')
                    for i, target in enumerate(expected):
                        ev = AudioEvent('audio' if i else 'start', np.ones(512, dtype=np.float32))
                        pipeline._asr_q.put((0, ev))
                        if not i:
                            self.assertEqual(ws.receive_json()['type'], 'start')
                        update = ws.receive_json()
                        self.assertEqual((update['type'], update['target']), ('asr', target))
                    translated = ws.receive_json()
                    self.assertEqual((translated['type'], translated['target']), ('mt', expected[-1]))

    def test_stereo_file_resampling_preserves_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'stereo.wav'
            samples = np.zeros((24000 + 369, 2), dtype=np.float32)
            samples[:, 0] = .5
            sf.write(path, samples, 24000)
            frames = list(FileInput(str(path), 100).frames())
            self.assertTrue(all(0 < f.size <= 1600 for f in frames))
            mono = np.concatenate(frames)
            self.assertEqual(mono.shape, (16246,))
            self.assertAlmostEqual(float(mono[-100]), .25, places=3)

    def test_decoder_consumes_every_sample_once_including_tail(self):
        asr = StreamingASR(Config())
        state = SimpleNamespace(chunk_size_samples=10, buffer=np.empty(0), text="", language="English")
        chunks = []

        def consume(audio, decoder):
            data = np.concatenate([decoder.buffer, audio])
            complete = (data.size // decoder.chunk_size_samples) * decoder.chunk_size_samples
            chunks.extend(data[:complete])
            decoder.buffer = data[complete:]
            decoder.text = str(len(chunks))

        asr.model = Mock()
        asr.model.init_streaming_state.return_value = state
        asr.model.streaming_transcribe.side_effect = consume
        asr.model.finish_streaming_transcribe.side_effect = lambda decoder: chunks.extend(decoder.buffer)
        stream = asr.begin()
        partials = [asr.feed(stream, frame) for frame in np.array_split(np.arange(23), 5)]
        self.assertEqual([result[0] for result in partials if result], ['10', '20'])
        asr.finish(stream)
        self.assertEqual(chunks, list(range(23)))


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.bus = EventBus()
        cfg = Config(target="zh")
        self.pipeline = p = Pipeline(cfg, self.bus)
        p._segmenter = Mock()
        # Drive the real ASR/MT workers directly, without opening a device.
        p._audio_loop = lambda: None
        p.asr = Mock()
        p.asr.feed.return_value = ("Good morning", "English")
        p.asr.finish.return_value = ("Good morning!", "English")
        self.client = self.enterContext(TestClient(create_app(cfg, p, self.bus)))
        self.started, self.release = threading.Event(), threading.Event()
        self.addCleanup(self.release.set)

    def start_blocked_translation(self):
        def translate(prompt, *, on_partial, cancelled):
            if not self.started.is_set():
                self.started.set()
                self.release.wait(timeout=3)
                return "旧译文"
            return "Guten Morgen!" if "德语" in prompt else "早上好！"
        self.pipeline.mt.translate = translate
        self.send(AudioEvent("start", np.ones(512, dtype=np.float32)))
        self.assertTrue(self.started.wait(timeout=2))

    def send(self, event):
        self.pipeline._asr_q.put((self.pipeline._generation, event))

    def test_language_switch_invalidates_inflight_draft(self):
        with self.client.websocket_connect('/ws') as ws:
            self.start_blocked_translation()
            self.assertEqual(self.client.post('/api/target', json={'target': 'de'}).status_code, 200)
            self.send(AudioEvent('end', offset=32000))
            self.release.set()
            received = []
            while True:
                event = ws.receive_json()
                if event['type'] == 'mt':
                    received.append(event['text'])
                    if event['final']:
                        break
            self.assertEqual(set(received), {'Guten Morgen!'})
        with self.client.websocket_connect('/ws') as ws:
            row, = ws.receive_json()['rows']
            self.assertEqual((row['src'], row['tgt']), ('Good morning!', 'Guten Morgen!'))
        self.assertEqual(self.client.get('/api/export/srt?mode=translation').text,
                         '1\n00:00:00,000 --> 00:00:02,000\nGuten Morgen!\n')

    def test_clear_while_translating_prevents_old_context_returning(self):
        self.start_blocked_translation()
        self.client.post('/api/clear', json={}).raise_for_status()
        self.release.set()
        with self.client.websocket_connect('/ws') as ws:
            self.send(AudioEvent('start', np.ones(512, dtype=np.float32), offset=48000))
            self.send(AudioEvent('end', offset=64000))
            while True:
                event = ws.receive_json()
                if event['type'] == 'mt' and event['final']:
                    break
        row, = self.client.get('/api/history').json()['rows']
        self.assertEqual((row['id'], row['start_ms'], row['tgt']), (2, 3000, '早上好！'))

    def test_pause_removes_only_unfinished_speech(self):
        self.start_blocked_translation()
        self.client.post('/api/pause', json={'paused': True}).raise_for_status()
        self.release.set()
        with self.client.websocket_connect('/ws') as ws:
            snapshot = ws.receive_json()
            self.assertEqual(snapshot['state'], 'paused')
            self.assertEqual(snapshot['rows'], [])
        self.client.post('/api/pause', json={'paused': False}).raise_for_status()
        self.assertEqual(self.client.get('/api/status').json()['state'], 'running')
        self.assertEqual(self.client.post('/api/pause', json={'paused': 'no'}).status_code, 422)

    def test_invalid_dictionary_does_not_overwrite_terms(self):
        self.client.put('/api/glossary/zh', json={'API': '接口'}).raise_for_status()
        for terms in ({'A': '1', 'a': '2'}, {' ': 'empty'}, {'term': 'x' * 81}):
            self.assertEqual(self.client.put('/api/glossary/zh', json=terms).status_code, 400)
        self.assertEqual(self.client.get('/api/glossary/zh').json(), {'API': '接口'})
        self.assertEqual(self.client.get('/api/glossary/de').json(), {})
        self.assertEqual(self.client.get('/api/export/bad').status_code, 400)
