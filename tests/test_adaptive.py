import queue
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.audio import SAMPLE_RATE
from app.config import Config
from app.pipeline import Pipeline
from app.vad import AudioEvent, SpeechSegmenter, WINDOW


class Segmenter(SpeechSegmenter):
    def __init__(self, **kwargs):
        super().__init__(None, frame_ms=100, **kwargs)

    def _prob(self, window):
        return float(window[0])


def audio(voice, pause=0):
    return np.repeat(np.array([1] * voice + [0] * pause, dtype=np.float32), WINDOW)


class SemanticTests(unittest.TestCase):
    def test_terminal_phrases(self):
        for text in ('We are done.', '“Where is she?”', '太好了，我们走吧！', '準備できました。'):
            with self.subTest(text=text):
                self.assertTrue(SpeechSegmenter.sentence_complete(text))
        for text in ('', 'Not finished,', 'Well then…', 'Not sure...', 'She asked Dr.', 'Here in the U.S.',
                     'This is an example, e.g.', 'The value is 3.', 'The value is 3.14.', 'Oh wow!',
                     'Okay!', '嗯嗯嗯嗯。', '今天工作结束。啊！', 'We finished. Hmm.'):
            with self.subTest(text=text):
                self.assertFalse(SpeechSegmenter.sentence_complete(text))

    def test_pause_and_contiguous_restart_in_one_frame(self):
        vad = Segmenter()
        speech = audio(22)
        start, = vad.push(speech)
        tail = np.concatenate([audio(0, 10), audio(20, 11)])
        pending, end, restart = vad.push(tail, semantic_end=speech.size)
        self.assertEqual((end.reason, end.offset), ('semantic', 32 * WINDOW))
        self.assertEqual((restart.kind, restart.offset), ('start', end.offset))
        # Reusing the old hint cannot cut the next sentence in the same push.
        self.assertTrue(vad.active)
        self.assertEqual(vad.finish()[0].offset, speech.size + tail.size)
        np.testing.assert_array_equal(np.concatenate([start.audio, pending.audio, restart.audio]),
                                      np.concatenate([speech, tail]))

    def test_rejected_hints_and_ordinary_limits(self):
        cases = [
            ({}, 21, audio(1, 9), None),                         # too brief
            ({}, 21, audio(9, 10), None),                        # late result
            ({}, 21, np.r_[audio(0, 2), audio(1, 10)], None),    # speech resumed
            ({}, 8, audio(0, 25), ('cancel', 'silence')),        # not enough speech
            ({'silence_ms': 200}, 21, audio(0, 10), ('end', 'silence')),
            ({'max_utt_sec': 0.93}, 21, audio(0, 10), ('end', 'max-length')),
        ]
        for opts, windows, tail, expected in cases:
            with self.subTest(opts=opts, windows=windows, samples=tail.size):
                vad = Segmenter(**opts)
                vad.push(audio(windows))
                events = vad.push(tail, semantic_end=windows * WINDOW)
                self.assertEqual([(e.kind, e.reason) for e in events if e.reason], [expected] if expected else [])
                if 'max_utt_sec' in opts:
                    self.assertEqual(events[-1].offset, round(0.93 * SAMPLE_RATE))


class Decoder:
    """Model-side remainder and controlled decode durations; no GPU or clock sleeps."""
    def __init__(self, texts=(), costs=()):
        self.texts = iter(texts)
        self.costs = iter(costs)
        self.chunks = []
        self.consumed = []
        self.now = 0.0

    def monotonic(self):
        return self.now

    def init_streaming_state(self, *, chunk_size_sec, **kwargs):
        return SimpleNamespace(chunk_size_samples=round(chunk_size_sec * SAMPLE_RATE), buffer=np.empty(0),
                               text='', language='English')

    def streaming_transcribe(self, frame, state):
        data = np.concatenate((state.buffer, frame))
        size = state.chunk_size_samples
        while data.size >= size:
            self.chunks.append(size / SAMPLE_RATE)
            self.consumed.append(data[:size])
            data = data[size:]
            self.now += next(self.costs, 0.08)
            state.text = next(self.texts, 'Still talking')
        state.buffer = data

    def finish_streaming_transcribe(self, state):
        self.consumed.append(state.buffer)
        state.text = 'The final revision.'


class PipelineTests(unittest.TestCase):
    def pipeline(self, model, **options):
        self.events = []
        p = Pipeline(Config(**options), SimpleNamespace(publish=self.events.append))
        p.asr.model = model
        self.addCleanup(p.mt.close)
        return p

    def drain(self, p, events):
        # Supply successive captures in the ASR worker's own thread, so no test
        # depends on the relative scheduling of the capture and decoder threads.
        def take(timeout):
            try:
                return next(events)
            except StopIteration:
                p._stop.set()
                raise queue.Empty

        with patch.object(p._asr_q, 'get', take), patch('app.pipeline.time', p.asr.model):
            p._asr_loop()
        self.assertFalse([e for e in self.events if e['type'] == 'error'])

    def frames(self, p, samples, initial_lag=0):
        for start in range(0, samples.size, 1600):
            block = samples[start:start + 1600]
            p._samples = max(initial_lag, start + block.size)
            yield 0, AudioEvent('audio' if start else 'start', block, offset=start)
        yield 0, AudioEvent('end', offset=samples.size)

    def test_slow_decoder_backs_off_then_recovers_without_losing_tail(self):
        model = Decoder(costs=[0.08, 1.5, 3.0])
        p = self.pipeline(model)
        samples = np.arange(15 * SAMPLE_RATE + 37, dtype=np.float32)
        self.drain(p, self.frames(p, samples))
        self.assertLess(model.chunks[0], 1)
        self.assertEqual(model.chunks[1], 1)
        self.assertGreater(model.chunks[2], 1)
        self.assertLessEqual(max(model.chunks), 2)
        self.assertEqual(model.chunks[-1], 1)
        np.testing.assert_array_equal(np.concatenate(model.consumed), samples)
        self.assertEqual(self.events[-1]['end_ms'], 15002)

    def test_backlog_small_base_and_fixed_mode(self):
        for base, adaptive, backlog in [(1.0, True, 3), (0.2, True, 0), (0.7, False, 3)]:
            with self.subTest(base=base, adaptive=adaptive, backlog=backlog):
                model = Decoder()
                p = self.pipeline(model, asr_chunk_sec=base, adaptive_asr=adaptive)
                self.drain(p, self.frames(p, audio(310), backlog * SAMPLE_RATE))
                if backlog and adaptive:
                    self.assertGreater(model.chunks[0], base)
                    self.assertEqual(model.chunks[-1], base)
                else:
                    self.assertEqual(set(model.chunks), {base})

    def test_early_close_only_after_stable_terminal_and_silence(self):
        sentence = 'We are finished.'
        for second, enabled, resumed, split in [(sentence, True, False, True),
                                                ('We are finishing.', True, False, False),
                                                (sentence, False, False, False),
                                                (sentence, True, True, False)]:
            with self.subTest(second=second, enabled=enabled, resumed=resumed):
                model = Decoder([sentence, second])
                p = self.pipeline(model, semantic_split=enabled, adaptive_asr=False, asr_chunk_sec=0.4)
                p._segmenter = Segmenter()
                p._samples = SAMPLE_RATE  # nonzero origin after reset

                def decode_pending():
                    pending = [p._asr_q.get_nowait() for _ in range(p._asr_q.qsize())]
                    self.drain(p, iter(pending))
                    p._stop.clear()

                def capture():
                    yield audio(15)
                    yield np.r_[audio(0, 2), audio(2, 6)] if resumed else audio(0, 10)
                    decode_pending()
                    yield audio(0, 5)

                p._consume(capture(), file=False)
                decode_pending()
                finals = [e for e in self.events if e['type'] == 'final']
                self.assertEqual(len(finals), int(split))
                self.assertEqual(p._semantic_splits, int(split))
                if split:
                    self.assertEqual((finals[0]['start_ms'], finals[0]['end_ms']), (1000, 1832))
                    self.assertEqual(finals[0]['text'], 'The final revision.')

    def test_terminal_recheck_is_short_and_temporary(self):
        model = Decoder(['We are done.', 'We are done.'])
        p = self.pipeline(model)
        self.drain(p, self.frames(p, audio(100)))
        self.assertLess(model.chunks[1], model.chunks[0])
        self.assertEqual(model.chunks[2], 1.0)
