import asyncio
import json
import queue
import threading
import unittest
from unittest.mock import Mock, patch

import httpx

from app.config import Config
from app.mt import ASSISTANT, BOS, USER, Translator
from app.pipeline import EventBus, MTItem, Pipeline
from app.transcript import render_export


def event(content="", stop=False, **extra):
    data = dict(content=content, stop=stop, **extra)
    return b"data: " + json.dumps(data, ensure_ascii=False).encode() + b"\r\n\r\n"


class Stream(httpx.AsyncByteStream):
    def __init__(self, *chunks, stall=False):
        self.chunks = chunks
        self.stall = stall
        self.closed = threading.Event()

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.stall:
            await asyncio.Event().wait()

    async def aclose(self):
        self.closed.set()


def sse(stream):
    return httpx.Response(200, headers={"Content-Type": "text/event-stream; charset=UTF-8"}, stream=stream)


class TranslatorTests(unittest.TestCase):
    def client(self, handler):
        mt = Translator(Config())
        mt._client = httpx.AsyncClient(base_url=mt.cfg.mt_url, transport=httpx.MockTransport(handler))
        self.addCleanup(mt.close)
        return mt

    def test_split_utf8_and_control_tokens_with_terminal_delta(self):
        wire = b": ready\r\n\r\n" + b"".join(event(s, tokens=[i]) for i, s in enumerate((
            "  \n你", "<", "｜h", "y_place▁holder▁no▁", "102｜", ">好", "<｜hy_EOT｜>", "，\u2028世界", " <", " 5",
        ))) + event("！<｜hy_end▁of▁sentence｜>\n", True, stop_type="eos", tokens=[])
        stream = Stream(*(wire[i:i + 1] for i in range(len(wire))))
        handler = Mock(return_value=sse(stream))
        mt = self.client(handler)
        drafts = []
        result = mt.translate("test", on_partial=drafts.append)
        self.assertEqual(result, "你好，\u2028世界 < 5！")
        self.assertEqual(drafts, ["你", "你好", "你好，\u2028世界", "你好，\u2028世界 < 5"])
        self.assertTrue(stream.closed.is_set())
        request, = handler.call_args.args
        self.assertEqual((request.method, request.url.path), ("POST", "/completion"))
        payload = json.loads(request.content)
        self.assertEqual(payload["prompt"], BOS + USER + "test" + ASSISTANT)
        self.assertTrue(payload["stream"])

    def test_json_response_and_transient_retry_before_output(self):
        handler = Mock(side_effect=[httpx.Response(503), httpx.Response(200, json={"content": "  三 < 四  "})])
        drafts = []
        with self.assertLogs("app.mt", level="WARNING"):
            self.assertEqual(self.client(handler).translate("test", on_partial=drafts.append), "三 < 四")
        self.assertEqual(handler.call_count, 2)
        self.assertEqual(drafts, [])

    def test_no_retry_or_completion_after_interrupted_stream(self):
        for last in (b"", b"data: [DONE]\n\n", b"data: {\"content\":\"\xff\"}\n\n",
                     b'data: {"content":"\\ud800","stop":true}\n\n',
                     b'data: {"error":"bad"}\n\n', event(stop=True, truncated=True),
                     event(stop=True, stop_type="limit"), b'data: {"stop":tr'):
            with self.subTest(last=last):
                stream = Stream(event("片段"), last)
                handler = Mock(return_value=sse(stream))
                drafts = []
                with self.assertRaises(ValueError):
                    self.client(handler).translate("test", on_partial=drafts.append)
                self.assertEqual(drafts, ["片段"])
                self.assertEqual(handler.call_count, 1)
                self.assertTrue(stream.closed.is_set())

    def test_cancellation_during_prefill(self):
        started = threading.Event()
        closed = threading.Event()

        async def handler(request):
            started.set()
            try:
                await asyncio.wait_for(asyncio.Event().wait(), 2)
            finally:
                closed.set()

        self.assertIsNone(self.client(handler).translate("test", cancelled=started.is_set))
        self.assertTrue(closed.is_set())


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.events = queue.Queue()
        self.p = Pipeline(Config(), EventBus())
        self.p.bus.publish = self.events.put
        self.worker = threading.Thread(target=self.p._mt_loop, daemon=True)
        self.addCleanup(self.stop_worker)

    def stop_worker(self):
        with self.p._lock:
            self.p._stop.set()
            self.p._lock.notify_all()
        if self.worker.ident is not None:
            self.worker.join(timeout=2)
            self.assertFalse(self.worker.is_alive())

    def submit(self, source, final=False, key=1, supersede=False):
        with self.p._lock:
            if supersede:
                self.p._inflight = None
            self.p._pending[key] = MTItem(key, source, "zh", final, ())
            self.p._lock.notify_all()

    def receive(self):
        ev = self.events.get(timeout=2)
        self.assertEqual(ev["type"], "mt")
        return ev["text"], ev["final"], ev["failed"]

    def test_revision_holds_matching_prefix_and_flushes_latest(self):
        prompts = []

        def translate(prompt, *, on_partial, cancelled):
            prompts.append(prompt)
            on_partial("早")
            on_partial("早上")
            if len(prompts) == 1:
                return "早上好"
            on_partial("早上好")
            on_partial("早上好，")
            on_partial("早上好，张")
            return "早上好，张先生！"

        self.p.mt.translate = translate
        with patch("app.pipeline.time", monotonic=Mock(return_value=1.0)):
            self.worker.start()
            self.submit("Morning")
            self.assertEqual(self.receive(), ("早", False, False))
            self.assertEqual(self.receive(), ("早上好", False, False))
            self.submit("Morning, Mr Zhang!", final=True)
            self.assertEqual(self.receive(), ("早上好，", False, False))
            self.assertEqual(self.receive(), ("早上好，张先生！", True, False))
        self.assertIn("上一版译文：\n早上好", prompts[1])
        self.assertEqual(list(self.p._history), ["Morning, Mr Zhang!"])

    def test_superseded_stream_is_closed_before_replacement_and_not_reused(self):
        old = Stream(event("过期草稿"), stall=True)
        prompts = []

        def handler(request):
            prompts.append(json.loads(request.content)["prompt"])
            if len(prompts) == 1:
                return sse(old)
            if not old.closed.is_set():
                raise AssertionError("prior stream still active")
            return sse(Stream(event("新"), event("译文", True)))

        self.p.mt._client = httpx.AsyncClient(base_url=self.p.cfg.mt_url, transport=httpx.MockTransport(handler))
        self.worker.start()
        self.submit("one")
        self.assertEqual(self.receive(), ("过期草稿", False, False))
        self.submit("one two", final=True, supersede=True)
        self.assertEqual(self.receive(), ("新", False, False))
        self.assertEqual(self.receive(), ("新译文", True, False))
        self.assertNotIn("过期草稿", prompts[1])
        self.assertEqual(list(self.p._history), ["one two"])

    def test_stop_during_final_closes_stream_without_committing(self):
        stream = Stream(event("刚开始"), stall=True)
        self.p.mt._client = httpx.AsyncClient(base_url=self.p.cfg.mt_url,
                                              transport=httpx.MockTransport(lambda request: sse(stream)))
        self.worker.start()
        self.submit("interrupted", final=True)
        self.assertEqual(self.receive(), ("刚开始", False, False))
        self.stop_worker()
        self.assertTrue(stream.closed.is_set())
        self.assertTrue(self.events.empty())
        self.assertFalse(self.p._history)

    def test_failed_draft_and_final_never_reach_prompt_history_or_export(self):
        prompts = []

        def handler(request):
            prompts.append(json.loads(request.content)["prompt"])
            if len(prompts) < 3:
                return sse(Stream(event("未完成")))
            return sse(Stream(event("成功", True)))

        self.p.mt._client = httpx.AsyncClient(base_url=self.p.cfg.mt_url, transport=httpx.MockTransport(handler))
        transcript = self.p.bus.transcript
        row = dict(id=1, lang="en", lang_label="English", target="zh", target_label="中文", start_ms=0)
        transcript.apply(dict(type="start", **row))
        transcript.apply(dict(type="final", text="broken sentence", end_ms=450, **row))
        with self.assertLogs("app.pipeline", level="WARNING"):
            self.worker.start()
            self.submit("broken")
            draft = self.events.get(timeout=2)
            self.assertTrue(transcript.apply(draft))
            self.assertEqual(render_export(transcript.rows.values(), "txt", "translation"), "")
            self.submit("broken sentence", final=True)
            failed = self.events.get(timeout=2)
            self.assertTrue(transcript.apply(failed))
            self.assertEqual((failed["final"], failed["failed"]), (False, True))
        self.assertNotIn("未完成", prompts[1])
        self.assertFalse(transcript.rows[1]["mt_final"])
        self.submit("next", final=True, key=2)
        self.assertEqual(self.receive(), ("成功", True, False))
        self.assertNotIn("broken sentence", prompts[2])
        self.assertEqual(list(self.p._history), ["next"])
