"""The OpenRouter backend of sook.llm.Generator with the network mocked: request body, retries,
rejections, usage, and chunked saving in the evaluator so a failure keeps finished chunks."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error

from sook import llm


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def reply(text, prompt_tokens=10, completion_tokens=3, cost=0.001):
    body = {"choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "cost": cost}}
    return FakeResponse(json.dumps(body).encode())


def http_error(code):
    return urllib.error.HTTPError("https://x", code, "err", {}, io.BytesIO(b'{"error": "x"}'))


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key", "OPENROUTER_WORKERS": "4"})
        self.env.start()
        self.sleep = mock.patch.object(llm.time, "sleep")
        self.sleep.start()

    def tearDown(self):
        self.env.stop()
        self.sleep.stop()

    def test_requests_and_usage(self):
        sent = []

        def urlopen(req, timeout):
            body = json.loads(req.data)
            sent.append((req.full_url, req.headers.get("Authorization"), body))
            return reply("<think>hidden</think>{\"a\": " + body["messages"][0]["content"][-1] + "}")

        gen = llm.Generator("vendor/model", backend="openrouter", api_extra={"reasoning": {"enabled": False}})
        with mock.patch("urllib.request.urlopen", urlopen):
            out = gen(["p1", "p2", "p3"], 64)
        self.assertEqual(out, ['{"a": 1}', '{"a": 2}', '{"a": 3}'])  # order kept, thinking stripped
        url, auth, body = sent[0]
        self.assertTrue(url.endswith("/chat/completions"))
        self.assertEqual(auth, "Bearer test-key")
        self.assertEqual((body["model"], body["temperature"], body["max_tokens"]), ("vendor/model", 0, 64))
        self.assertEqual(body["reasoning"], {"enabled": False})
        self.assertEqual((gen.usage["requests"], gen.usage["prompt_tokens"]), (3, 30))
        self.assertAlmostEqual(gen.usage["cost"], 0.003)

    def test_retry_then_success(self):
        calls = iter([http_error(429), urllib.error.URLError("reset"), reply("ok")])

        def urlopen(req, timeout):
            r = next(calls)
            if isinstance(r, Exception):
                raise r
            return r

        gen = llm.Generator("m", backend="openrouter")
        with mock.patch("urllib.request.urlopen", urlopen):
            self.assertEqual(gen(["p"], 8), ["ok"])
        self.assertEqual(gen.usage["retries"], 2)

    def test_rejection_raises_at_once(self):
        gen = llm.Generator("m", backend="openrouter")
        with mock.patch("urllib.request.urlopen", side_effect=http_error(402)) as op:
            with self.assertRaises(RuntimeError):
                gen(["p"], 8)
        self.assertEqual(op.call_count, 1)

    def test_needs_key_and_no_adapter(self):
        with mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": ""}):
            with self.assertRaises(RuntimeError):
                llm.Generator("m", backend="openrouter")
        with self.assertRaises(ValueError):
            llm.Generator("m", backend="openrouter", adapter="x")

    def test_failed_chunk_keeps_earlier_ones(self):
        from sook.lm import evaluate as E
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "replies.jsonl"
            items = [(f"id{i}", f"prompt {i}") for i in range(5)]
            calls = []

            def generate(prompts, *_, **__):
                calls.append(len(prompts))
                if len(calls) == 2:
                    raise RuntimeError("API down")
                return [p.upper() for p in prompts]

            with self.assertRaises(RuntimeError):
                E.cached(store, items, "tag", lambda: generate, 8, "x", chunk=2)
            self.assertEqual(len(store.read_text().splitlines()), 2)  # the first chunk survived
            out = E.cached(store, items, "tag", lambda: lambda ps, *a, **k: [p.upper() for p in ps], 8, "x", chunk=2)
            self.assertEqual(out["id4"], "PROMPT 4")


class CostTests(unittest.TestCase):
    def test_cost(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("api_cost", Path(__file__).parents[1] / "scripts" / "api_cost.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        self.assertAlmostEqual(m.cost({"prompt": "0.000001", "completion": "0.000004"}, 2e6, 1e5), 2.4)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "f-test.jsonl").write_text(json.dumps({"prompt": "x" * 36}) + "\n")
            self.assertEqual(m.prompt_tokens(Path(tmp), ["f-test"]), (1, 10.0))


if __name__ == "__main__":
    unittest.main()
