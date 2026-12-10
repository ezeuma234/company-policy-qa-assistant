import json
import unittest

from app.config import Settings
from app.llm import LLMClient, LLMError
from app.service import handle_ask
from app.quotes import quote_in_file
from tests.helpers import (POLICIES, QUESTIONS, FakeProvider, ScriptedLLM, chat_payload,
                           ids_containing, make_assistant, smart_reply)
import time
from pathlib import Path


def body(obj) -> bytes:
    return json.dumps(obj).encode()


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.a = make_assistant(ScriptedLLM(smart_reply))

    def assert_422(self, raw):
        status, resp = handle_ask(raw, self.a)
        self.assertEqual(status, 422)
        self.assertEqual(list(resp), ["error"])
        self.assertIsInstance(resp["error"], str)

    def test_bad_requests_get_422_with_error_field(self):
        for raw in (b"", b"not json", b"[]", b'"hi"', body({}), body({"question": 5}),
                    body({"question": ""}), body({"question": "   "}), body({"question": None}),
                    body({"question": "x" * 1001}), b"\xff\xfe"):
            self.assert_422(raw)

    def test_boundary_lengths_are_accepted(self):
        for q in ("a", "x" * 1000):
            status, resp = handle_ask(body({"question": q}), self.a)
            self.assertEqual(status, 200)
            self.assertEqual(resp["question"], q)

    def test_question_is_echoed_exactly(self):
        q = "  How much paternity leave do I get?  "
        status, resp = handle_ask(body({"question": q}), self.a)
        self.assertEqual(resp["question"], q)


class FailureTests(unittest.TestCase):
    def test_model_failure_is_500_not_a_fake_refusal(self):
        class Boom:
            def complete(self, messages, deadline):
                raise LLMError("provider down")
        status, resp = handle_ask(body({"question": QUESTIONS[1]}), make_assistant(Boom()))
        self.assertEqual(status, 500)
        self.assertIn("error", resp)

    def test_unexpected_exception_is_500_without_stack_trace(self):
        class Boom:
            def complete(self, messages, deadline):
                raise ValueError("secret internals")
        status, resp = handle_ask(body({"question": QUESTIONS[1]}), make_assistant(Boom()))
        self.assertEqual(status, 500)
        self.assertNotIn("secret", resp["error"])


class LLMClientTests(unittest.TestCase):
    def client(self, provider, **kw):
        return LLMClient(provider.base_url, "test-key", "fake-model", retry_delay=0.01, **kw)

    def msgs(self):
        return [{"role": "user", "content": "hi"}]

    def test_success_sends_expected_request(self):
        with FakeProvider(lambda n, b: (200, chat_payload("hello"), 0)) as p:
            out = self.client(p).complete(self.msgs(), time.monotonic() + 30)
            self.assertEqual(out, "hello")
            req = p.requests[0]
            self.assertEqual(req["path"], "/v1/chat/completions")
            self.assertEqual(req["headers"]["Authorization"], "Bearer test-key")
            self.assertEqual(req["body"]["model"], "fake-model")
            self.assertEqual(req["body"]["temperature"], 0)

    def test_no_authorization_header_without_a_key(self):
        with FakeProvider(lambda n, b: (200, chat_payload("ok"), 0)) as p:
            c = LLMClient(p.base_url, "", "m", retry_delay=0.01)
            c.complete(self.msgs(), time.monotonic() + 30)
            self.assertNotIn("Authorization", p.requests[0]["headers"])

    def test_rate_limit_is_retried_once(self):
        with FakeProvider(lambda n, b: (429, {}, 0) if n == 1 else (200, chat_payload("ok"), 0)) as p:
            self.assertEqual(self.client(p).complete(self.msgs(), time.monotonic() + 30), "ok")
            self.assertEqual(len(p.requests), 2)

    def test_persistent_server_error_raises(self):
        with FakeProvider(lambda n, b: (503, {}, 0)) as p:
            with self.assertRaises(LLMError):
                self.client(p).complete(self.msgs(), time.monotonic() + 30)
            self.assertEqual(len(p.requests), 2)

    def test_auth_error_is_not_retried(self):
        with FakeProvider(lambda n, b: (401, {"error": "bad key"}, 0)) as p:
            with self.assertRaises(LLMError):
                self.client(p).complete(self.msgs(), time.monotonic() + 30)
            self.assertEqual(len(p.requests), 1)

    def test_timeout_raises(self):
        with FakeProvider(lambda n, b: (200, chat_payload("late"), 1.0)) as p:
            with self.assertRaises(LLMError):
                self.client(p, timeout=0.2).complete(self.msgs(), time.monotonic() + 30)

    def test_malformed_provider_reply_raises(self):
        with FakeProvider(lambda n, b: (200, {"unexpected": True}, 0)) as p:
            with self.assertRaises(LLMError):
                self.client(p).complete(self.msgs(), time.monotonic() + 30)

    def test_missing_model_name_raises(self):
        with self.assertRaises(LLMError):
            LLMClient("http://x/v1", "k", "").complete(self.msgs(), time.monotonic() + 30)


class EndToEndTests(unittest.TestCase):
    """Real LLMClient + real pipeline + a fake provider that behaves like a competent model."""

    def test_full_path_over_http_to_the_provider(self):
        def provider(n, req_body):
            return 200, chat_payload(smart_reply(req_body["messages"])), 0
        with FakeProvider(provider) as p:
            llm = LLMClient(p.base_url, "k", "fake-model", retry_delay=0.01)
            a = make_assistant(llm)
            status, resp = handle_ask(body({"question": QUESTIONS[11]}), a)
            self.assertEqual(status, 200)
            self.assertTrue(resp["answered"])
            self.assertEqual(len(resp["citations"]), 2)
            for c in resp["citations"]:
                self.assertTrue(quote_in_file(c["quote"], POLICIES, c["doc_id"]))
            status, resp = handle_ask(body({"question": QUESTIONS[13]}), a)
            self.assertEqual((status, resp["answered"], resp["citations"]), (200, False, []))

    def test_provider_down_gives_500(self):
        with FakeProvider(lambda n, b: (503, {}, 0)) as p:
            a = make_assistant(LLMClient(p.base_url, "k", "m", retry_delay=0.01))
            status, resp = handle_ask(body({"question": QUESTIONS[1]}), a)
            self.assertEqual(status, 500)
            self.assertIn("error", resp)


if __name__ == "__main__":
    unittest.main()
