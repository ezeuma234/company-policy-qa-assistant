"""Tests the real HTTP layer. Skipped automatically if fastapi/httpx are not installed."""
import json
import unittest

try:
    from fastapi.testclient import TestClient
    from app.main import create_app
    HAVE_FASTAPI = True
except ImportError:  # pragma: no cover
    HAVE_FASTAPI = False

from tests.helpers import QUESTIONS, ScriptedLLM, make_assistant, smart_reply


@unittest.skipUnless(HAVE_FASTAPI, "fastapi / httpx not installed")
class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app(make_assistant(ScriptedLLM(smart_reply))))

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual((r.status_code, r.json()), (200, {"status": "ok"}))
        self.assertTrue(r.headers["content-type"].startswith("application/json"))

    def test_ask_answered_and_refused(self):
        r = self.client.post("/ask", json={"question": QUESTIONS[11]})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["answered"])
        r = self.client.post("/ask", json={"question": QUESTIONS[14]})
        self.assertEqual(r.json()["answered"], False)
        self.assertEqual(r.json()["citations"], [])

    def test_errors_have_the_contract_shape(self):
        for kwargs in ({"json": {}}, {"json": {"question": ""}}, {"json": {"question": "x" * 1001}},
                       {"content": "not json", "headers": {"content-type": "application/json"}},
                       {"content": b""}):
            r = self.client.post("/ask", **kwargs)
            self.assertEqual(r.status_code, 422, kwargs)
            self.assertEqual(list(r.json()), ["error"])


if __name__ == "__main__":
    unittest.main()
