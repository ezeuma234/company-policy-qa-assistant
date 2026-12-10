"""Shared test helpers: the 15 questions, gold lines, a scripted fake model, a fake provider."""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ingest import load_policies  # noqa: E402
from app.retrieval import PolicyRetriever  # noqa: E402
from app.qa import PolicyAssistant  # noqa: E402

POLICIES = ROOT / "policies"

QUESTIONS = {
    1: "How many days of annual leave do I get after my probation ends?",
    2: "How many unused leave days can I carry over into next year, and when do I have to use them?",
    3: "When do I need a medical certificate for sick leave?",
    4: "Which days am I expected to be in the office?",
    5: "How far in advance do I need to request an international trip?",
    6: "What is the deadline for submitting an expense claim?",
    7: "I lost my work laptop. What should I do?",
    8: "What is my yearly budget for training and courses?",
    9: "How much paternity leave do I get?",
    10: "A supplier sent me a gift worth NGN 25,000. Can I keep it?",
    11: "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?",
    12: "The company paid NGN 300,000 for my certification. If I resign 8 months after finishing it, what do I owe, and what happens to my unused annual leave?",
    13: "What percentage of my salary does the company contribute to my pension?",
    14: "Can I bring my dog to the office?",
    15: "What is the vesting schedule for employee stock options?",
}

# Text that MUST be among the lines shown to the model for each answerable question.
GOLD_LINES = {
    1: ["Full-time employees receive **20 working days**"],
    2: ["Up to **5 unused days** may be carried over", "Carried-over days must be used by **31 March**"],
    3: ["A medical certificate from a registered medical practitioner"],
    4: ["**Tuesday and Thursday** are anchor days"],
    5: ["International travel must be requested at least **21 days**"],
    6: ["Submit claims in the Spendly expense tool within **30 days**"],
    7: ["Report a lost or stolen device to IT Support"],
    8: ["learning budget of **NGN 400,000 per calendar year**"],
    9: ["Fathers and partners receive **10 working days**"],
    10: ["Gifts above NGN 15,000 must be"],
    11: ["Domestic hotels: maximum **NGN 80,000 per night**", "Items **above NGN 50,000**"],
    12: ["If the company pays for a single course", "When employment ends, any accrued but unused annual leave"],
}


def make_assistant(llm) -> PolicyAssistant:
    sections = load_policies(POLICIES)
    return PolicyAssistant(sections, PolicyRetriever(sections), llm, budget_seconds=30)


def numbered_lines(messages) -> dict[int, str]:
    """Parse '[n] text' lines out of the prompt the model receives."""
    user = messages[-1]["content"] if messages[-1]["role"] == "user" else messages[0]["content"]
    for m in messages:
        if m["role"] == "user" and "POLICY LINES" in m["content"]:
            user = m["content"]
            break
    return {int(n): t for n, t in re.findall(r"^\[(\d+)\] (.*)$", user, flags=re.M)}


def ids_containing(messages, *needles) -> list[int]:
    lines = numbered_lines(messages)
    return [n for n, t in lines.items() if any(x in t for x in needles)]


class ScriptedLLM:
    """A stand-in 'model' that returns a canned JSON reply. Used to test the plumbing only."""

    def __init__(self, reply):
        self.reply = reply  # callable(messages) -> str, or a list of strings (one per call)
        self.calls = 0
        self.last_messages = None

    def complete(self, messages, deadline):
        self.calls += 1
        self.last_messages = messages
        if callable(self.reply):
            return self.reply(messages)
        return self.reply[min(self.calls - 1, len(self.reply) - 1)]


def smart_reply(messages) -> str:
    """Behaves like a competent model on a few questions (picks lines by keyword)."""
    q = messages[-1]["content"] if messages[-1]["role"] == "user" else ""
    for m in messages:
        if m["role"] == "user" and "QUESTION" in m["content"]:
            q = m["content"].split("QUESTION", 1)[1]
            break
    if "hotel" in q:
        ev = ids_containing(messages, "Domestic hotels", "above NGN 50,000")
        return json.dumps({"reasoning": "70,000 < 80,000; >50,000 needs Finance", "answerable": True,
                           "answer": "Yes, NGN 70,000 is within the NGN 80,000 domestic limit. "
                                     "Because it is above NGN 50,000, both your line manager and Finance must approve. [1]",
                           "evidence": ev})
    if "pension" in q or "dog" in q or "stock" in q:
        return json.dumps({"reasoning": "not stated", "answerable": False, "answer": "", "evidence": []})
    return json.dumps({"reasoning": "x", "answerable": False, "answer": "", "evidence": []})


class FakeProvider:
    """A tiny local server that speaks the OpenAI chat-completions format."""

    def __init__(self, handler):
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                outer.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                status, payload, delay = handler(len(outer.requests), body)
                if delay:
                    time.sleep(delay)
                data = json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):  # silence
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def chat_payload(text: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}
