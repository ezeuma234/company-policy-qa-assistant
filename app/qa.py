"""Steps 4-6 - the pipeline: retrieve -> ask the model -> validate -> build citations.

Key design rule: the model NEVER writes a quote. It only points at line numbers, and
this code copies the exact text from the policy file. That is what guarantees that every
citation quote appears word for word in its source.
"""
from __future__ import annotations

import json
import logging
import re
import time

from .ingest import Section
from .llm import LLMClient, LLMError
from .prompt import build_messages, render_context
from .retrieval import PolicyRetriever

log = logging.getLogger("policy_qa.qa")

REFUSAL_ANSWER = "The policy documents do not contain information about this."

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_MARKER_RE = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")


def parse_model_json(text: str) -> dict | None:
    """Extract the JSON object from the model's reply (tolerates fences and <think> blocks)."""
    text = _THINK_RE.sub("", text or "").strip()
    text = _FENCE_RE.sub("", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _as_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    return None


def _as_ids(value) -> list[int]:
    if not isinstance(value, list):
        return []
    ids: list[int] = []
    for item in value:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            ids.append(item)
        elif isinstance(item, str) and item.strip().strip("[]").isdigit():
            ids.append(int(item.strip().strip("[]")))
    return ids


class PolicyAssistant:
    def __init__(self, sections: list[Section], retriever: PolicyRetriever, llm: LLMClient,
                 budget_seconds: float = 55.0):
        self.sections = sections
        self.retriever = retriever
        self.llm = llm
        self.budget = budget_seconds

    @staticmethod
    def refusal(question: str) -> dict:
        return {"question": question, "answered": False, "answer": REFUSAL_ANSWER, "citations": []}

    def ask(self, question: str) -> dict:
        deadline = time.monotonic() + self.budget

        # Retrieval gate: no overlap with any policy at all -> refuse without calling the model.
        sections = self.retriever.retrieve(question)
        if not sections:
            return self.refusal(question)

        context, index = render_context(sections)
        messages = build_messages(question, context)

        data = None
        for _ in range(2):  # a second try only if the reply was not valid JSON
            raw = self.llm.complete(messages, deadline)
            data = parse_model_json(raw)
            if data is not None:
                break
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "That was not a single valid JSON object. "
                                            "Reply again with ONLY the JSON object."},
            ]
        if data is None:
            raise LLMError("model did not return valid JSON")

        log.info("model reasoning: %s", data.get("reasoning"))

        answerable = _as_bool(data.get("answerable"))
        answer = data.get("answer")
        evidence = [i for i in dict.fromkeys(_as_ids(data.get("evidence"))) if i in index]

        # Refuse when the model says so, or when it gives an answer we cannot back with a
        # checkable citation (an uncited answer is not allowed).
        if answerable is not True or not isinstance(answer, str) or not answer.strip() or not evidence:
            if answerable is True:
                log.warning("answer without valid evidence was turned into a refusal")
            return self.refusal(question)

        citations, seen = [], set()
        for i in evidence:
            section, line = index[i]
            key = (section.doc_id, section.number, line)
            if key in seen:
                continue
            seen.add(key)
            citations.append({"doc_id": section.doc_id, "section": section.number, "quote": line})

        clean_answer = _MARKER_RE.sub("", answer).strip()
        return {"question": question, "answered": True, "answer": clean_answer, "citations": citations}
