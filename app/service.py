"""The API contract in plain Python (no web framework), so it can be tested directly.

handle_ask() takes the raw request body and returns (HTTP status, JSON body).
"""
from __future__ import annotations

import json
import logging

from .llm import LLMError
from .qa import PolicyAssistant

log = logging.getLogger("policy_qa.service")

MAX_QUESTION_CHARS = 1000


def validate_question(raw_body: bytes) -> tuple[str | None, str | None]:
    """Return (question, None) if valid, otherwise (None, short error message)."""
    try:
        payload = json.loads(raw_body.decode("utf-8")) if raw_body else None
    except (ValueError, UnicodeDecodeError):
        return None, "Request body must be valid JSON."
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object."
    if "question" not in payload:
        return None, "Field 'question' is required."
    question = payload["question"]
    if not isinstance(question, str):
        return None, "Field 'question' must be a string."
    if not question.strip():
        return None, "Field 'question' must not be empty."
    if len(question) > MAX_QUESTION_CHARS:
        return None, f"Field 'question' must be at most {MAX_QUESTION_CHARS} characters."
    return question, None


def handle_ask(raw_body: bytes, assistant: PolicyAssistant) -> tuple[int, dict]:
    question, error = validate_question(raw_body)
    if error:
        return 422, {"error": error}
    try:
        return 200, assistant.ask(question)
    except LLMError as exc:
        log.error("model provider problem: %s", exc)
        return 500, {"error": f"The language model is unavailable: {exc}"}
    except Exception:  # never leak a stack trace to the caller
        log.exception("unexpected failure while answering")
        return 500, {"error": "Internal error while answering the question."}
