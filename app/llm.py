"""Talks to any OpenAI-compatible chat endpoint (Groq, Gemini, OpenRouter, Ollama, ...).

Only three settings are needed: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL.
"""
from __future__ import annotations

import logging
import time

import requests

log = logging.getLogger("policy_qa.llm")

TRANSIENT_STATUS = {429, 500, 502, 503, 504}


class LLMError(Exception):
    """The model provider could not give us an answer (-> HTTP 500 in the API)."""


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 25.0,
                 max_tokens: int = 700, retry_delay: float = 2.0):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.retry_delay = retry_delay

    def complete(self, messages: list[dict], deadline: float) -> str:
        """Return the model's text. `deadline` is a time.monotonic() value we must not pass."""
        if not self.model:
            raise LLMError("LLM_MODEL is not set")
        headers = {"Content-Type": "application/json"}
        if self.api_key:  # local servers such as Ollama need no key
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        last_problem = "unknown error"
        for attempt in (1, 2):
            remaining = deadline - time.monotonic()
            if remaining < 3:
                raise LLMError("time budget exhausted before the model answered")
            try:
                resp = requests.post(self.url, headers=headers, json=body,
                                     timeout=min(self.timeout, remaining))
            except requests.RequestException as exc:
                last_problem = f"connection problem ({type(exc).__name__})"
            else:
                if resp.status_code == 200:
                    try:
                        return resp.json()["choices"][0]["message"]["content"] or ""
                    except (ValueError, KeyError, IndexError, TypeError):
                        raise LLMError("unexpected response format from the model provider")
                last_problem = f"HTTP {resp.status_code}"
                if resp.status_code not in TRANSIENT_STATUS:
                    log.error("LLM call failed: %s %s", resp.status_code, resp.text[:300])
                    raise LLMError(f"model provider returned {last_problem}")
            log.warning("LLM attempt %d failed: %s", attempt, last_problem)
            if attempt == 1:
                time.sleep(min(self.retry_delay, max(0.0, deadline - time.monotonic() - 3)))
        raise LLMError(f"model provider unavailable ({last_problem})")
