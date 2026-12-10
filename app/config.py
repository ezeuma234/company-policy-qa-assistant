"""Settings, read from environment variables (and from a local .env file if present).

No secret is ever written in the code: the API key only comes from the environment.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:  # python-dotenv is optional at runtime; .env is just a convenience
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    policies_dir: Path
    top_docs: int  # how many whole policy documents are given to the model per question
    llm_base_url: str  # any OpenAI-compatible server (Groq, Gemini, Ollama, ...)
    llm_api_key: str
    llm_model: str
    llm_timeout: float  # seconds allowed for ONE call to the model
    llm_max_tokens: int
    request_budget: float  # total seconds allowed per /ask request (contract: 60)


def load_settings() -> Settings:
    return Settings(
        host=os.getenv("HOST", "0.0.0.0"),
        port=_env_int("PORT", 8000),
        policies_dir=Path(os.getenv("POLICIES_DIR", str(ROOT / "policies"))),
        top_docs=_env_int("TOP_DOCS", 3),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", ""),
        llm_timeout=_env_float("LLM_TIMEOUT", 25.0),
        llm_max_tokens=_env_int("LLM_MAX_TOKENS", 700),
        request_budget=_env_float("REQUEST_BUDGET", 55.0),
    )
