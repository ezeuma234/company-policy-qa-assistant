"""Helper that mimics the graders' quote check: markdown symbols and extra spaces are ignored."""
from __future__ import annotations

import re
from pathlib import Path

_MD_SYMBOLS = re.compile(r"[*#\-]")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _SPACES.sub(" ", _MD_SYMBOLS.sub("", text)).strip()


def quote_in_source(quote: str, source_text: str) -> bool:
    q = normalize(quote)
    return bool(q) and q in normalize(source_text)


def quote_in_file(quote: str, policies_dir: Path, doc_id: str) -> bool:
    path = Path(policies_dir) / f"{doc_id}.md"
    if not path.is_file():
        return False
    return quote_in_source(quote, path.read_text(encoding="utf-8-sig"))
