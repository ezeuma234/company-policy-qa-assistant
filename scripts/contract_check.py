#!/usr/bin/env python3
"""Smoke-test a RUNNING service against the API contract (needs the model key for step 6-7).

    python scripts/contract_check.py [--base-url http://localhost:8000]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.quotes import quote_in_file  # noqa: E402

results: list[tuple[bool, str]] = []


def check(ok: bool, label: str) -> None:
    results.append((ok, label))
    print(("PASS  " if ok else "FAIL  ") + label)


def is_json(r: requests.Response) -> bool:
    return r.headers.get("content-type", "").lower().startswith("application/json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.getenv("BASE_URL", "http://localhost:8000"))
    ap.add_argument("--policies", type=Path, default=ROOT / "policies")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    try:
        r = requests.get(f"{base}/health", timeout=10)
    except requests.RequestException as exc:
        print(f"Cannot reach {base}: {exc}\nIs the service running? (python -m app)")
        return 1
    check(r.status_code == 200 and r.json() == {"status": "ok"} and is_json(r), "GET /health -> 200 {'status': 'ok'}")

    def post(payload=None, raw=None):
        if raw is not None:
            return requests.post(f"{base}/ask", data=raw, headers={"Content-Type": "application/json"}, timeout=65)
        return requests.post(f"{base}/ask", json=payload, timeout=65)

    for label, resp in [
        ("missing question", post({})),
        ("empty question", post({"question": ""})),
        ("question of 1001 characters", post({"question": "x" * 1001})),
        ("invalid JSON body", post(raw="not json")),
    ]:
        ok = resp.status_code in (400, 422) and is_json(resp) and isinstance(resp.json().get("error"), str)
        check(ok, f"{label} -> 4xx with {{'error': ...}} (got {resp.status_code})")

    r = post({"question": "zzzz qqqq"})
    body = r.json() if is_json(r) else {}
    check(r.status_code == 200 and body.get("answered") is False and body.get("citations") == []
          and isinstance(body.get("answer"), str) and body.get("question") == "zzzz qqqq",
          "unrelated question -> 200, answered false, citations []")

    q = "How much paternity leave do I get?"
    t0 = time.time()
    r = post({"question": q})
    took = time.time() - t0
    if r.status_code != 200:
        check(False, f"real question -> 200 (got {r.status_code}: {r.text[:150]}) - is LLM_API_KEY / LLM_MODEL set?")
    else:
        b = r.json()
        check(list(b) == ["question", "answered", "answer", "citations"] and b["question"] == q,
              "answer has exactly the contract fields, question echoed")
        check(b["answered"] is True and len(b["citations"]) >= 1, f"answered with at least one citation: {b['answer'][:80]!r}")
        check(all(quote_in_file(c["quote"], args.policies, c["doc_id"]) and str(c["section"]).isdigit()
                  for c in b["citations"]), "every citation quote is found word for word in its policy file")
        check(took < 60, f"answered in {took:.1f}s (limit 60s)")

    r = post({"question": "Can I bring my dog to the office?"})
    b = r.json() if r.status_code == 200 else {}
    check(r.status_code == 200 and b.get("answered") is False and b.get("citations") == [],
          "dog question is refused with citations []")

    failed = [label for ok, label in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
