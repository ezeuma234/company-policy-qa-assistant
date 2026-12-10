#!/usr/bin/env python3
"""Run every test question against the RUNNING service and write results.csv.

    python scripts/run_eval.py                  # service on http://localhost:8000
    python scripts/run_eval.py --summary-only   # just count the outcomes in results.csv

The 'outcome' and 'notes' columns are only a SUGGESTION made by comparing each answer with
data/answer_key.json. Read every answer yourself, then correct results.csv by hand: the
graders re-grade it, and honest reporting of failures counts in your favour.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]
OUTCOMES = ["correct", "partially_correct", "incorrect", "correct_refusal", "wrong_refusal", "missed_refusal"]


def read_questions(path: Path) -> list[tuple[str, str]]:
    text = path.read_text(encoding="utf-8-sig")
    delimiter = "\t" if "\t" in text.splitlines()[0] else ","
    rows = [r for r in csv.reader(text.splitlines(), delimiter=delimiter) if r and any(c.strip() for c in r)]
    if rows and rows[0][0].strip().lower() == "id":
        header = [c.strip().lower() for c in rows[0]]
        qi = header.index("question") if "question" in header else 1
        return [(r[0].strip(), r[qi].strip()) for r in rows[1:]]
    return [(r[0].strip(), r[1].strip()) for r in rows]  # no header: id, question


def suggest(qid: str, resp: dict, key: dict) -> tuple[str, str]:
    expect = key.get(qid)
    if expect is None:
        return "", "AUTO: no answer key for this question - judge it yourself."
    answered = bool(resp.get("answered"))
    if expect["expect"] == "refuse":
        return ("missed_refusal", "AUTO: answered although the documents do not contain it - explain why.") \
            if answered else ("correct_refusal", "")
    if not answered:
        return "wrong_refusal", ("AUTO: refused although the documents answer it "
                                 f"(expected {', '.join(expect['must_cite'])}) - explain why (retrieval? model?).")
    text = resp.get("answer", "").lower()
    cited = {f"{c['doc_id']}#{c['section']}" for c in resp.get("citations", [])}
    missing_facts = [g[0] for g in expect["must_contain"] if not any(p in text for p in g)]
    missing_cites = [c for c in expect["must_cite"] if c not in cited]
    if not missing_facts and not missing_cites:
        return "correct", ""
    problems = []
    if missing_facts:
        problems.append("answer lacks expected facts: " + ", ".join(missing_facts))
    if missing_cites:
        problems.append("missing citations: " + ", ".join(missing_cites))
    got_something = len(missing_facts) < len(expect["must_contain"]) or len(missing_cites) < len(expect["must_cite"])
    return ("partially_correct" if got_something else "incorrect"), "AUTO: " + "; ".join(problems) + " - confirm and explain why."


def summarize(path: Path) -> None:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(r["outcome"].strip() for r in rows)
    failures = sum(counts[o] for o in ("partially_correct", "incorrect", "wrong_refusal", "missed_refusal"))
    print(f"\nSummary of {path.name} ({len(rows)} questions)")
    for o in OUTCOMES:
        print(f"  {o:18} {counts[o]}")
    unknown = {o: n for o, n in counts.items() if o not in OUTCOMES}
    if unknown:
        print(f"  !! unrecognised outcome values (fix them): {unknown}")
    print(f"\n  README line:  correct answers: {counts['correct']} | correct refusals: "
          f"{counts['correct_refusal']} | failures: {failures}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.getenv("BASE_URL", "http://localhost:8000"))
    ap.add_argument("--questions", type=Path, default=ROOT / "data" / "test_questions.csv")
    ap.add_argument("--key", type=Path, default=ROOT / "data" / "answer_key.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results.csv")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between questions (free tiers rate-limit)")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    if args.summary_only:
        summarize(args.out)
        return 0

    key = json.loads(args.key.read_text(encoding="utf-8")) if args.key.exists() else {}
    questions = read_questions(args.questions)
    rows = []
    for n, (qid, question) in enumerate(questions, 1):
        print(f"[{n}/{len(questions)}] {question[:80]}")
        try:
            r = requests.post(f"{args.base_url}/ask", json={"question": question}, timeout=65)
        except requests.RequestException as exc:
            print(f"    !! could not reach the service: {exc}")
            return 1
        if r.status_code != 200:
            print(f"    !! HTTP {r.status_code}: {r.text[:200]}")
            rows.append([qid, question, "", "", "", "incorrect",
                         f"AUTO: the service returned HTTP {r.status_code} ({r.text[:120]}) - fix and re-run."])
        else:
            resp = r.json()
            outcome, notes = suggest(qid, resp, key)
            cites = ";".join(dict.fromkeys(f"{c['doc_id']}#{c['section']}" for c in resp["citations"]))
            rows.append([qid, question, str(resp["answered"]).lower(), resp["answer"], cites, outcome, notes])
            print(f"    answered={resp['answered']}  suggested outcome: {outcome}")
        if n < len(questions):
            time.sleep(args.delay)

    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows)
    print(f"\nWrote {args.out}. The outcomes are SUGGESTIONS - read each answer and fix the file by hand.")
    summarize(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
