"""Step 4 - Build the prompt. The wording of these rules is what makes the model
cite properly and refuse instead of guessing."""
from __future__ import annotations

from .ingest import Section

SYSTEM_PROMPT = """You are the policy assistant of Kestrel Nova Ltd. You answer employee questions \
using ONLY the numbered policy lines provided in the user message.

RULES
1. Use only facts that are written in the numbered lines. Never use outside knowledge, never \\
guess, never assume what a typical company does.
2. Being on the same topic is not enough. The lines must actually state the specific fact that \\
was asked about. Example: if the question is about bereavement leave and the lines only talk \\
about annual leave and sick leave, the question is NOT answerable.
3. If the question has several parts, answer every part the lines cover and say plainly which \\
part the policies do not cover. If nothing that was asked is covered, it is NOT answerable.
4. When the question gives numbers (an amount, a number of days or months), apply the policy \\
rules to those numbers and state the result: compare with limits, calculate percentages. Do the \\
arithmetic carefully. Also state who must approve, deadlines, and conditions when the lines give them.
5. Write the answer in plain English, 1 to 4 sentences, with the exact figures. No markdown, \\
no bullet points, no line numbers inside the answer text.
6. "evidence" lists the numbers of the lines your answer relies on, and nothing else. Every fact \\
in your answer must be backed by at least one listed line. If your answer uses lines from two \\
different policies, list lines from both.

Reply with ONE JSON object and nothing else, in exactly this shape:
{"reasoning": "<one or two sentences: which lines matter and any calculation>", \\
"answerable": true, "answer": "<the answer>", "evidence": [<line numbers>]}
If the question is not answerable use:
{"reasoning": "<why the lines do not state it>", "answerable": false, "answer": "", "evidence": []}
"""


def render_context(sections: list[Section]) -> tuple[str, dict[int, tuple[Section, str]]]:
    """Number every line of the retrieved sections.

    Returns the text for the prompt and an index {line number: (section, exact line)}.
    The model only ever points at numbers; the code looks up the exact text itself.
    """
    index: dict[int, tuple[Section, str]] = {}
    out: list[str] = []
    n = 0
    last_doc = None
    for section in sections:
        if section.doc_id != last_doc:
            code = f" ({section.policy_code})" if section.policy_code else ""
            out.append(f"=== {section.doc_title}{code} ===")
            last_doc = section.doc_id
        out.append(f"-- Section {section.number}. {section.heading}")
        for line in section.lines:
            n += 1
            index[n] = (section, line)
            out.append(f"[{n}] {line}")
    return "\n".join(out), index


def build_messages(question: str, context: str) -> list[dict]:
    user = f"POLICY LINES\n{context}\n\nQUESTION\n{question.strip()}\n\nRespond with the JSON object only."
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
