"""Step 1 - Ingest: turn the policy Markdown files into sections and citable lines.

A *section* is one "## N. Heading" block of a policy. It is the unit we retrieve.
A *line* inside a section (a paragraph or a bullet) is the unit we quote.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SECTION_RE = re.compile(r"^##\s+(\d+)\.?\s+(.+?)\s*$")
TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")
CODE_RE = re.compile(r"Policy\s+([A-Z]+-\d+)")
BULLET_RE = re.compile(r"^[-*]\s+")


@dataclass(frozen=True)
class Section:
    doc_id: str  # file name without ".md", e.g. "04_business_travel_policy"
    doc_title: str  # e.g. "Business Travel Policy"
    policy_code: str  # e.g. "FIN-03" (may be "" if the file has none)
    number: str  # top-level section number as text, e.g. "4"
    heading: str  # e.g. "Accommodation"
    lines: tuple[str, ...]  # exact text of each line, bullet marker removed

    @property
    def label(self) -> str:
        code = f" ({self.policy_code})" if self.policy_code else ""
        return f"{self.doc_title}{code}, section {self.number}. {self.heading}"

    @property
    def search_text(self) -> str:
        # Title and heading are repeated/added so that "paternity leave" or
        # "carrying over" can match on the section name, not only its body.
        return " ".join(
            [self.doc_title, self.policy_code, self.heading, self.heading, *self.lines]
        )


def parse_policy(path: Path) -> list[Section]:
    doc_id = path.stem
    text = path.read_text(encoding="utf-8-sig")
    doc_title, policy_code = doc_id, ""
    sections: list[Section] = []
    current: dict | None = None

    def close_current() -> None:
        if current is not None:
            sections.append(
                Section(
                    doc_id=doc_id,
                    doc_title=doc_title,
                    policy_code=policy_code,
                    number=current["number"],
                    heading=current["heading"],
                    lines=tuple(current["lines"]),
                )
            )

    for raw in text.splitlines():
        line = raw.rstrip()
        m_section = SECTION_RE.match(line)
        if m_section:
            close_current()
            current = {"number": m_section.group(1), "heading": m_section.group(2), "lines": []}
            continue
        if current is None:
            # Header area (title, "Policy HR-01 · Version ..." line, fiction banner).
            m_title = TITLE_RE.match(line)
            if m_title and doc_title == doc_id:
                doc_title = m_title.group(1)
            m_code = CODE_RE.search(line)
            if m_code and not policy_code:
                policy_code = m_code.group(1)
            continue
        if line.strip():
            current["lines"].append(BULLET_RE.sub("", line.strip()))
    close_current()

    # The title/code are discovered before the first section, so rebuild with them.
    return [
        Section(s.doc_id, doc_title, policy_code, s.number, s.heading, s.lines) for s in sections
    ]


def load_policies(directory: Path) -> list[Section]:
    files = sorted(Path(directory).glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No .md policy files found in {directory}")
    sections: list[Section] = []
    for f in files:
        sections.extend(parse_policy(f))
    return sections
