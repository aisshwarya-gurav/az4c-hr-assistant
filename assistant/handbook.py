"""Splitting the handbook into sections: one chunk per numbered section ("### 4.2 Earned leave").

Why one chunk per section: every answer must name its section, the sections are short (about 60 to 150 words), and
a section never mixes two policies. Fixed-size chunks would cut tables in half and mix sections together.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SECTION_HEADING = re.compile(r"^### ([A-Z]|\d+)\.(\d+) (.+)$")
CHAPTER_HEADING = re.compile(r"^## (.+)$")


@dataclass(frozen=True)
class Section:
    number: str        # "4.2" or "A.1"
    title: str         # "Earned leave"
    chapter: str       # "4. Kinds of leave"
    body: str          # the section's text, including tables and worked examples

    @property
    def label(self) -> str:
        """How the answer names the section, e.g. '4.2 Earned leave'."""
        return f"{self.number} {self.title}"

    @property
    def superseded(self) -> bool:
        """Appendix A holds old policies that are no longer in force: never answer from them."""
        return self.number.startswith("A.")


def parse_sections(markdown: str) -> list[Section]:
    """Every numbered section of the handbook, in order. Chapter introductions are not sections, so they are skipped."""
    sections: list[Section] = []
    chapter, current, lines = "", None, []

    def close() -> None:
        if current:
            sections.append(Section(current[0], current[1], chapter, "\n".join(lines).strip()))

    for line in markdown.splitlines():
        if heading := SECTION_HEADING.match(line):
            close()
            current, lines = (f"{heading[1]}.{heading[2]}", heading[3].strip()), []
        elif heading := CHAPTER_HEADING.match(line):
            close()
            chapter, current, lines = heading[1].strip(), None, []
        elif current:
            lines.append(line)
    close()
    return sections


def current_sections(markdown: str) -> list[Section]:
    """The sections we may answer from: everything except the superseded policies in Appendix A."""
    return [s for s in parse_sections(markdown) if not s.superseded]
