"""The passage: the unit that is retrieved, cited and highlighted."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

# A segment is ["t", text] for prose or ["m", latex, text] for math. Joining the text parts gives
# Passage.text exactly, so a character range in the text can be highlighted in the viewer.
Segment = list[str]


def seg_text(segs: list[Segment]) -> str:
    return "".join(s[-1] for s in segs)


@dataclass
class Passage:
    id: str  # "<arxiv id>:<anchor>", where the anchor is the paper's own HTML anchor
    paper: str
    section: str  # id of the enclosing section, the "parent" in parent-child retrieval
    section_title: str
    kind: str  # abstract, text, table, caption
    segs: list[Segment]
    grid: list[list[list[Segment]]] = field(default_factory=list)  # tables only: rows of cells
    row_spans: list[tuple[int, int]] = field(default_factory=list)  # text range of each grid row
    order: int = 0

    @property
    def text(self) -> str:
        return seg_text(self.segs)

    @property
    def anchor(self) -> str:
        return self.id.split(":", 1)[1].split("~")[0]

    def to_json(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in ([], None)}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Passage:
        d = dict(d)
        d["row_spans"] = [tuple(x) for x in d.get("row_spans", [])]
        return cls(**d)


@dataclass
class Paper:
    id: str
    version: str
    title: str
    authors: list[str]
    license: str
    url: str
    published: str = ""
    abstract: str = ""

    @property
    def short(self) -> str:
        first = self.authors[0].split()[-1] if self.authors else self.id
        return f"{first} et al." if len(self.authors) > 1 else first


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[⟨Α-Ωα-ω])")
_ABBREV = re.compile(r"\b(?:Refs?|Eqs?|Figs?|Secs?|Tabs?|e\.g|i\.e|et al|vs|cf|resp|approx|ca|Dr|Prof|No|App)\.$")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges of sentences. Good enough for papers; never drops text."""
    spans, start = [], 0
    for m in _SENT.finditer(text):
        if _ABBREV.search(text, max(0, m.start() - 12), m.start()):
            continue
        spans.append((start, m.start()))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans
