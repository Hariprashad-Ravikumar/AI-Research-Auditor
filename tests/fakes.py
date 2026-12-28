"""Stand-ins for the models, so the graph can be tested without downloading anything."""

from __future__ import annotations

import re

from research_auditor.models.llm import LLMError, Usage
from research_auditor.passages import Paper, Passage
from research_auditor.store import Store


class ScriptedLLM:
    """Answers from a list per schema. Records every prompt it was sent."""

    name = "scripted"

    def __init__(self, **answers):
        self.answers = {k: list(v) for k, v in answers.items()}
        self.seen = []

    def ask(self, messages, schema, *, max_tokens=700):
        self.seen.append((schema.__name__, messages))
        queue = self.answers.get(schema.__name__, [])
        if not queue:
            raise LLMError("nothing scripted")
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        return schema.model_validate(item), Usage(1, 100, 20, 0.5)


class Overlap:
    """Share of the claim's words that the passage has. Enough to stand in for a cross-encoder."""

    name = "overlap"

    def __init__(self, flip=False):
        self.flip = flip

    def score(self, pairs):
        out = []
        for a, b in pairs:
            left, right = (b, a) if self.flip else (a, b)
            want = set(re.findall(r"[a-z]{4,}", right.lower()))
            have = set(re.findall(r"[a-z]{4,}", left.lower()))
            out.append(len(want & have) / max(1, len(want)))
        return out


def small_store():
    papers = [
        Paper(
            "2401.00001", "v1", "Nucleon charges from clover fermions", ["Ada One", "Bo Two"], "cc-by", "https://x/1"
        ),
        Paper("2401.00002", "v1", "Tensor charge with twisted mass", ["Cy Three"], "cc-by", "https://x/2"),
    ]

    def t(pid, sec, text):
        return Passage(pid, pid.split(":")[0], sec, sec, "text", [["t", text]])

    passages = [
        t("2401.00001:S1.p1", "Results", "The isovector axial charge is g_A = 1.246(28) in the continuum limit."),
        t("2401.00001:S1.p2", "Results", "The isovector tensor charge is g_T = 0.989(32) at 2 GeV."),
        t("2401.00002:S1.p1", "Results", "We obtain the isovector tensor charge g_T = 0.936(25) at 2 GeV."),
        t("2401.00002:S2.p1", "Setup", "The lattice spacing of ensemble cB211.072.64 is 0.0796(1) fm."),
    ]
    return Store(papers, passages)
