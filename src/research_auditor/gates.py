"""The checks a sentence has to pass before a reader sees it.

Order matters: cheap and certain first, a model last.

1. citation   the cited passage exists and was actually retrieved
2. numbers    every number, error, unit and ensemble name is in the cited passage, and belongs to
              the quantity the sentence says it does
3. entailment an NLI model reads the passage and the sentence, if gate 2 had no measurement to check

Gate 3 does not get a vote on sentences whose measurements already matched. On the development set it
threw out 31 of 103 correct ones there to catch 7 more bad ones, because it reads `g_A^s = -0.055(9)`
poorly. On sentences without measurements it earns its place.

Gates 1 and 2 are plain code. They cannot be talked out of a verdict by text in a document.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .lexicon import Concept, Lexicon
from .models.scorers import PairScorer
from .passages import Passage, sentence_spans
from .quantities import Match, Quantity, Verdict, check, parse

# Names like a09m130 or cB211.072.64. Letters and digits together, not a number with a unit.
_IDENT = re.compile(r"\b(?=[A-Za-z.\-]*\d)(?=[\d.\-]*[A-Za-z])[A-Za-z][A-Za-z0-9]*(?:[.\-][A-Za-z0-9]+)*\b")
_NOT_IDENT = re.compile(r"^(?:SU|SO|U|O|N|Nf|Q|x|L|T|b|P|Eq|Fig|Table|Ref|Sec|p|v|e|E|K|S|g|m|a|r|c|d|z|t)[\d.\-]*$|^\w\d$")


@dataclass
class Check:
    gate: str
    ok: bool
    detail: str = ""


@dataclass
class ClaimReport:
    text: str
    cites: list[str]
    checks: list[Check] = field(default_factory=list)
    numbers: list[dict[str, Any]] = field(default_factory=list)
    span: dict[str, Any] | None = None  # passage id and character range to highlight
    entailment: float | None = None

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)

    @property
    def problems(self) -> list[str]:
        return [c.detail for c in self.checks if not c.ok]


# --------------------------------------------------------------------------- numbers


def identifiers(text: str) -> list[str]:
    return [m[0] for m in _IDENT.finditer(text) if not _NOT_IDENT.match(m[0]) and len(m[0]) > 3]


def _attributed(text: str, q: Quantity, mentions: list[tuple[int, int, Concept]], qs: list[Quantity]) -> Concept | None:
    """The known quantity this number was written next to: `g_A = 1.27` or `the axial charge is 1.27`."""
    before = [m for m in mentions if m[1] <= q.start]
    if not before:
        return None
    _, end, concept = before[-1]
    gap = text[end : q.start]
    if len(gap) > 45 or any(end <= o.start < q.start for o in qs) or "respectively" in text[q.end : q.end + 120]:
        return None
    if re.search(r"[.;]\s|,\s(?:and|while|but|whereas)\b", gap):
        return None
    return concept


@dataclass
class NumberResult:
    match: Match
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.match.ok and not self.reason


def check_numbers(claim: str, source: str, lexicon: Lexicon | None = None) -> list[NumberResult]:
    """Match each number in the claim to one in the source, and make sure they measure the same thing."""
    lex = lexicon or Lexicon()
    cq, sq = parse(claim), parse(source)
    cm, sm = lex.mentions(claim), lex.mentions(source)
    subjects = {m[2] for m in cm}
    s_concept = {q.start: _attributed(source, q, sm, sq) for q in sq}
    out: list[NumberResult] = []
    for c in cq:
        concept = _attributed(claim, c, cm, cq)
        measured = bool(c.errors) or bool(c.unit) or c.quantum < 1
        if concept is None and len(subjects) == 1 and measured:
            concept = next(iter(subjects))
        same: list[Quantity] = []
        clash: list[Quantity] = []
        for s in sq:
            sc = s_concept[s.start]
            (clash if concept and sc and concept.clashes(sc) else same).append(s)
        best = check([c], same)[0]
        if best.ok or not clash:
            out.append(NumberResult(best))
            continue
        other = check([c], clash)[0]
        if other.ok and other.source is not None:
            sc = s_concept[other.source.start]
            out.append(
                NumberResult(
                    Match(c, other.source, Verdict.WRONG_SYMBOL),
                    f"{c.text} is the {sc} in the source, not the {concept}",
                )
            )
        else:
            out.append(NumberResult(min((best, other), key=lambda m: m.verdict.rank)))
    return out


def stated_concepts(text: str, lexicon: Lexicon) -> frozenset[Concept]:
    """The known quantities this text gives a measured value for."""
    mentions = lexicon.mentions(text)
    if not mentions:
        return frozenset()
    qs = parse(text)
    found = (_attributed(text, q, mentions, qs) for q in qs if q.errors or q.unit)
    return frozenset(c for c in found if c)


def states_value(text: str, wanted: set[Concept], lexicon: Lexicon) -> bool:
    return any(not w.clashes(c) for c in stated_concepts(text, lexicon) for w in wanted)


def _scope(claim: str, p: Passage) -> tuple[str, str]:
    """For a table, the rows that carry the ensemble named in the claim. Otherwise the whole passage."""
    if p.kind != "table" or not p.row_spans:
        return p.text, ""
    names = identifiers(claim)
    rows = [p.text[a:b] for a, b in p.row_spans if b > a]
    for name in names:
        hit = [r for r in rows if name in r]
        if hit and len(hit) < len(rows):
            caption = p.text[: next(a for a, b in p.row_spans if b > a)]
            return caption + " ".join(hit), name
    return p.text, ""


def number_gate(
    claim: str, passages: list[Passage], lexicon: Lexicon | None = None, context: str = ""
) -> tuple[Check, list[NumberResult]]:
    """`context` holds the paper and section titles, which may supply a name but not a value."""
    scopes = [_scope(claim, p) for p in passages]
    source = "\n".join(s for s, _ in scopes)
    results = check_numbers(claim, source, lexicon)
    whole = "\n".join(p.text for p in passages)
    bad = [r.reason or r.match.explain() for r in results if not r.ok]
    row = next((n for _, n in scopes if n), "")
    if bad and row:
        elsewhere = check_numbers(claim, whole, lexicon)
        if all(r.ok for r in elsewhere):
            bad = [f"the number is in the table, but not in the {row} row"]
    seen = re.sub(r"[\s_{}]", "", whole + context)
    missing = [n for n in identifiers(claim) if re.sub(r"[\s_{}]", "", n) not in seen]
    bad += [f"{n} is not named in the cited passage" for n in missing]
    if bad:
        return Check("numbers", False, "; ".join(bad)), results
    n = len(results)
    return Check("numbers", True, f"{n} number{'s' if n != 1 else ''} matched" if n else "no numbers to check"), results


# --------------------------------------------------------------------------- entailment


def windows(p: Passage) -> list[tuple[int, int]]:
    """Stretches of a passage to show the entailment model: rows of a table, else pairs of sentences."""
    if p.kind == "table":
        rows = [(a, b) for a, b in p.row_spans if b > a]
        return [(0, rows[0][0]), *rows] if rows and rows[0][0] else rows or [(0, len(p.text))]
    spans = sentence_spans(p.text)
    if len(spans) < 2:
        return [(0, len(p.text))]
    return [(spans[i][0], spans[i + 1][1]) for i in range(len(spans) - 1)] + spans


def best_window(
    claim: str, passages: list[Passage], scorer: PairScorer | None, results: list[NumberResult]
) -> tuple[float | None, dict[str, Any] | None]:
    """Entailment score of the best window, and the range worth highlighting."""
    texts = {m.match.source.text for m in results if m.ok and m.match.source}
    options: list[tuple[int, Passage, int, int]] = []
    for p in passages:
        for a, b in windows(p):
            options.append((sum(t in p.text[a:b] for t in texts), p, a, b))
    if not options:
        return None, None
    top = max(o[0] for o in options)
    keep = [o for o in options if o[0] == top] if top else options
    if scorer is None:
        _, p, a, b = min(keep, key=lambda o: o[3] - o[2]) if top else keep[0]
        return None, {"passage": p.id, "start": a, "end": b}
    pairs = [
        ((p.text[: p.row_spans[-1][0]][:300] + " " if p.kind == "table" and a else "") + p.text[a:b], claim)
        for _, p, a, b in keep
    ]
    pairs += [(p.text, claim) for p in passages]
    scores = scorer.score(pairs)
    i = max(range(len(keep)), key=lambda j: scores[j])
    _, p, a, b = keep[i]
    return max(scores), {"passage": p.id, "start": a, "end": b}


def locate(passages: list[Passage], results: list[NumberResult]) -> dict[str, Any] | None:
    """The shortest window that holds the matched measurements. Bare counts are everywhere, so they don't decide."""
    found = [m.match.source for m in results if m.ok and m.match.source]
    texts = {q.text for q in found if q.errors or q.unit or q.quantum < 1}
    if not texts:
        return None
    best = max(
        ((sum(t in p.text[a:b] for t in texts), a - b, p.id, a, b) for p in passages for a, b in windows(p)),
        default=None,
    )
    if best is None or not best[0]:
        return None
    _, _, pid, a, b = best
    return {"passage": pid, "start": a, "end": b, "values": sorted(texts)}


@dataclass(frozen=True)
class Thresholds:
    """Set on the development split of the claim benchmark. See eval/README.md."""

    entail: float = 0.5
    entail_with_numbers: float = 0.0  # 0 means the model is not asked when a measurement already matched


def audit_claim(
    text: str,
    cites: list[str],
    evidence: Mapping[str, Passage],
    *,
    scorer: PairScorer | None = None,
    lexicon: Lexicon | None = None,
    thresholds: Thresholds | None = None,
    context: Mapping[str, str] | None = None,
) -> ClaimReport:
    """Run every gate on one sentence. Later gates are skipped once a citation is unusable."""
    th = thresholds or Thresholds()
    rep = ClaimReport(text, list(cites))
    unknown = [c for c in cites if c not in evidence]
    if not cites:
        rep.checks.append(Check("citation", False, "no citation"))
        return rep
    if unknown:
        rep.checks.append(Check("citation", False, f"cites {', '.join(unknown)}, which was not retrieved"))
        return rep
    rep.checks.append(Check("citation", True, "cited passage was retrieved"))
    passages = [evidence[c] for c in cites]
    ctx = " ".join((context or {}).get(p.paper, "") + " " + p.section_title for p in passages)
    num, results = number_gate(text, passages, lexicon, ctx)
    rep.checks.append(num)
    rep.numbers = [
        {
            "claim": r.match.claim.text,
            "source": r.match.source.text if r.match.source else None,
            "verdict": str(r.match.verdict),
            "ok": r.ok,
            "note": r.reason,
        }
        for r in results
    ]
    measured = num.ok and any(q.errors or q.unit or q.quantum < 1 for q in (r.match.claim for r in results))
    bar = th.entail_with_numbers if measured else th.entail
    rep.entailment, rep.span = best_window(text, passages, scorer if bar > 0 else None, results)
    rep.span = locate(passages, results) or rep.span
    if rep.entailment is not None:
        rep.checks.append(Check("entailment", rep.entailment >= bar, f"entailment {rep.entailment:.2f}, needs {bar:.2f}"))
    return rep
