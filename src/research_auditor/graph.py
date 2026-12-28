"""The agent: a LangGraph state machine whose only exits are a verified answer or a refusal.

    route ─► plan ─► retrieve ─► grade ─► draft ─► verify ─► cover ─► finish
                        ▲          │                 │  ▲
                        └─ rewrite ◄┘        repair ◄┘──┘

Both loops are bounded by counters in the state, so the graph stops even if a model never agrees
with the gates.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import prompts
from .gates import ClaimReport, Thresholds, audit_claim, states_value
from .latex import to_text
from .lexicon import Lexicon
from .models.llm import LLM, LLMError, Usage
from .models.scorers import PairScorer
from .passages import Passage
from .quantities import parse, tension
from .tools import Tools


@dataclass(frozen=True)
class Config:
    max_rewrites: int = 2
    max_repairs: int = 2
    # Further sets of passages to read when the first does not answer the question. Off, because the two small
    # models in the benchmark gained one answer from it over 128 questions, for 28% and 47% more tokens.
    max_looks: int = 0
    pool: int = 40  # passages to grade per part
    keep: int = 6  # passages the writer sees
    relevance: float = 0.05  # calibrated in eval/README.md
    thresholds: Thresholds = field(default_factory=Thresholds)
    # Switches for the ablation study.
    plan: bool = True
    grade: bool = True
    numbers: bool = True
    entailment: bool = True
    cover: bool = True
    fast_path: bool = True


class State(TypedDict, total=False):
    question: str
    route: str
    parts: list[str]
    queries: dict[str, list[str]]  # part -> queries tried
    open: list[str]  # parts still without a relevant passage
    evidence: dict[str, Passage]  # passage id -> passage
    relevance: dict[str, float]
    labels: dict[str, str]  # P1 -> passage id
    history: list[dict[str, str]]
    missing: str
    reports: list[ClaimReport]
    dropped: list[ClaimReport]
    rewrites: int
    repairs: int
    looks: int
    answer: dict[str, Any]
    trace: list[dict[str, Any]]


_MULTI = re.compile(
    r"\b(compare|both|versus|vs|than|differ|difference|agree|consistent|tension|between|respectively|"
    r"and (?:what|which|how|the)|as well as|which of|each|combine|ratio)\b",
    re.I,
)


def route_question(q: str) -> str:
    """Simple lookups skip planning and rewriting. A rule is enough here and costs nothing."""
    return "loop" if _MULTI.search(q) or q.count("?") > 1 or len(q.split()) > 32 else "lookup"


class Auditor:
    """Wires models and tools into the graph. `ask` returns a plain dictionary, ready for JSON."""

    def __init__(
        self,
        tools: Tools,
        llm: LLM,
        *,
        relevance: PairScorer | None = None,
        entailment: PairScorer | None = None,
        config: Config | None = None,
        lexicon: Lexicon | None = None,
        helper: LLM | None = None,
    ) -> None:
        self.tools, self.llm = tools, llm
        self.helper = helper or llm  # planning, rewriting and coverage can use a cheaper model
        self.relevance, self.entailment = relevance, entailment
        self.cfg = config or Config()
        self.lex = lexicon or Lexicon()
        self.titles = {p["id"]: self._name(p) for p in tools.papers()}
        self.graph = self._build()

    @staticmethod
    def _name(p: dict[str, str]) -> str:
        authors = [a for a in p["authors"].split("; ") if a]
        who = authors[0].split()[-1] + (" et al." if len(authors) > 1 else "") if authors else p["id"]
        return f"{who}, {p['title']} (arXiv:{p['id']})"

    # ---- nodes

    def _route(self, s: State) -> State:
        r = route_question(s["question"]) if self.cfg.fast_path else "loop"
        return {"route": r, "trace": [_event("route", decision=r)]}

    def _plan(self, s: State) -> State:
        q, t = s["question"], _Timer()
        parts, usage = [q], Usage()
        if s["route"] == "loop" and self.cfg.plan:
            try:
                got, usage = self.helper.ask(prompts.plan(q), prompts.Plan, max_tokens=250)
                parts = [p.strip() for p in got.parts if p.strip()][:3] or [q]
            except LLMError as e:
                return {
                    "parts": [q],
                    "open": [q],
                    "queries": {q: [q]},
                    "trace": [*s["trace"], t.event("plan", e.usage, error=str(e))],
                }
        return {
            "parts": parts,
            "open": list(parts),
            "queries": {p: [p] for p in parts},
            "trace": [*s["trace"], t.event("plan", usage, parts=parts)],
        }

    def _retrieve(self, s: State) -> State:
        t = _Timer()
        evidence, new = dict(s.get("evidence", {})), {}
        for part in s["open"]:
            query = s["queries"][part][-1]
            hits = self.tools.search(query, self.cfg.pool)
            new[query] = [p.id for p in hits]
            evidence.update({p.id: p for p in hits})
        return {"evidence": evidence, "trace": [*s["trace"], t.event("retrieve", found=new)]}

    def _grade(self, s: State) -> State:
        """Gate 1. A cross-encoder scores each passage against the part of the question it should answer."""
        t = _Timer()
        scores, still_open, rows = dict(s.get("relevance", {})), [], {}
        ids = list(s["evidence"])
        for part in s["parts"]:
            if self.relevance is None or not self.cfg.grade:
                for r, pid in enumerate(ids):
                    scores[pid] = max(scores.get(pid, 0), 1 / (1 + r))
                continue
            got = self._score(part, [s["evidence"][i] for i in ids])
            best = max(got, default=0.0)
            if best < self.cfg.relevance:
                still_open.append(part)
            rows[part] = round(best, 3)
            for pid, v in zip(ids, got, strict=True):
                scores[pid] = max(scores.get(pid, 0.0), v)
        return {
            "relevance": scores,
            "open": still_open,
            "trace": [*s["trace"], t.event("grade", best=rows, open=still_open)],
        }

    def _score(self, part: str, passages: list[Passage]) -> list[float]:
        """Cross-encoder relevance. If the question wants a value of a known quantity, half of the score
        depends on the passage giving one: a paragraph about g_T is not a paragraph that reports g_T."""
        assert self.relevance is not None
        got = self.relevance.score([(part, self._context(p)) for p in passages])
        wanted = self.lex.asked(part)
        if not wanted:
            return got
        return [v if states_value(p.text, wanted, self.lex) else v / 2 for v, p in zip(got, passages, strict=True)]

    def _context(self, p: Passage) -> str:
        return f"{self.titles.get(p.paper, '')}. {p.section_title}. {p.text}"[:2400]

    def _rewrite(self, s: State) -> State:
        t, usage, queries = _Timer(), Usage(), {k: list(v) for k, v in s["queries"].items()}
        seen = list(dict.fromkeys(p.section_title for p in s["evidence"].values()))[:6]
        for part in s["open"]:
            try:
                got, u = self.helper.ask(prompts.rewrite(part, queries[part], seen), prompts.Rewrite, max_tokens=80)
                usage.add(u)
                queries[part].append(got.query.strip()[:300] or part)
            except LLMError:
                queries[part].append(" ".join(self.lex.expand(part)) or part)
        return {
            "queries": queries,
            "rewrites": s.get("rewrites", 0) + 1,
            "trace": [*s["trace"], t.event("rewrite", usage, queries={p: queries[p][-1] for p in s["open"]})],
        }

    def _pick(self, s: State) -> list[str]:
        """The passages the writer sees: the best for each part in turn, so no part is crowded out."""
        read = set(s.get("labels", {}).values())
        rel, ids = s["relevance"], [i for i in s["evidence"] if i not in read]
        if self.relevance is None or not self.cfg.grade or len(s["parts"]) == 1:
            return sorted(ids, key=lambda i: -rel.get(i, 0))[: self.cfg.keep]
        lists = []
        for part in s["parts"]:
            got = self._score(part, [s["evidence"][i] for i in ids])
            lists.append([i for _, i in sorted(zip(got, ids, strict=True), key=lambda x: -x[0])])
        out: list[str] = []
        for tier in zip(*lists, strict=True):
            out += [i for i in dict.fromkeys(tier) if i not in out]
            if len(out) >= self.cfg.keep:
                break
        return out[: self.cfg.keep]

    def _draft(self, s: State) -> State:
        t = _Timer()
        chosen = self._pick(s)
        before = s.get("labels", {})
        new = {f"P{len(before) + n + 1}": pid for n, pid in enumerate(chosen)}
        labels, kept = {**before, **new}, [r for r in s.get("reports", []) if r.ok]
        shown = "\n\n".join(
            prompts.show(s["evidence"][pid], lab, self.titles.get(s["evidence"][pid].paper, "")) for lab, pid in new.items()
        )
        msgs = prompts.draft(s["question"], s["parts"], shown, [r.text for r in kept])
        try:
            got, usage = self.llm.ask(msgs, prompts.Draft)
        except LLMError as e:
            return {
                "labels": labels,
                "reports": kept,
                "missing": s.get("missing", ""),
                "history": msgs,
                "trace": [*s["trace"], t.event("draft", e.usage, error=str(e))],
            }
        claims = [(clean(c.text), c.passages) for c in got.claims]
        gaps = [text for text, _ in claims if NO_ANSWER.search(text)]  # "the passages do not state it" is not a claim
        have = {r.text for r in kept}
        reports = [
            ClaimReport(text, _ids(cites, labels)) for text, cites in claims if text and text not in gaps and text not in have
        ]
        return {
            "labels": labels,
            "reports": kept + reports[:8],
            "missing": _said(got.missing) or " ".join(gaps) or ("" if reports else s.get("missing", "")),
            "history": [*msgs, {"role": "assistant", "content": got.model_dump_json()}],
            "trace": [
                *s["trace"],
                t.event("draft", usage, passages=chosen, claims=[r.text for r in reports], missing=got.missing),
            ],
        }

    def _verify(self, s: State) -> State:
        """Gates 2 to 4 on every claim that has not passed yet. A wrong label is fixed here without a model."""
        t = _Timer()
        shown = {pid: s["evidence"][pid] for pid in s["labels"].values()}
        out = []
        for r in s["reports"]:
            if r.ok:
                out.append(r)
                continue
            rep = self._audit(r.text, r.cites, shown)
            if not rep.ok:
                for pid in shown:  # the sentence may be right and the label wrong
                    if pid not in r.cites and parse(r.text):
                        alt = self._audit(r.text, [pid], shown)
                        if alt.ok:
                            rep = alt
                            break
            out.append(rep)
        return {
            "reports": out,
            "trace": [
                *s["trace"],
                t.event(
                    "verify",
                    claims=[{"text": r.text, "ok": r.ok, "problems": r.problems, "entailment": r.entailment} for r in out],
                ),
            ],
        }

    def _audit(self, text: str, cites: list[str], shown: dict[str, Passage]) -> ClaimReport:
        rep = audit_claim(
            text,
            cites,
            shown,
            scorer=self.entailment if self.cfg.entailment else None,
            lexicon=self.lex,
            thresholds=self.cfg.thresholds,
            context=self.titles,
        )
        if not self.cfg.numbers:
            rep.checks = [c for c in rep.checks if c.gate != "numbers"]
        return rep

    def _repair(self, s: State) -> State:
        t = _Timer()
        bad = [r for r in s["reports"] if not r.ok]
        problems = "\n".join(f'- "{r.text}" ({"; ".join(_plain(r))})' for r in bad)
        kept = [r for r in s["reports"] if r.ok]
        back = {pid: lab for lab, pid in s["labels"].items()}
        for pid, lab in back.items():
            problems = problems.replace(pid, lab)
        try:
            got, usage = self.llm.ask(prompts.repair(s["history"], problems), prompts.Repair, max_tokens=500)
        except LLMError as e:
            return {"repairs": s.get("repairs", 0) + 1, "trace": [*s["trace"], t.event("repair", e.usage, error=str(e))]}
        have = {r.text for r in s["reports"]}
        fresh = [
            ClaimReport(text, _ids(cites, s["labels"]))
            for text, cites in ((clean(c.text), c.passages) for c in got.claims)
            if text and text not in have and not NO_ANSWER.search(text)
        ]
        return {
            "reports": kept + fresh[: len(bad) + 1],
            "dropped": [*s.get("dropped", []), *bad],
            "repairs": s.get("repairs", 0) + 1,
            "trace": [*s["trace"], t.event("repair", usage, sent=problems, returned=[f.text for f in fresh])],
        }

    def _cover(self, s: State) -> State:
        """Verified sentences can still miss the point. Ask whether they answer the question."""
        t = _Timer()
        good = [r for r in s["reports"] if r.ok]
        missing = s.get("missing", "")
        asked = next((e.get("facts") for e in reversed(s["trace"]) if e["step"] == "cover"), None)
        if not good or not self.cfg.cover or asked == len(good):  # nothing new since the last time
            return {"trace": s["trace"]}
        try:
            got, usage = self.helper.ask(
                prompts.coverage(s["question"], [self._sourced(r) for r in good]), prompts.Coverage, max_tokens=160
            )
        except LLMError as e:
            return {"trace": [*s["trace"], t.event("cover", e.usage, error=str(e))]}
        state: State = {
            "trace": [*s["trace"], t.event("cover", usage, answered=got.answered, missing=got.missing, facts=len(good))]
        }
        if not got.answered:
            state["missing"] = _said(got.missing) or missing or "the passages found do not answer the question"
            state["reports"] = s["reports"]
        else:
            state["missing"] = ""
        return state

    def _look_again(self, s: State) -> State:
        """The passages read so far do not answer the question, so search for what is missing. The next draft
        gets the best passages it has not seen yet, and keeps the claims that already passed."""
        t = _Timer()
        query = f"{s['question']} {s.get('missing', '')}"[:500]
        hits = self.tools.search(query, self.cfg.pool)
        evidence = {**s["evidence"], **{p.id: p for p in hits}}
        relevance = dict(s["relevance"])
        fresh = [p for p in hits if p.id not in relevance]
        got = self._score(s["question"], fresh) if self.relevance and self.cfg.grade and fresh else [0.0] * len(fresh)
        relevance.update({p.id: v for p, v in zip(fresh, got, strict=True)})
        return {
            "evidence": evidence,
            "relevance": relevance,
            "looks": s.get("looks", 0) + 1,
            "repairs": 0,
            "dropped": [*s.get("dropped", []), *(r for r in s["reports"] if not r.ok)],
            "reports": [r for r in s["reports"] if r.ok],
            "trace": [*s["trace"], t.event("look_again", query=query, new=len(fresh))],
        }

    def _sourced(self, r: ClaimReport) -> str:
        """The claim with the paper it cites, so the check can see whose result it is."""
        names = dict.fromkeys(self.titles.get(c.split(":")[0], c) for c in r.cites)
        return f"[{'; '.join(names)}] {r.text}"

    def _finish(self, s: State) -> State:
        good = [r for r in s["reports"] if r.ok]
        bad = [*s.get("dropped", []), *(r for r in s["reports"] if not r.ok)]
        missing = s.get("missing", "")
        covered = next((e for e in reversed(s["trace"]) if e["step"] == "cover"), None)
        refused = not good or (covered is not None and covered.get("answered") is False)
        if refused and not missing:
            missing = "no passage in these papers states it" if not bad else "the draft did not survive the checks"
        cited = {c for r in good for c in r.cites}
        answer = {
            "question": s["question"],
            "status": "refused" if refused else "answered",
            "claims": [asdict(r) | {"ok": True} for r in good],
            "removed": [asdict(r) | {"ok": False, "problems": r.problems} for r in bad],
            "missing": missing if refused else "",
            "agreement": [] if refused else _agreement(good),
            "passages": {pid: s["evidence"][pid].to_json() for pid in s["labels"].values()},
            "cited": sorted(cited),
            "route": s["route"],
            "rewrites": s.get("rewrites", 0),
            "repairs": s.get("repairs", 0),
        }
        return {"answer": answer}

    # ---- edges

    def _after_grade(self, s: State) -> str:
        if s["open"] and s.get("rewrites", 0) < self.cfg.max_rewrites:
            return "rewrite"
        return "draft"

    def _after_verify(self, s: State) -> str:
        if any(not r.ok for r in s["reports"]) and s.get("repairs", 0) < self.cfg.max_repairs:
            return "repair"
        return "cover"

    def _after_cover(self, s: State) -> str:
        last = s["trace"][-1]
        answered = last["step"] == "cover" and last.get("answered", True)
        unread = len(s["evidence"]) > len(s["labels"])
        if self.cfg.cover and not answered and unread and s.get("looks", 0) < self.cfg.max_looks:
            return "look_again"
        return "finish"

    def _build(self) -> Any:
        g = StateGraph(State)
        for name in (
            "route",
            "plan",
            "retrieve",
            "grade",
            "rewrite",
            "draft",
            "verify",
            "repair",
            "cover",
            "look_again",
            "finish",
        ):
            g.add_node(name, getattr(self, f"_{name}"))
        g.add_edge(START, "route")
        for a, b in (
            ("route", "plan"),
            ("plan", "retrieve"),
            ("retrieve", "grade"),
            ("rewrite", "retrieve"),
            ("draft", "verify"),
            ("repair", "verify"),
            ("look_again", "draft"),
            ("finish", END),
        ):
            g.add_edge(a, b)
        g.add_conditional_edges("grade", self._after_grade, ["rewrite", "draft"])
        g.add_conditional_edges("verify", self._after_verify, ["repair", "cover"])
        g.add_conditional_edges("cover", self._after_cover, ["look_again", "finish"])
        return g.compile()

    # ---- entry points

    def stream(self, question: str) -> Iterator[tuple[str, State]]:
        """Yield (node, state update) as each step finishes."""
        question = question.strip()[:1000]
        if not question:
            raise ValueError("empty question")
        limit = 12 + 2 * self.cfg.max_rewrites + (1 + self.cfg.max_looks) * (4 + 2 * self.cfg.max_repairs)
        for step in self.graph.stream({"question": question, "trace": []}, {"recursion_limit": limit}, stream_mode="updates"):
            yield from step.items()

    def ask(self, question: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        state: State = {}
        for _, update in self.stream(question):
            state.update(update)
        out = state["answer"]
        out["trace"] = state["trace"]
        out["cost"] = _cost(state["trace"], time.perf_counter() - t0)
        return out


# --------------------------------------------------------------------------- helpers


NO_ANSWER = re.compile(
    r"\b(?:(?:do|does|did|is|are|was|were) not (?:explicitly |directly )?(?:state|provide|give|mention|report|contain|include|"
    r"specif|available|discuss|present|list)\w*|not (?:stated|provided|given|mentioned|reported|specified|available)|"
    r"no passage|cannot be (?:determined|answered)|does not appear)\b",
    re.I,
)


def clean(text: str) -> str:
    """Drop passage labels the model copied into its sentence, and turn stray LaTeX into plain text."""
    text = re.sub(r",\s*P\d+(?=\))", "", text)
    text = re.sub(r",?\s*(?:according to|as (?:stated|given) in|in) P\d+\b", "", text)
    text = re.sub(r"\s*[\[(]\s*P\d+(?:\s*(?:,|and|;)\s*P\d+)*\s*[\])]", "", text)
    text = re.sub(r"\$([^$]{1,200})\$", lambda m: to_text(m[1]), text)
    if re.search(r"\\[A-Za-z]+", text):
        text = to_text(text)
    return re.sub(r"\s+([.,;])", r"\1", re.sub(r"\s+", " ", text)).strip()


def _ids(cites: list[str], labels: dict[str, str]) -> list[str]:
    """Turn the labels the model saw into passage ids. An invented label stays as it is and fails gate 2."""
    return list(dict.fromkeys(labels.get(x.strip("[] "), x) for x in cites))


def _said(missing: str) -> str:
    """Small models write "None" where the schema asks for an empty string."""
    m = missing.strip()
    return "" if re.fullmatch(r"(?:none|nothing|no missing|n/?a|null|-)?\.?", m, re.I) else m


def _plain(r: ClaimReport) -> list[str]:
    return [("the passage does not say this" if c.gate == "entailment" else c.detail) for c in r.checks if not c.ok]


def _agreement(reports: list[ClaimReport]) -> list[dict[str, Any]]:
    """If two verified claims give the same kind of quantity with errors, say how far apart they are.

    The arithmetic is done here, on numbers that passed the gates, and never by the language model.
    """
    lex, found = Lexicon(), []
    for i, r in enumerate(reports):
        names = {c for *_, c in lex.mentions(r.text)}
        qs = [q for q in parse(r.text) if q.errors]
        if len(names) == 1 and len(qs) == 1:
            found.append((i, next(iter(names)), qs[0]))
    out = []
    for n, (i, ca, a) in enumerate(found):
        for j, cb, b in found[n + 1 :]:
            if ca != cb or (set(reports[i].cites) == set(reports[j].cites) and a.value == b.value):
                continue
            if a.unit is None and b.unit is None and not Decimal("0.02") < abs(a.value / (b.value or 1)) < 50:
                continue  # one of them was written without its power of ten
            try:
                t = tension(a, b)
            except ValueError:
                continue
            out.append({"claims": [i, j], "quantity": str(ca), "a": a.text, "b": b.text, "sigma": round(float(t.sigma), 2)})
    return out


class _Timer:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def event(self, step: str, usage: Usage | None = None, **data: Any) -> dict[str, Any]:
        e = _event(step, **data)
        e["wall"] = round(time.perf_counter() - self.t0, 3)
        if usage and usage.calls:
            e["llm"] = asdict(usage)
        return e


def _event(step: str, **data: Any) -> dict[str, Any]:
    return {"step": step, **data}


def _cost(trace: list[dict[str, Any]], wall: float) -> dict[str, Any]:
    llm = [e["llm"] for e in trace if "llm" in e]
    return {
        "wall": round(wall, 2),
        "llm_calls": sum(u["calls"] for u in llm),
        "prompt_tokens": sum(u["prompt_tokens"] for u in llm),
        "output_tokens": sum(u["output_tokens"] for u in llm),
        "llm_seconds": round(sum(u["seconds"] for u in llm), 2),
    }
