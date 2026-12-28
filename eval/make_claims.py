"""Build the synthetic claim benchmark: true sentences from the papers, and the same sentences broken in one way.

Every item is (claim, passage, label). True items are a sentence as written, or the same sentence
with a number legitimately rounded, converted to another unit or rewritten from 1.23(5) to
1.23 ± 0.05. False items change exactly one thing. The generator is seeded and uses no model.

The numeric edits are the errors the number gate was designed for, so its score on them says that
the code works, not that it generalises. The wording edits and the hand-labelled set are the
fairer test, and they are reported separately.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from decimal import Decimal
from itertools import pairwise
from pathlib import Path

from research_auditor.ingest.arxiv import load
from research_auditor.lexicon import Lexicon
from research_auditor.passages import Passage, sentence_spans
from research_auditor.quantities import Quantity, parse

ROOT = Path(__file__).resolve().parent.parent
LEX = Lexicon()
Edit = Callable[[str, Quantity, Passage, random.Random], str | None]


def _swap(s: str, q: Quantity, new: str) -> str:
    return s[: q.start] + new + s[q.end :]


def _digits(q: Quantity) -> int:
    return max(0, -int(q.quantum.as_tuple().exponent))


def _paren(q: Quantity) -> re.Match[str] | None:
    return re.fullmatch(r"([-−]?\d*\.\d+)\((\d+)\)(.*)", q.text, re.S)


# ---- edits that keep the claim true


def rounded(s: str, q: Quantity, p: Passage, r: random.Random) -> str | None:
    m = _paren(q)
    if not m or "(" in m[3] or "[" in m[3] or _digits(q) < 2 or len(re.sub(r"\D", "", m[1]).lstrip("0")) < 3:
        return None
    v = q.value.quantize(q.quantum * 10) if "×" not in q.text else None
    return None if v is None or not v else _swap(s, q, f"{v}{m[3]}")


def plus_minus(s: str, q: Quantity, p: Passage, r: random.Random) -> str | None:
    m = _paren(q)
    if not m or "×" in q.text or "(" in m[3] or "[" in m[3]:
        return None
    return _swap(s, q, f"{m[1]} ± {Decimal(m[2]) * q.quantum}{m[3]}")


def converted(s: str, q: Quantity, p: Passage, r: random.Random) -> str | None:
    m = re.fullmatch(r"(\d+(?:\.\d+)?) (MeV|GeV|fm)", q.text)
    if not m or q.errors:
        return None
    if m[2] == "MeV":
        return _swap(s, q, f"{(q.value / 1000).normalize():f} GeV")
    if m[2] == "GeV":
        return _swap(s, q, f"{q.value * 1000:f} MeV".replace(".0 ", " "))
    return None


# ---- edits that make it false


def digit(s: str, q: Quantity, p: Passage, r: random.Random) -> str | None:
    """Swap two neighbouring digits, or bump one."""
    m = re.match(r"[-−]?[\d.]+", q.text)
    if not m or q.is_count:
        return None
    num = m[0]
    pos = [i for i, ch in enumerate(num) if ch.isdigit()]
    if len(pos) < 2:
        return None
    pairs = [(i, j) for i, j in pairwise(pos) if num[i] != num[j] and not (i == 0 and num[j] == "0")]
    if not pairs:
        return None
    i, j = r.choice(pairs)
    ch = list(num)
    ch[i], ch[j] = ch[j], ch[i]
    return _swap(s, q, "".join(ch) + q.text[len(num) :])


def in_error_bar(s: str, q: Quantity, p: Passage, r: random.Random) -> str | None:
    """A different central value that still lies inside the quoted error."""
    m = _paren(q)
    if not m or int(m[2]) < 4 or "×" in q.text:
        return None
    shift = Decimal(max(2, int(int(m[2]) * r.uniform(0.4, 0.9)))) * q.quantum * r.choice((1, -1))
    return _swap(s, q, f"{Decimal(m[1].replace('−', '-')) + shift}({m[2]}){m[3]}")


def error_size(s: str, q: Quantity, p: Passage, r: random.Random) -> str | None:
    m = _paren(q)
    if not m:
        return None
    n = int(m[2])
    new = r.choice([max(1, n // 2), n * 2 + 1, n + max(2, n // 3)])
    return None if new == n else _swap(s, q, f"{m[1]}({new}){m[3]}")


def sign(s: str, q: Quantity, p: Passage, r: random.Random) -> str | None:
    if q.is_count or not re.match(r"[-−]?\d", q.text) or q.approx or q.bound or q.quantum >= 1:
        return None
    return _swap(s, q, q.text.lstrip("-−") if q.value < 0 else "-" + q.text)


def unit(s: str, q: Quantity, p: Passage, r: random.Random) -> str | None:
    if not q.unit or q.unit.percent:
        return None
    for a, b in ((" MeV", " GeV"), (" GeV", " MeV"), (" fm^2", " fm"), (" fm", " fm^2")):
        if q.text.endswith(a):
            return _swap(s, q, q.text[: -len(a)] + b)
    return None


def other_value(s: str, q: Quantity, p: Passage, r: random.Random) -> str | None:
    """Put in the value of a different quantity from the same passage."""
    if not q.errors:
        return None
    pool = [
        o
        for o in parse(p.text)
        if o.errors
        and o.text != q.text
        and (o.unit is None) == (q.unit is None)
        and o.value != q.value
        and o.text not in s
    ]
    return _swap(s, q, r.choice(pool).text) if pool else None


NAMES = [("proton", "neutron"), ("electric", "magnetic"), ("magnetic", "electric"), ("u quark", "d quark")]
CHARGES = {"axial": "g_A", "tensor": "g_T", "scalar": "g_S"}


def other_quantity(s: str, q: Quantity, p: Passage, r: random.Random) -> str | None:
    """Keep the number and rename what was measured."""
    if not q.errors:
        return None
    for word, sym in CHARGES.items():
        others = [w for w in CHARGES if w != word and w not in s and CHARGES[w] not in s]
        if (sym in s or f"{word} charge" in s) and len(others) == 2:
            new = r.choice(others)
            return s.replace(sym, CHARGES[new]).replace(word, new)
    opts = [(a, b) for a, b in NAMES if s.count(a) == 1 and b not in s]
    if not opts:
        return None
    a, b = r.choice(opts)
    return s.replace(a, b)


WORDS = [
    ("increases", "decreases"),
    ("decreases", "increases"),
    ("larger", "smaller"),
    ("smaller", "larger"),
    ("higher", "lower"),
    ("lower", "higher"),
    ("positive", "negative"),
    ("negative", "positive"),
    ("connected", "disconnected"),
    ("consistent with", "inconsistent with"),
    ("agree with", "disagree with"),
    ("statistical", "systematic"),
    ("systematic", "statistical"),
    ("above", "below"),
    ("below", "above"),
    ("is negligible", "is dominant"),
    ("strange", "charm"),
    ("heavier", "lighter"),
    ("continuum", "infinite-volume"),
    ("before", "after"),
    ("with", "without"),
    ("quenched", "dynamical"),
    ("isovector", "isoscalar"),
]


def wording(s: str, q: Quantity | None, p: Passage, r: random.Random) -> str | None:
    """Flip one word and leave the numbers alone. Only an entailment model can catch this."""
    opts = [(a, b) for a, b in WORDS if len(re.findall(rf"\b{a}\b", s)) == 1]
    if not opts:
        return None
    a, b = r.choice(opts)
    return re.sub(rf"\b{a}\b", b, s)


TRUE: dict[str, Edit] = {"rounded": rounded, "plus-minus": plus_minus, "converted": converted}
FALSE: dict[str, Edit] = {
    "digit": digit,
    "in-error-bar": in_error_bar,
    "error-size": error_size,
    "sign": sign,
    "unit": unit,
    "other-value": other_value,
    "other-quantity": other_quantity,
}


def usable(s: str) -> bool:
    words = s.split()
    return (
        8 <= len(words) <= 60
        and s[-1] == "."
        and s[0].isupper()
        and not re.search(
            r"\b(Fig|Table|Eq|shown|see|panel|column|Ref|Refs|Sec|Appendix)\b|\?|^(This|These|It|They|Here|Hence|Thus)\b",
            s,
        )
    )


def build(per_kind: int = 45, seed: int = 7) -> list[dict[str, str]]:
    r = random.Random(seed)
    files = sorted((ROOT / "data/corpus").glob("*.json"))
    split = {f.stem: "dev" if i % 2 else "test" for i, f in enumerate(files)}  # whole papers on one side
    items: list[dict[str, str]] = []
    buckets: dict[tuple[str, str], list[dict[str, str]]] = {}
    for f in files:
        _, ps = load(f)
        for p in ps:
            if p.kind == "table":
                continue
            for a, b in sentence_spans(p.text):
                s = p.text[a:b]
                if not usable(s):
                    continue
                item = {"passage": p.id, "split": split[f.stem], "original": s}

                def put(kind: str, label: str, claim: str, item: dict[str, str] = item) -> None:
                    buckets.setdefault((item["split"], kind), []).append(
                        {**item, "kind": kind, "label": label, "claim": claim}
                    )

                qs = [q for q in parse(s) if q.errors or q.unit or q.quantum < 1]
                if w := wording(s, None, p, r):
                    put("wording", "false", w)
                    put("verbatim-words", "true", s)
                if not qs:
                    continue
                put("verbatim", "true", s)
                q = r.choice(qs)
                for table, label in ((TRUE, "true"), (FALSE, "false")):
                    for kind, fn in table.items():
                        if (c := fn(s, q, p, r)) and c != s:
                            put(kind, label, c)
    for (sp, kind), pool in sorted(buckets.items()):
        r.shuffle(pool)
        for n, it in enumerate(pool[:per_kind]):
            items.append({"id": f"{sp}-{kind}-{n:02d}", **it})
    return items


if __name__ == "__main__":
    rows = build()
    out = ROOT / "eval/data/claims_synthetic.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    print(len(rows), "claims")
