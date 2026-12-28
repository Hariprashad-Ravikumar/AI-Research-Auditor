"""Read physical quantities out of text and decide whether a claimed number is the reported one.

This is the part a language model is bad at. `1.246(28)` and `1.246(11)` look alike to an
entailment model, and so do 0.84 fm and 0.84 fm². The rules here are arithmetic:

* a claim may round the source, but only to the digits it writes down
* a claim may change units (fm and GeV⁻¹ are related through ħc)
* a claim may merge separate errors in quadrature
* a claim may not pick a different value because it falls inside the error bar

Nothing in this module calls a model.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from enum import StrEnum

HBARC_MEV_FM = Decimal("197.3269804")  # CODATA 2018


# --------------------------------------------------------------------------- units


@dataclass(frozen=True)
class Unit:
    """A unit as a scale times a power of MeV. `charge` marks e·cm and friends."""

    name: str
    scale: Decimal
    mass_dim: int
    charge: bool = False
    percent: bool = False

    def compatible(self, other: Unit) -> bool:
        return self.mass_dim == other.mass_dim and self.charge == other.charge


_ENERGY = {
    "eV": Decimal("1e-6"),
    "keV": Decimal("1e-3"),
    "MeV": Decimal(1),
    "GeV": Decimal(1000),
    "TeV": Decimal(1000000),
}
_LENGTH = {"fm": Decimal(1), "cm": Decimal("1e13"), "nm": Decimal("1e6")}
_UNIT = re.compile(
    r"[ \u00a0]*(?P<e>\|?e\|?[ ·*]*)?(?P<u>keV|MeV|GeV|TeV|eV|fm|cm|nm)(?![A-Za-z])"
    r"(?:/c(?:\^?2|²)?)?(?:\^?\{?(?P<p>[-−]?\d)\}?|(?P<sup>⁻?[¹²³⁴]))?"
)
_PERCENT = re.compile(r"[ \u00a0]*(?:\\?%|percent\b|per cent\b)")
_SUPERSCRIPT = str.maketrans("⁻¹²³⁴⁵⁶⁷⁸⁹⁰", "-1234567890")


def _read_unit(text: str, pos: int) -> tuple[Unit | None, int]:
    if m := _PERCENT.match(text, pos):
        return Unit("%", Decimal("0.01"), 0, percent=True), m.end()
    m = _UNIT.match(text, pos)
    if not m:
        return None, pos
    base, power = m["u"], 1
    if m["p"]:
        power = int(m["p"].replace("−", "-"))
    elif m["sup"]:
        power = int(m["sup"].translate(_SUPERSCRIPT))
    charge = bool(m["e"])
    if base in _ENERGY:
        scale, dim = _ENERGY[base] ** power, power
    else:
        scale, dim = (_LENGTH[base] / HBARC_MEV_FM) ** power, -power
    name = ("e " if charge else "") + base + (f"^{power}" if power != 1 else "")
    return Unit(name, scale, dim, charge=charge), m.end()


# --------------------------------------------------------------------------- quantities


@dataclass(frozen=True)
class Err:
    plus: Decimal
    minus: Decimal
    label: str = ""

    @property
    def size(self) -> Decimal:
        return max(self.plus, self.minus)


@dataclass(frozen=True)
class Quantity:
    """One number as written, with its errors, unit and the symbol it was assigned to."""

    value: Decimal
    quantum: Decimal  # size of one unit in the last written digit
    errors: tuple[Err, ...] = ()
    total: Decimal | None = None  # quoted total error, if the paper gives one
    unit: Unit | None = None
    symbol: str = ""
    text: str = ""
    start: int = 0
    end: int = 0
    bound: str = ""  # "<" or ">" for limits
    approx: bool = False

    @property
    def total_error(self) -> Decimal | None:
        if not self.errors:
            return None
        if self.total is not None:
            return self.total
        return sum((e.size**2 for e in self.errors), Decimal(0)).sqrt()

    @property
    def is_count(self) -> bool:
        return not self.errors and self.unit is None and self.quantum >= 1 and abs(self.value) < 100

    def base_value(self) -> Decimal:
        return self.value * (self.unit.scale if self.unit else 1)


_NUM = r"\d+(?:[,\u2009 ](?=\d{3}(?!\d)))?\d*(?:\.\d+)?|\.\d+"
_SIGN = r"(?:(?<![\w)\]}.])[-−–+]\s?)?"
_LABEL = (
    r"(?:\s*[_^](?:\{{\(?(?P<l{n}>[A-Za-zχ][A-Za-z ,.+/ε-]*)\)?\}}|(?P<k{n}>[A-Za-zχ]{{1,12}}))"
    r"|\s*\[(?P<m{n}>[A-Za-z]{{3,5}})\]|\s*\((?P<n{n}>stat|sys|syst|total|tot)\.?\))?"
)
_PAREN = "".join(rf"(?:\s?\((?P<e{n}>\d+(?:\.\d+)?)\)" + _LABEL.format(n=n) for n in range(1, 8)) + ")?" * 7
_POW = r"(?:\s*(?:[×x*]|·)\s*10\^?\{?(?P<x>[-−+]?\s?\d+|[⁻]?[¹²³⁴⁵⁶⁷⁸⁹⁰]+)\}?)"

# Some papers append the total in square brackets, as in 1.4555(47)(32)[57].
_TOTAL = r"(?:(?<=[)a-z}])\s?\[(?P<total>\d+(?:\.\d+)?)\](?!\s*[,;.]?\s*\[))?"
_TOTAL_FIRST = r"(?:\s?\[(?P<total0>\d+(?:\.\d+)?)\]\s?_\{?tot\}?(?=\s?\())?"
_PLAIN = re.compile(rf"(?P<v>{_SIGN}(?:{_NUM})){_TOTAL_FIRST}{_PAREN}{_TOTAL}{_POW}?")
_PMS = "".join(rf"(?:\s*(?:±|\+/-|\+-)\s*(?P<e{n}>{_NUM})" + _LABEL.format(n=n) for n in range(1, 4)) + ")?" * 2 + ")"
_PM = re.compile(rf"(?P<open>[(\[]\s*)?(?P<v>{_SIGN}(?:{_NUM})){_PMS}(?(open)\s*[)\]])(?:{_POW})?")
_ASYM = re.compile(
    rf"(?P<v>{_SIGN}(?:{_NUM}))\s*(?:\^\{{?\+\s*(?P<up>{_NUM})\}}?\s*_\{{?[-−]\s*(?P<dn>{_NUM})\}}?"
    rf"|_\{{?[-−]\s*(?P<dn2>{_NUM})\}}?\s*\^\{{?\+\s*(?P<up2>{_NUM})\}}?)(?:{_POW})?"
)
_BARE_POW = re.compile(r"(?<![\w.])(?P<s>[-−]?)10\^?\{?(?P<x>[-−]\s?\d+|⁻[¹²³⁴⁵⁶⁷⁸⁹⁰]+)\}?")

# Numbers that name something rather than measure it.
_NOT_A_QUANTITY = re.compile(
    r"(?:\b(?:Tables?|Figs?\.?|Figures?|Secs?\.?|Sections?|Eqs?\.?|Equations?|Refs?\.?|Appendix|Chapter|"
    r"arXiv:?|Phase|Run|Step|version|No\.|SU|SO|SL|U|O|Ref|p\.|pp\.|Vol\.)\s*\(?~?\s*(?:\d+(?:\.\d+)*[a-z]?\)?(?:\s*(?:,|and|–|-)\s*)?)+)"
    r"|\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]"
    r"|N_\{?[fF]\}?\s*=\s*\d(?:\s*\+\s*\d)*|\b\d\s?\+\s?1(?:\s?\+\s?1)?(?![\d.])"
    r"|\b\d+\^\{?[34]\}?(?:\s*×\s*\d+)?|\b\d+\s*×\s*\d+(?!\^|\d|\.)"
    r"|\b\d{4}\.\d{4,5}(?:v\d+)?\b|\b(?:19[89]\d|20[0-3]\d)\b(?!\s*(?:MeV|GeV|fm|\())"
    r"|(?<=[A-Za-z])\d+|[_^]\{?[-−+]?\d+\}?"
    r"|\bg\s?[-−–]\s?2\b"  # the muon's g-2 is a name
    r"|(?:(?<=[a-z] )|^)\(\d{1,3}\)(?=[\s.,;:]|$)"  # "our result (61)" points at an equation
)
_SYMBOL_BEFORE = re.compile(
    r"(?P<s>[A-Za-zα-ωΑ-Ωℓ⟨|][^\s=≈≃~<>≤≥±;:,]{0,40}(?:\s?[/_^][^\s=]{1,20})?)\s*(?:=|≈|≃|~|≡|<|>|≤|≥|≲|≳)\s*$"
)
_BOUND_BEFORE = re.compile(r"(<|≤|≲|>|≥|≳|\bless than|\bbelow|\bat most|\bup to|\bmore than|\babove|\bat least)\s*$")
_APPROX_BEFORE = re.compile(r"(~|≈|≃|\babout|\baround|\broughly|\bapproximately|\bnearly|\bapprox\.?)\s*$")
_LIST_GAP = re.compile(r"\s*(,|–|-|to|and|, and|or|,? respectively)?\s*")
_WORDS = {
    w: i
    for i, w in enumerate(
        ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
    )
}
_WORD = re.compile(r"\b(" + "|".join(list(_WORDS)[2:]) + r")\b", re.I)


def _dec(s: str) -> Decimal:
    s = re.sub(r"[,\u2009 ]", "", s.replace("−", "-").replace("–", "-"))
    return Decimal(s)


def _power(s: str | None) -> int:
    return int(s.translate(_SUPERSCRIPT).replace("−", "-").replace(" ", "")) if s else 0


def _quantum(s: str) -> Decimal:
    return Decimal(1).scaleb(-len(s.split(".")[1])) if "." in s else Decimal(1)


def _norm_label(s: str | None) -> str:
    s = (s or "").strip().lower()
    for key in ("stat", "sys", "tot"):
        if s.startswith(key):
            return key
    return s


def _labels(m: re.Match[str], n: int) -> str:
    g = m.groupdict()
    return _norm_label(g.get(f"l{n}") or g.get(f"k{n}") or g.get(f"m{n}") or g.get(f"n{n}"))


def parse(text: str) -> list[Quantity]:
    """All quantities in `text`, left to right. Section numbers, citations and the like are skipped."""
    blocked = [m.span() for m in _NOT_A_QUANTITY.finditer(text)]
    found: list[Quantity] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int, *, check_blocked: bool = True) -> bool:
        if any(a < y and x < b for x, y in taken):
            return False
        return not check_blocked or not any(x <= a < y for x, y in blocked)

    def add(m: re.Match[str], errors: tuple[Err, ...], raw: str, total: Decimal | None = None) -> None:
        start = m.start("v")
        exp = _power(m.groupdict().get("x"))
        unit, end = _read_unit(text, m.end())
        if unit is None and "open" in m.groupdict() and m["open"]:
            unit, end = _read_unit(text, m.end())
        try:
            value = _dec(raw).scaleb(exp)
        except InvalidOperation:  # pragma: no cover
            return
        before = text[max(0, m.start() - 70) : m.start()].rstrip("([ ")
        sym = _SYMBOL_BEFORE.search(before)
        bnd = _BOUND_BEFORE.search(before)
        q = Quantity(
            value=value,
            quantum=_quantum(raw).scaleb(exp),
            errors=tuple(Err(e.plus.scaleb(exp), e.minus.scaleb(exp), e.label) for e in errors),
            total=total.scaleb(exp) if total is not None else None,
            unit=unit,
            symbol=sym["s"].strip("⟨|([{") if sym else "",
            text=text[m.start() : end].strip(),
            start=m.start(),
            end=end,
            bound="" if not bnd else (">" if bnd[1] in (">", "≥", "≳", "more than", "above", "at least") else "<"),
            approx=bool(_APPROX_BEFORE.search(before)),
        )
        found.append(q)
        taken.append((start, end))

    for m in _ASYM.finditer(text):
        if free(m.start("v"), m.end()):
            up, dn = _dec(m["up"] or m["up2"]), _dec(m["dn"] or m["dn2"])
            add(m, (Err(up, dn),), m["v"])
    for m in _PM.finditer(text):
        if free(m.start("v"), m.end()):
            errs = tuple(Err(_dec(m[f"e{n}"]), _dec(m[f"e{n}"]), _labels(m, n)) for n in (1, 2, 3) if m[f"e{n}"])
            add(m, errs, m["v"])
    for m in _PLAIN.finditer(text):
        has_err = bool(m["e1"])
        if not free(m.start("v"), m.end(), check_blocked=not has_err):
            continue
        prev = text[m.start("v") - 1] if m.start("v") else " "
        if prev.isalpha() or prev in "_^" or (prev == "." and m.start("v") > 1 and text[m.start("v") - 2].isdigit()):
            continue
        errs_ = []
        for n in range(1, 8):
            if (e := m[f"e{n}"]) is None:
                break
            size = _dec(e) if "." in e else _dec(e) * _quantum(m["v"])
            errs_.append(Err(size, size, _labels(m, n)))
        total = (m["total0"] or m["total"]) if has_err else None
        add(
            m,
            tuple(errs_),
            m["v"],
            (_dec(total) if "." in total else _dec(total) * _quantum(m["v"])) if total else None,
        )
    for m in _BARE_POW.finditer(text):
        if free(m.start(), m.end(), check_blocked=False):
            v = Decimal(1).scaleb(_power(m["x"])) * (-1 if m["s"] else 1)
            unit, end = _read_unit(text, m.end())
            found.append(Quantity(v, v.copy_abs(), unit=unit, text=text[m.start() : end], start=m.start(), end=end))
            taken.append((m.start(), end))
    for m in _WORD.finditer(text):
        if free(m.start(), m.end()):
            v = Decimal(_WORDS[m[1].lower()])
            found.append(Quantity(v, Decimal(1), text=m[0], start=m.start(), end=m.end()))

    found.sort(key=lambda q: q.start)
    return _share_units(text, found)


def _share_units(text: str, qs: list[Quantity]) -> list[Quantity]:
    """In `0.04, 0.06 and 0.09 fm` or `0.04–0.12 fm` the unit belongs to every number."""
    for i in range(len(qs) - 2, -1, -1):
        gap = text[qs[i].end : qs[i + 1].start]
        if qs[i].unit is None and qs[i + 1].unit and _LIST_GAP.fullmatch(gap):
            qs[i] = replace(qs[i], unit=qs[i + 1].unit)
    return qs


# --------------------------------------------------------------------------- comparison


class Verdict(StrEnum):
    EXACT = "exact"
    ROUNDED = "rounded"
    CONVERTED = "converted"
    COMBINED = "combined errors"
    PARTIAL_ERROR = "part of the error left out"
    WRONG_ERROR = "different uncertainty"
    WRONG_UNIT = "different unit"
    WRONG_SIGN = "opposite sign"
    WRONG_POWER = "different power of ten"
    WRONG_SYMBOL = "belongs to another quantity"
    WRONG_BOUND = "limit quoted as a value"
    WITHIN_ERROR = "inside the error bar, but not the reported value"
    ABSENT = "not in the source"

    @property
    def ok(self) -> bool:
        return self in (Verdict.EXACT, Verdict.ROUNDED, Verdict.CONVERTED, Verdict.COMBINED)

    @property
    def rank(self) -> int:
        return list(Verdict).index(self)


@dataclass(frozen=True)
class Match:
    claim: Quantity
    source: Quantity | None
    verdict: Verdict

    @property
    def ok(self) -> bool:
        return self.verdict.ok

    def explain(self) -> str:
        if self.source is None:
            return f"{self.claim.text} is {self.verdict}"
        if self.verdict is Verdict.WRONG_SYMBOL and self.source.symbol == self.claim.symbol:
            return f"the source gives {self.claim.symbol} = {self.source.text}, not {self.claim.text}"
        if self.ok:
            return f"{self.claim.text} matches {self.source.text} ({self.verdict})"
        return f"{self.claim.text} against {self.source.text}: {self.verdict}"


def _rounds_to(src: Decimal, claim: Decimal, quantum: Decimal) -> bool:
    """True if writing `src` to the claim's last digit gives `claim`. Ties may go either way."""
    return abs(src - claim) <= quantum / 2


def _sig(d: Decimal) -> str:
    return "".join(map(str, d.normalize().as_tuple().digits)).rstrip("0") or "0"


def _errors_agree(c: Quantity, s: Quantity, factor: Decimal) -> Verdict | None:
    """Compare uncertainties after moving the source into the claim's units. None means they agree."""
    if c.total is not None and s.total is not None and abs(c.total - s.total * factor) > c.quantum / 2:
        return Verdict.WRONG_ERROR
    if not c.errors or not s.errors:
        return None if not c.errors else Verdict.WRONG_ERROR
    ce = [e for e in c.errors]
    se = [Err(e.plus * factor, e.minus * factor, e.label) for e in s.errors]

    def close(a: Decimal, b: Decimal) -> bool:
        # An error is written to the same decimal place as its value, or finer.
        q = min(c.quantum, Decimal(1).scaleb(int(a.normalize().as_tuple().exponent))) if a else c.quantum
        return _rounds_to(b, a, q) or abs(a - b) <= c.quantum / 2

    if len(se) == 1 and c.total is not None and close(c.total, se[0].size):
        return Verdict.COMBINED
    if len(ce) == len(se):
        if all(close(a.plus, b.plus) and close(a.minus, b.minus) for a, b in zip(ce, se, strict=True)):
            swapped = any(a.label and b.label and a.label != b.label for a, b in zip(ce, se, strict=True))
            return Verdict.WRONG_ERROR if swapped else None
        return Verdict.WRONG_ERROR
    if len(ce) == 1:
        total = sum((e.size**2 for e in se), Decimal(0)).sqrt()
        if close(ce[0].size, total) or (s.total is not None and close(ce[0].size, s.total * factor)):
            return Verdict.COMBINED
        if any(close(ce[0].size, e.size) for e in se):
            named = next((e for e in se if ce[0].label and e.label == ce[0].label and close(ce[0].size, e.size)), None)
            return None if named else Verdict.PARTIAL_ERROR
    if 1 < len(ce) < len(se) and all(any(close(a.size, b.size) for b in se) for a in ce):
        return Verdict.PARTIAL_ERROR
    return Verdict.WRONG_ERROR


def _symbols_clash(a: str, b: str) -> bool:
    """True when both sides name a symbol and the names cannot be the same thing."""
    if not a or not b:
        return False

    def key(s: str) -> str:
        s = re.sub(r"[{}\s,()\[\]|⟨⟩]", "", s)
        return s.replace("m_", "M_").lower() if s[:2] in ("m_", "M_") else s

    ka, kb = key(a), key(b)
    if ka == kb or ka.startswith(kb) or kb.startswith(ka):
        return False
    head_a, _, sub_a = ka.partition("_")
    head_b, _, sub_b = kb.partition("_")
    if head_a.lower() != head_b.lower():
        return True
    return bool(sub_a and sub_b and not (set(re.split(r"[^\w]+", sub_a)) & set(re.split(r"[^\w]+", sub_b))))


def compare(c: Quantity, s: Quantity) -> Verdict:
    """How the claimed quantity relates to one source quantity."""
    factor, converted, unit_ok = Decimal(1), False, True
    if c.unit and s.unit:
        if c.unit.compatible(s.unit):
            factor = s.unit.scale / c.unit.scale
            converted = c.unit.name != s.unit.name
        else:
            unit_ok = False
    elif c.unit and c.unit.percent and s.unit is None and not s.is_count:
        factor, converted = Decimal(100), True
    sv, places = s.value * factor, c.quantum
    same = _rounds_to(sv, c.value, places)

    if same and not (sv and not c.value):
        if not unit_ok:
            return Verdict.WRONG_UNIT
        if _symbols_clash(c.symbol, s.symbol):
            return Verdict.WRONG_SYMBOL
        if s.bound and not c.bound and c.symbol and not c.approx:
            return Verdict.WRONG_BOUND
        err = _errors_agree(c, s, factor)
        if err is Verdict.COMBINED:
            return Verdict.COMBINED
        if err is not None:
            return err
        if converted:
            return Verdict.CONVERTED
        return Verdict.EXACT if c.value == sv and c.quantum <= s.quantum else Verdict.ROUNDED
    if unit_ok and sv and _rounds_to(-sv, c.value, places) and c.value:
        return Verdict.WRONG_SIGN
    if unit_ok and sv and c.value and len(_sig(c.value)) > 1 and _sig(c.value) == _sig(s.value):
        return Verdict.WRONG_POWER
    if unit_ok and s.total_error and abs(sv - c.value) <= s.total_error * factor:
        return Verdict.WITHIN_ERROR
    return Verdict.ABSENT


def _unit_ranked(c: Quantity, s: Quantity, v: Verdict) -> tuple[int, int, int]:
    # Prefer the best verdict, then the source with the same symbol, then the one with errors.
    return (v.rank, 0 if c.symbol and c.symbol == s.symbol else 1, 0 if s.errors else 1)


def check(claim: str | Iterable[Quantity], source: str | Iterable[Quantity]) -> list[Match]:
    """Check every quantity in `claim` against the quantities in `source`."""
    cq = parse(claim) if isinstance(claim, str) else list(claim)
    sq = parse(source) if isinstance(source, str) else list(source)
    out: list[Match] = []
    assigned = [s for s in sq if s.symbol and s.errors]
    for c in cq:
        best: tuple[tuple[int, int, int], Quantity | None, Verdict] = ((99, 9, 9), None, Verdict.ABSENT)
        for s in sq:
            v = compare(c, s)
            if v is Verdict.ABSENT:
                continue
            rank = _unit_ranked(c, s, v)
            if rank < best[0]:
                best = (rank, s, v)
        if best[1] is not None and best[2].ok and c.symbol and c.errors and not best[1].symbol:
            own = [s for s in assigned if s.symbol == c.symbol]
            if own and not any(compare(c, s).ok for s in own):
                best = (best[0], own[0], Verdict.WRONG_SYMBOL)
        out.append(Match(c, best[1], best[2]))
    return out


# --------------------------------------------------------------------------- agreement


@dataclass(frozen=True)
class Tension:
    a: Quantity
    b: Quantity
    difference: Decimal
    sigma: Decimal
    unit: str = ""
    notes: tuple[str, ...] = field(default=())

    @property
    def agree(self) -> bool:
        return self.sigma <= 1

    def __str__(self) -> str:
        return f"{self.a.text} and {self.b.text} differ by {self.sigma:.1f}σ"


def tension(a: Quantity, b: Quantity) -> Tension:
    """Difference in units of the combined error, treating the two results as independent."""
    if a.total_error is None or b.total_error is None:
        raise ValueError("both quantities need an uncertainty")
    factor = Decimal(1)
    if (a.unit is None) != (b.unit is None):
        raise ValueError("one quantity has a unit and the other does not")
    if a.unit and b.unit:
        if not a.unit.compatible(b.unit):
            raise ValueError(f"cannot compare {a.unit.name} with {b.unit.name}")
        factor = b.unit.scale / a.unit.scale
    diff = a.value - b.value * factor
    # Asymmetric errors: use the side that faces the other value.
    ea = sum(((e.minus if diff > 0 else e.plus) ** 2 for e in a.errors), Decimal(0))
    eb = sum((((e.plus if diff > 0 else e.minus) * factor) ** 2 for e in b.errors), Decimal(0))
    total = (ea + eb).sqrt()
    if not total:
        raise ValueError("both uncertainties are zero")
    return Tension(a, b, diff, abs(diff) / total, a.unit.name if a.unit else "")
