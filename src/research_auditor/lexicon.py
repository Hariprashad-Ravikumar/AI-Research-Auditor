"""What the field calls its quantities.

"The tensor charge is 0.989(34)" and `g_T = 0.989(34)` name the same thing. Without this list the
number gate would only notice a swapped value when both sides happen to use symbols. It covers the
corpus shipped here. For another field, pass your own list to `Lexicon`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# concept: (pattern for the symbol, pattern for the words)
LATTICE_QCD: dict[str, tuple[str, str]] = {
    "axial charge": (r"g_\{?A(?![a-z])", r"axial(?:[- ]vector)? (?:charges?|couplings?)"),
    "tensor charge": (r"g_\{?T(?![a-z])", r"tensor charges?"),
    "scalar charge": (r"g_\{?S(?![a-z])", r"scalar charges?"),
    "pion-nucleon sigma term": (r"σ_\{?π ?N", r"(?:pion[- ]nucleon|π ?N|light(?:-quark)?) (?:sigma|σ)[- ]?terms?"),
    "strange sigma term": (r"σ_\{?s(?![a-z])", r"strange(?:ness)? (?:sigma|σ)[- ]?terms?"),
    "charm sigma term": (r"σ_\{?c(?![a-z])", r"charm (?:sigma|σ)[- ]?terms?"),
    "electric radius": (r"r_\{?E|r\^2_\{?E", r"electric (?:charge )?radi(?:us|i)|charge radi(?:us|i)"),
    "magnetic radius": (r"r_\{?M|r\^2_\{?M", r"magnetic radi(?:us|i)"),
    "magnetic moment": (r"μ_\{?[pnM]", r"magnetic moments?"),
    "pion mass": (r"[mM]_\{?π", r"pion mass(?:es)?"),
    "kaon mass": (r"[mM]_\{?K", r"kaon mass(?:es)?"),
    "omega mass": (r"[mM]_\{?Ω", r"(?:Ω|omega)(?:[- ]baryon)? mass(?:es)?"),
    "lattice spacing": (r"(?<![A-Za-z_])a(?= *(?:=|≈|≃|~|\[fm\]|\(fm\)))", r"lattice spacings?"),
    "strange quark mass": (r"m_\{?s(?![a-z])", r"strange[- ]quark mass(?:es)?"),
    "light quark mass": (r"m_\{?(?:ud|l|ℓ)(?![a-z])", r"(?:light|average up[-/ ]down)[- ]quark mass(?:es)?"),
    "charm quark mass": (r"m_\{?c(?![a-z])", r"charm[- ]quark mass(?:es)?"),
    "neutron EDM": (r"d_\{?n(?![a-z])", r"(?:neutron )?(?:electric dipole moment|EDM)"),
    "hadronic vacuum polarization": (r"a_\{?μ", r"(?:hadronic vacuum polari[sz]ation|HVP)"),
    "gradient flow scale": (r"w_\{?0|√\(t_\{?0|t_\{?0", r"gradient[- ]flow scales?"),
}
_FLAVOUR = [
    ("u-d", r"\^\{?u ?[-−] ?d|isovector|iso-vector"),
    ("u+d+s", r"\^\{?u ?\+ ?d ?\+ ?s"),
    ("u+d-2s", r"\^\{?u ?\+ ?d ?[-−] ?2 ?s"),
    ("u+d", r"\^\{?u ?\+ ?d(?! ?[-−+])"),
    ("u", r"\^\{?u(?! ?[-−+])|\bup[- ]quark"),
    ("d", r"\^\{?d(?! ?[-−+])|\bdown[- ]quark"),
    ("s", r"\^\{?s(?! ?[-−+])|\bstrange[- ]quark"),
    ("c", r"\^\{?c(?! ?[-−+])|\bcharm[- ]quark"),
]


_TYPED = re.compile(r"(?<![A-Za-z])(alpha|sigma|theta|omega|mu|pi)(?=_|[A-Z]\b|N\b|\b)|(?<=_)(pi|mu|Omega)", re.I)
_LETTER = {"alpha": "α", "sigma": "σ", "theta": "θ", "omega": "Ω", "mu": "μ", "pi": "π"}


def typed(text: str) -> str:
    """People type sigma_piN and M_pi. The papers have σ_{π N} and M_π."""
    return _TYPED.sub(lambda m: _LETTER[m[0].lower()], text)


@dataclass(frozen=True)
class Concept:
    name: str
    flavour: str = ""

    def clashes(self, other: Concept) -> bool:
        if self.name != other.name:
            return True
        return bool(self.flavour and other.flavour and self.flavour != other.flavour)

    def __str__(self) -> str:
        return f"{self.name} ({self.flavour})" if self.flavour else self.name


class Lexicon:
    def __init__(self, table: dict[str, tuple[str, str]] | None = None) -> None:
        self.table = LATTICE_QCD if table is None else table
        self._re = {name: re.compile(f"(?:{sym})|(?:\\b{words}\\b)") for name, (sym, words) in self.table.items()}
        self._words = {name: re.compile(rf"\b{words}\b", re.I) for name, (_, words) in self.table.items()}

    def mentions(self, text: str) -> list[tuple[int, int, Concept]]:
        """Every place the text names a known quantity, in order."""
        found: dict[tuple[int, int], Concept] = {}
        for name in self.table:
            for rx in (self._re[name], self._words[name]):
                for m in rx.finditer(text):
                    near = text[max(0, m.start() - 28) : m.end() + 14]
                    symbol_tail = text[m.start() : m.end() + 14].split(" = ")[0].split(": ")[0]
                    flavour = next((f for f, p in _FLAVOUR if re.search(p, symbol_tail)), "")
                    if not flavour and self._words[name].fullmatch(m[0]):
                        flavour = next((f for f, p in _FLAVOUR if re.search(p, near)), "")
                    found.setdefault((m.start(), m.end()), Concept(name, flavour))
        items = sorted(((a, b, c) for (a, b), c in found.items()), key=lambda t: (t[0], -t[1]))
        out: list[tuple[int, int, Concept]] = []
        for a, b, c in items:
            if out and a < out[-1][1]:
                continue
            out.append((a, b, c))
        return out

    def asked(self, question: str) -> set[Concept]:
        """The quantities whose value a question wants. Naming one is enough, unless the question asks why."""
        return set() if re.search(r"\bwhy\b", question, re.I) else {c for *_, c in self.mentions(typed(question))}

    def expand(self, query: str) -> list[str]:
        """Extra search terms: the symbol when the query uses the words, and the other way round."""
        extra = []
        query = typed(query)
        for name, symbol in _SEARCH_SYMBOLS.items():
            if name in self.table and (self._re[name].search(query) or self._words[name].search(query)):
                extra += [symbol, name]
        return extra


_SEARCH_SYMBOLS = {
    "axial charge": "g_A",
    "tensor charge": "g_T",
    "scalar charge": "g_S",
    "pion-nucleon sigma term": "σ_{πN}",
    "strange sigma term": "σ_s",
    "neutron EDM": "d_n",
    "hadronic vacuum polarization": "a_μ",
    "pion mass": "M_π",
    "lattice spacing": "a [fm]",
    "strange quark mass": "m_s",
    "charm quark mass": "m_c",
}
