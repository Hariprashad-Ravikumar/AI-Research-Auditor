"""Turn LaTeX math into readable one-line text.

The checker compares numbers as text, so `g_{A}=1.246(28)\\,\\mathrm{fm}` has to become
`g_A = 1.246(28) fm` the same way every time. This is a small recursive reader for the
subset of LaTeX that shows up in paper bodies. Unknown commands keep their name.
"""

from __future__ import annotations

import re

_SYMBOLS = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "θ",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    "ell": "ℓ",
    "hbar": "ħ",
    "partial": "∂",
    "pm": " ± ",
    "mp": " ∓ ",
    "times": " × ",
    "cdot": "·",
    "ast": "*",
    "star": "*",
    "sim": " ~ ",
    "simeq": " ≃ ",
    "approx": " ≈ ",
    "equiv": " ≡ ",
    "neq": " ≠ ",
    "ne": " ≠ ",
    "leq": " ≤ ",
    "le": " ≤ ",
    "geq": " ≥ ",
    "ge": " ≥ ",
    "lesssim": " ≲ ",
    "gtrsim": " ≳ ",
    "ll": " ≪ ",
    "gg": " ≫ ",
    "to": " → ",
    "rightarrow": " → ",
    "infty": "∞",
    "dagger": "†",
    "langle": "⟨",
    "rangle": "⟩",
    "in": " ∈ ",
    "sum": "Σ",
    "int": "∫",
    "prod": "∏",
    "ldots": "...",
    "dots": "...",
    "cdots": "...",
    "prime": "'",
    "circ": "°",
    "%": "%",
    "propto": " ∝ ",
    "otimes": "⊗",
    "oplus": "⊕",
    "nabla": "∇",
    "chi^2": "χ²",
    "percent": "%",
}
_SPACES = {
    ",",
    ";",
    ":",
    "!",
    " ",
    "quad",
    "qquad",
    "enspace",
    "thinspace",
}
_WRAPPERS = {
    "mathrm",
    "cal",
    "mathbbm",
    "text",
    "textrm",
    "mathbf",
    "mathit",
    "mathsf",
    "mathcal",
    "mathbb",
    "mathfrak",
    "operatorname",
    "bm",
    "boldsymbol",
    "textbf",
    "textit",
    "rm",
    "bf",
    "it",
    "mbox",
    "hbox",
    "overline",
    "bar",
    "hat",
    "tilde",
    "vec",
    "widetilde",
    "widehat",
    "boldmath",
    "textsc",
    "underline",
    "mathscr",
    "textsf",
    "texttt",
    "ensuremath",
    "emph",
    "textnormal",
    "pmb",
    "displaystyle",
    "textstyle",
    "scriptstyle",
    "scriptscriptstyle",
    "limits",
    "nolimits",
}
_DROP = {
    "left",
    "right",
    "big",
    "Big",
    "bigg",
    "Bigg",
    "bigl",
    "bigr",
    "Bigl",
    "Bigr",
    "biggl",
    "biggr",
    "Biggl",
    "Biggr",
    "middle",
    "nonumber",
    "notag",
    "strut",
    "hfill",
}
_INVISIBLE = {"phantom", "hphantom", "vphantom", "label", "ref", "hspace", "vspace", "color"}
_TOKEN = re.compile(r"\\([A-Za-z]+|.)|([{}^_&~])|(\s+)|([^\\{}^_&~\s])", re.S)


def _tokens(src: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for m in _TOKEN.finditer(src):
        if m.group(1) is not None:
            out.append(("cmd", m.group(1)))
        elif m.group(2):
            out.append(("ctl", m.group(2)))
        elif m.group(3):
            out.append(("ws", " "))
        else:
            out.append(("chr", m.group(4)))
    return out


class _Reader:
    def __init__(self, src: str) -> None:
        self.toks = _tokens(src)
        self.i = 0

    def group(self) -> str:
        """Read one argument: a braced group or a single token."""
        while self.i < len(self.toks) and self.toks[self.i][0] == "ws":
            self.i += 1
        if self.i >= len(self.toks):
            return ""
        if self.toks[self.i] == ("ctl", "{"):
            self.i += 1
            return self.run(stop="}")
        return self.one()

    def run(self, stop: str | None = None) -> str:
        parts: list[str] = []
        while self.i < len(self.toks):
            if stop and self.toks[self.i] == ("ctl", stop):
                self.i += 1
                break
            parts.append(self.one())
        return "".join(parts)

    def one(self) -> str:
        kind, val = self.toks[self.i]
        self.i += 1
        if kind == "ws":
            return " "
        if kind == "chr":
            return {"=": " = ", "<": " < ", ">": " > "}.get(val, val)
        if kind == "ctl":
            if val == "{":
                return self.run(stop="}")
            if val in "^_":
                arg = self.group().strip()
                if not arg:
                    return ""
                return val + (arg if len(arg) == 1 or re.fullmatch(r"[-+]?\w+", arg) else "{" + arg + "}")
            return " " if val in "&~" else ""
        if val in ("frac", "tfrac", "dfrac"):
            num, den = self.group().strip(), self.group().strip()
            return f"({num})/({den})" if len(num) > 1 or len(den) > 1 else f"{num}/{den}"
        if val == "sqrt":
            return f"√({self.group().strip()})"
        if val in _SPACES:
            return " " if val != "!" else ""
        if val in ("\\", "newline"):
            return " "
        if val in _INVISIBLE:  # \\phantom{-} aligns a column. Reading it would flip a sign.
            self.group()
            return ""
        if val in _WRAPPERS:
            return ""
        if val in _DROP:
            if self.i < len(self.toks) and self.toks[self.i] == ("chr", "."):
                self.i += 1  # \right.
            return ""
        return _SYMBOLS.get(val, val)


def to_text(src: str) -> str:
    """Linearise LaTeX math."""
    src = src.replace("\\displaystyle", "").replace("%\n", "")
    src = re.sub(r"\\(?:penalty\s*-?\d*|[hvm]skip\s*-?[\d.]+\s*(?:pt|em|ex|mu|cm)(?:\s*plus\s*[\d.]+\w+)?)", " ", src)
    src = re.sub(r"\\(?:begin|end)\s*\{[^{}]*\}(?:\[[^\]]*\])?", " ", src)
    out = _Reader(src).run()
    out = re.sub(r"\s+", " ", out)
    out = re.sub(r"([(⟨])\s+", r"\1", out)
    out = re.sub(r"\s+([),.;⟩])", r"\1", out)
    out = re.sub(r"(\d)\s+\((\d[\d.]*)\)", r"\1(\2)", out)  # 1.246 (28) -> 1.246(28)
    return out.strip()
