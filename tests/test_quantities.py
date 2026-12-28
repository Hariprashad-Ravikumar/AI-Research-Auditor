from decimal import Decimal as D

import pytest

from research_auditor.latex import to_text
from research_auditor.quantities import Verdict as V
from research_auditor.quantities import check, parse, tension


def one(s):
    qs = parse(s)
    assert len(qs) == 1, [q.text for q in qs]
    return qs[0]


@pytest.mark.parametrize(
    "text,value,err,unit",
    [
        ("1.246(28)", "1.246", ["0.028"], None),
        ("1.246(28)(11)", "1.246", ["0.028", "0.011"], None),
        ("0.8409(4) fm", "0.8409", ["0.0004"], "fm"),
        ("707.5(5.5)", "707.5", ["5.5"], None),
        ("-0.027(13)", "-0.027", ["0.013"], None),
        ("−0.027(13)", "-0.027", ["0.013"], None),
        ("1.23 ± 0.05", "1.23", ["0.05"], None),
        ("1.23 ± 0.05 ± 0.02 GeV", "1.23", ["0.05", "0.02"], "GeV"),
        ("(1.23 ± 0.05) × 10^{-26} e cm", "1.23E-26", ["5E-28"], "e cm"),
        ("1.23(5) × 10^{-2}", "0.0123", ["0.0005"], None),
        ("0.71^{+0.05}_{-0.03} fm^2", "0.71", ["0.05"], "fm^2"),
        ("135 MeV", "135", [], "MeV"),
        ("2.5%", "2.5", [], "%"),
        ("0.1179(9)_{stat}(3)_{sys}", "0.1179", ["0.0009", "0.0003"], None),
    ],
)
def test_parse(text, value, err, unit):
    q = one(text)
    assert q.value == D(value)
    assert [e.plus for e in q.errors] == [D(e) for e in err]
    assert (q.unit.name if q.unit else None) == unit


@pytest.mark.parametrize(
    "text",
    [
        "see Table 3",
        "Ref. [12]",
        "Refs. [3, 4]",
        "SU(3)",
        "N_f = 2+1+1",
        "Section 4.2",
        "Eq. (7)",
        "arXiv:2111.09849",
        "a 32^3 × 64 lattice",
        "ensemble a09m130",
        "in 2024",
        "O(4)",
        "M_π^2",
    ],
)
def test_names_are_not_quantities(text):
    assert parse(text) == []


def test_symbol_and_shared_units():
    q = one("we find g_A = 1.246(28)")
    assert q.symbol == "g_A"
    assert [x.unit.name for x in parse("0.06, 0.09 and 0.12 fm")] == ["fm"] * 3


@pytest.mark.parametrize(
    "claim,source,verdict",
    [
        ("g_A = 1.246(28)", "g_A = 1.246(28)", V.EXACT),
        ("g_A is 1.25", "g_A = 1.246(28)", V.ROUNDED),
        ("g_A = 1.25(3)", "g_A = 1.246(28)", V.ROUNDED),
        ("g_A = 1.246 ± 0.028", "g_A = 1.246(28)", V.EXACT),
        ("1.32", "1.23 ± 0.05", V.ABSENT),
        ("1.25", "1.23 ± 0.05", V.WITHIN_ERROR),
        ("g_A = 1.246(11)", "g_A = 1.246(28)", V.WRONG_ERROR),
        ("g_A = 1.246(30)", "g_A = 1.246(28)(11)", V.COMBINED),
        ("g_A = 1.246(28)", "g_A = 1.246(28)(11)", V.PARTIAL_ERROR),
        ("g_T = 1.246(28)", "g_A = 1.246(28)", V.WRONG_SYMBOL),
        ("0.84 fm^2", "0.84(2) fm", V.WRONG_UNIT),
        ("0.027", "-0.027(13)", V.WRONG_SIGN),
        ("1.5 × 10^{-26} e cm", "1.5 × 10^{-27} e cm", V.WRONG_POWER),
        ("0.135 GeV", "135 MeV", V.CONVERTED),
        ("2.2 GeV^-1", "0.434 fm", V.CONVERTED),
        ("2.2%", "0.022(1)", V.CONVERTED),
        ("5 ensembles", "five ensembles", V.EXACT),
        ("1.246(28)", "no numbers here", V.ABSENT),
    ],
)
def test_verdicts(claim, source, verdict):
    assert check(claim, source)[0].verdict is verdict


def test_best_source_wins():
    src = "g_A = 1.246(28), g_S = 0.972(41) and g_T = 0.989(32)"
    assert check("g_T = 0.989(32)", src)[0].verdict is V.EXACT
    assert check("g_S = 0.989(32)", src)[0].verdict is V.WRONG_SYMBOL


def test_tension():
    t = tension(one("1.246(28)"), one("1.271(13)"))
    assert round(t.sigma, 2) == D("0.81")
    assert t.agree
    with pytest.raises(ValueError):
        tension(one("1.2(1) fm"), one("1.2(1) GeV"))
    t = tension(one("0.840(4) fm"), one("4.257(20) GeV^-1"))
    assert t.sigma < 1


@pytest.mark.parametrize(
    "src,out",
    [
        (r"g_{A}=1.246(28)", "g_A = 1.246(28)"),
        (r"r_{p}=0.84\,\mathrm{fm}", "r_p = 0.84 fm"),
        (r"1.23\pm 0.05\times 10^{-26}\,e\cdot\text{cm}", "1.23 ± 0.05 × 10^-26 e·cm"),
        (r"M_{\pi}\approx 135~\text{MeV}", "M_π ≈ 135 MeV"),
        (r"\frac{1}{2}", "1/2"),
        (r"\phantom{-}0.781(22)", "0.781(22)"),
        (r"3.363(71)\penalty 10000\ \mathrm{MeV}", "3.363(71) MeV"),
        (r"\begin{matrix}1.2\\ 1.3\end{matrix}", "1.2 1.3"),
        (r"\left\langle r_{E}^{2}\right\rangle", "⟨r_E^2⟩"),
    ],
)
def test_latex(src, out):
    assert to_text(src) == out


def test_total_error_in_brackets():
    q = one("w_0 M_Ω = 1.4555(47)(32)[57]")
    assert q.total_error == D("0.0057")
    assert check("1.4555(57)", "1.4555(47)(32)[57]")[0].verdict is V.COMBINED
    assert check("0.1409(60)_{stat}(38)_{syst}[69]", "0.1409(60)_{stat}(38)_{syst}[69]")[0].verdict is V.EXACT


def test_total_error_first():
    q = one("g_T = 1.0264[77]_tot(53)_stat(13)_a(46)_FV(01)_χ(28)_ex(04)_re")
    assert q.total_error == D("0.0077") and len(q.errors) == 6
    assert check("1.0264(77)", q.text)[0].ok and check(q.text, "1.0264(77)")[0].ok


def test_symbol_with_two_values_in_the_source():
    src = "We find σ_πN = 41.9(8.1) MeV. An earlier review quotes 60.9(6.5) MeV."
    assert check("σ_πN = 41.9(8.1) MeV", src)[0].ok
    m = check("σ_πN = 60.9(6.5) MeV", src)[0]
    assert m.verdict is V.WRONG_SYMBOL and "the source gives σ_πN = 41.9(8.1) MeV" in m.explain()


def test_an_equation_number_is_not_a_value():
    assert [q.text for q in parse("Our result (61) agrees with the estimate, a = 68.4(5).")] == ["68.4(5)"]
    assert parse("the muon g-2 and the muon g − 2") == []


def test_escaped_percent():
    assert all(r.ok for r in check("a precision of 0.7%", r"a relative precision of 0.7\%."))
