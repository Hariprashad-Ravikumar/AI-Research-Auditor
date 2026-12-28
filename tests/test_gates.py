import pytest

from fakes import Overlap
from research_auditor.gates import audit_claim, check_numbers, number_gate
from research_auditor.passages import Passage


def table():
    head = [[[["t", "Ensemble"]], [["t", "a [fm]"]]]]
    rows = ["Ensemble: a09m310; a [fm]: 0.0888(8).", "Ensemble: a06m310; a [fm]: 0.0582(4)."]
    text = "Table 1: Ensembles. " + " ".join(rows)
    i = text.index(rows[0])
    j = text.index(rows[1])
    return Passage(
        "p:T1",
        "p",
        "S1",
        "Setup",
        "table",
        [["t", text]],
        head * 3,
        [(0, 0), (i, i + len(rows[0])), (j, j + len(rows[1]))],
    )


def test_value_from_the_wrong_row():
    ok, _ = number_gate("Ensemble a09m310 has a lattice spacing of 0.0888(8) fm.", [table()])
    assert ok.ok, ok.detail
    bad, _ = number_gate("Ensemble a09m310 has a lattice spacing of 0.0582(4) fm.", [table()])
    assert not bad.ok and "not in the a09m310 row" in bad.detail


def test_unknown_ensemble():
    p = Passage("p:1", "p", "S1", "Setup", "text", [["t", "The lattice spacing is 0.0888(8) fm."]])
    c, _ = number_gate("On a12m220 the lattice spacing is 0.0888(8) fm.", [p])
    assert not c.ok and "a12m220 is not named" in c.detail


@pytest.mark.parametrize(
    "claim,ok",
    [
        ("The tensor charge is 0.989(32).", True),
        ("The axial charge is 0.989(32).", False),
        ("The up-quark axial charge is 0.781(25).", True),
        ("The down-quark axial charge is 0.781(25).", False),
    ],
)
def test_number_has_to_belong_to_the_named_quantity(claim, ok):
    src = "We find g_A = 1.246(28) and g_T = 0.989(32). By flavour, g_A^u = 0.781(25) and g_A^d = -0.440(39)."
    assert all(r.ok for r in check_numbers(claim, src)) is ok


def test_entailment_can_veto_when_numbers_pass():
    p = Passage("p:1", "p", "S1", "Results", "text", [["t", "The disconnected part grows with volume."]])
    r = audit_claim("Quenching removes chiral logarithms entirely.", ["p:1"], {"p:1": p}, scorer=Overlap())
    assert not r.ok and r.checks[-1].gate == "entailment"


def test_no_citation():
    assert audit_claim("Something.", [], {}).problems == ["no citation"]


def test_highlight_is_the_row_with_the_measurement():
    from pathlib import Path

    from research_auditor.gates import locate, number_gate
    from research_auditor.ingest.arxiv import load

    corpus = Path(__file__).resolve().parent.parent / "data/corpus/2511.02326.json"
    table = next(p for p in load(corpus)[1] if p.id == "2511.02326:Sx2.T5~2")
    span = locate([table], number_gate("The two-state fit on C32P23 gives a tensor charge g_T of 0.9873(37).", [table])[1])
    row = table.text[span["start"] : span["end"]]
    assert row.startswith("Ensemble: C32P23") and "0.9873(37)" in row and span["values"] == ["0.9873(37)"]
