import pytest

from fakes import Overlap, ScriptedLLM, small_store
from research_auditor.graph import Auditor, Config, clean, route_question
from research_auditor.passages import Passage
from research_auditor.tools import LocalTools

GOOD = {"text": "The isovector axial charge is 1.246(28).", "passages": ["P1"]}
YES = {"answered": True, "missing": ""}


def auditor(llm, **cfg):
    return Auditor(LocalTools(small_store()), llm, relevance=Overlap(flip=True), entailment=Overlap(), config=Config(**cfg))


def test_verified_answer():
    out = auditor(ScriptedLLM(Draft=[{"claims": [GOOD], "missing": ""}], Coverage=[YES])).ask(
        "What is the isovector axial charge?"
    )
    assert out["status"] == "answered"
    claim = out["claims"][0]
    assert claim["cites"] == ["2401.00001:S1.p1"]
    p = out["passages"][claim["span"]["passage"]]
    assert "1.246(28)" in p["segs"][0][1][claim["span"]["start"] : claim["span"]["end"]]
    assert out["cost"]["llm_calls"] == 2


def test_wrong_number_is_sent_back_and_fixed():
    bad = {**GOOD, "text": "The isovector axial charge is 1.426(28)."}
    llm = ScriptedLLM(Draft=[{"claims": [bad], "missing": ""}], Repair=[{"claims": [GOOD]}], Coverage=[YES])
    out = auditor(llm).ask("What is the isovector axial charge?")
    assert [c["text"] for c in out["claims"]] == [GOOD["text"]]
    assert out["repairs"] == 1 and "not in the source" in out["removed"][0]["problems"][0]
    feedback = next(m for name, m in llm.seen if name == "Repair")[-1]["content"]
    assert "1.426(28)" in feedback and "2401.00001:S1.p1" not in feedback


def test_stubborn_model_ends_in_refusal():
    bad = [{"text": f"The isovector axial charge is 1.{n}(28).", "passages": ["P1"]} for n in (311, 322, 333, 344)]
    llm = ScriptedLLM(Draft=[{"claims": bad[:1], "missing": ""}], Repair=[{"claims": [b]} for b in bad[1:]])
    out = auditor(llm).ask("What is the isovector axial charge?")
    assert out["status"] == "refused" and out["claims"] == [] and out["repairs"] == 2
    assert len(out["removed"]) == 3 and out["missing"]


def test_wrong_label_is_corrected_without_a_model():
    out = auditor(ScriptedLLM(Draft=[{"claims": [{**GOOD, "passages": ["P2"]}], "missing": ""}], Coverage=[YES])).ask(
        "What is the isovector axial charge?"
    )
    assert out["claims"][0]["cites"] == ["2401.00001:S1.p1"] and out["repairs"] == 0


def test_invented_citation_never_ships():
    llm = ScriptedLLM(
        Draft=[{"claims": [{"text": "Lattice QCD is fun.", "passages": ["P9"]}], "missing": ""}],
        Repair=[{"claims": []}],
    )
    out = auditor(llm).ask("What is the isovector axial charge?")
    assert out["status"] == "refused" and "was not retrieved" in out["removed"][0]["problems"][0]


def test_true_but_beside_the_point_is_a_refusal():
    llm = ScriptedLLM(Draft=[{"claims": [GOOD], "missing": ""}], Coverage=[{"answered": False, "missing": "the scalar charge"}])
    out = auditor(llm).ask("What is the isovector scalar charge?")
    assert out["status"] == "refused" and out["missing"] == "the scalar charge"


def test_second_look_finds_what_the_first_missed():
    axial = {"text": "The isovector axial charge is 1.246(28).", "passages": ["P1"]}
    tensor = {"text": "Twisted mass gives an isovector tensor charge of 0.936(25).", "passages": ["P2"]}
    llm = ScriptedLLM(
        Draft=[{"claims": [axial], "missing": ""}, {"claims": [tensor], "missing": ""}],
        Coverage=[{"answered": False, "missing": "the twisted mass tensor charge"}, YES],
    )
    out = auditor(llm, keep=1, max_looks=1).ask("What is the isovector axial charge, and the twisted mass one for tensor?")
    assert out["status"] == "answered" and [c["text"] for c in out["claims"]] == [axial["text"], tensor["text"]]
    second = [m for name, m in llm.seen if name == "Draft"][1][-1]["content"]
    assert "Already established" in second and '"P2"' in second and '"P1"' not in second


def test_second_look_happens_once_and_can_still_refuse():
    llm = ScriptedLLM(Draft=[{"claims": [], "missing": "the scalar charge"}])
    out = auditor(llm, keep=1, max_looks=1).ask("What is the isovector scalar charge?")
    steps = [e["step"] for e in out["trace"]]
    assert steps.count("look_again") == 1 and steps.count("draft") == 2
    assert out["status"] == "refused" and out["missing"] == "the scalar charge"


def test_rewrites_are_bounded():
    llm = ScriptedLLM(Plan=[{"parts": ["zzz qqqq"]}], Rewrite=[{"query": "yyyy wwww"}], Draft=[{"claims": [], "missing": "x"}])
    out = auditor(llm, relevance=0.9).ask("Compare zzz and qqqq?")
    assert out["rewrites"] == 2 and out["status"] == "refused" and out["missing"] == "x"


def test_two_results_get_a_tension_from_code():
    claims = [
        {"text": "Clover fermions give an isovector tensor charge of 0.989(32).", "passages": ["P1", "P2", "P3"]},
        {"text": "Twisted mass gives an isovector tensor charge of 0.936(25).", "passages": ["P1", "P2", "P3"]},
    ]
    llm = ScriptedLLM(
        Plan=[{"parts": ["tensor charge clover", "tensor charge twisted mass"]}],
        Draft=[{"claims": claims, "missing": ""}],
        Coverage=[YES],
    )
    out = auditor(llm).ask("Do the two tensor charge results agree?")
    assert out["status"] == "answered", out["removed"]
    assert out["agreement"][0]["sigma"] == 1.31


@pytest.mark.parametrize(
    "q,route",
    [
        ("What is the axial charge in the clover paper?", "lookup"),
        ("How do the clover and twisted mass tensor charges compare?", "loop"),
    ],
)
def test_router(q, route):
    assert route_question(q) == route


def test_model_failure_is_a_refusal_not_a_crash():
    out = auditor(ScriptedLLM()).ask("What is the isovector axial charge?")
    assert out["status"] == "refused"


def test_labels_and_latex_are_cleaned_out_of_claims():
    assert clean(r"PNDME finds $\sigma_{\pi N} = 59.6(7.4)$ MeV [P1, P2].") == "PNDME finds σ_{π N} = 59.6(7.4) MeV."


def test_copied_labels_go():
    assert clean("The run has 523 configurations according to P3.") == "The run has 523 configurations."


def test_saying_nothing_is_not_a_claim():
    say = {"text": "The passages do not state the scalar charge.", "passages": []}
    out = auditor(ScriptedLLM(Draft=[{"claims": [say], "missing": ""}])).ask("What is the scalar charge?")
    assert out["status"] == "refused" and "scalar charge" in out["missing"] and out["removed"] == []


def test_a_passage_with_the_value_outranks_one_that_only_talks_about_it():
    a = auditor(ScriptedLLM())
    talk = Passage("p:1", "p", "S1", "Methods", "text", [["t", "The isovector tensor charge g_T needs renormalization."]])
    value = small_store().get("2401.00001:S1.p2")
    got = a._score("What is the isovector tensor charge?", [talk, value])
    assert got[1] > got[0]


def test_agreement_skips_a_missing_power_of_ten():
    from research_auditor.gates import ClaimReport
    from research_auditor.graph import _agreement

    with_power = ClaimReport("The tensor charge g_T is 68.85(14) × 10^-10.", ["a"])
    without = ClaimReport("The tensor charge g_T is 68.4(5).", ["b"])
    assert _agreement([with_power, without]) == []
    assert _agreement([without, ClaimReport("The tensor charge g_T is 68.8(5).", ["c"])])
