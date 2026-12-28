import pytest
from eval.score import has_value, outcome, sign_test

Q = {"type": "multihop", "need": [{"value": "2.849(92)(52)", "near": "proton"}, {"value": "-1.819(76)(29)", "near": "neutron"}]}


def run(*texts, status="answered"):
    return {"status": status, "claims": [{"text": t} for t in texts]}


@pytest.mark.parametrize(
    "texts,want",
    [
        (["The proton moment is 2.849(92)(52).", "The neutron moment is -1.819(76)(29)."], "right"),
        (["The proton moment is 2.85 and the neutron moment is -1.82."], "right"),
        (["The neutron moment is 2.849(92)(52).", "The proton moment is -1.819(76)(29)."], "wrong"),
        (["The proton moment is 2.849(92)(52)."], "partial"),
        (["The passages do not state the magnetic moments."], "refused"),
    ],
)
def test_outcomes(texts, want):
    assert outcome(Q, run(*texts)) == want


def test_unanswerable():
    q = {"type": "unanswerable"}
    assert outcome(q, run(status="refused")) == "right-refusal"
    assert outcome(q, run("The bottom sigma term is 82(29) MeV.")) == "wrong"


def test_rounding_is_limited():
    assert has_value("1.0264(77)", "g_T is 1.03") and not has_value("1.0264(77)", "g_T is 1")
    assert has_value("429 MeV", "0.429 GeV")


def test_sign_test():
    assert sign_test(5, 5) == 1.0 and sign_test(10, 0) == 0.002
