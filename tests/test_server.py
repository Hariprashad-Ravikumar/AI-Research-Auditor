import json

from fastapi.testclient import TestClient

from fakes import Overlap, ScriptedLLM, small_store
from research_auditor.graph import Auditor
from research_auditor.server import create_app
from research_auditor.tools import LocalTools


def live():
    llm = ScriptedLLM(
        Draft=[{"claims": [{"text": "The isovector axial charge is 1.246(28).", "passages": ["P1"]}], "missing": ""}],
        Coverage=[{"answered": True, "missing": ""}],
    )
    agent = Auditor(LocalTools(small_store()), llm, relevance=Overlap(flip=True), entailment=Overlap())
    return TestClient(create_app(auditor=agent))


def test_viewer_is_served_with_a_strict_policy():
    r = TestClient(create_app()).get("/")
    assert r.status_code == 200 and "AI Research Auditor" in r.text
    policy = r.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "unsafe" not in policy


def test_recorded_mode_does_not_answer():
    c = TestClient(create_app())
    assert c.get("/api/health").json()["live"] is False
    assert c.post("/api/ask", json={"question": "What is g_A?"}).status_code == 409


def test_live_question_streams_steps_then_the_answer():
    r = live().post("/api/ask", json={"question": "What is the isovector axial charge?"})
    lines = [json.loads(x) for x in r.text.splitlines()]
    assert [x["step"] for x in lines if "step" in x][-1] == "cover"
    assert lines[-1]["answer"]["claims"][0]["ok"]
    assert not any("claims" in x for x in lines[:-1])  # nothing unchecked leaves the server


def test_other_sites_cannot_post_questions():
    r = live().post("/api/ask", json={"question": "What is g_A?"}, headers={"sec-fetch-site": "cross-site"})
    assert r.status_code == 403
    assert live().post("/api/ask", json={"question": "x" * 1001}).status_code == 422
