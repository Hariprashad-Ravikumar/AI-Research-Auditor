import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic import BaseModel

from research_auditor.models.llm import ChatModel, LLMError


class Out(BaseModel):
    x: int


@pytest.fixture
def server():
    """A tiny chat-completions server that answers from a list and records what it was sent."""

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            H.seen.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            status, text = H.answers.pop(0)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "choices": [{"message": {"content": text}}],
                        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                    }
                ).encode()
            )

        def log_message(self, *a):
            pass

    H.answers, H.seen = [], []
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield H, f"http://127.0.0.1:{s.server_port}/v1"
    s.shutdown()


ASK = [{"role": "user", "content": "hi"}]


def test_schema_is_sent_and_parsed(server):
    h, url = server
    h.answers = [(200, '<think>hmm</think>\n```json\n{"x": 4}\n```')]
    got, usage = ChatModel("m", url).ask(ASK, Out)
    assert got.x == 4 and usage.prompt_tokens == 7
    schema = h.seen[0]["response_format"]["json_schema"]["schema"]
    assert schema["required"] == ["x"] and schema["additionalProperties"] is False


def test_one_retry_then_a_clear_error(server):
    h, url = server
    h.answers = [(200, "no json"), (200, '{"x": 1}')]
    assert ChatModel("m", url).ask(ASK, Out)[1].calls == 2
    h.answers = [(200, "no"), (200, "still no")]
    with pytest.raises(LLMError, match="valid Out") as e:
        ChatModel("m", url).ask(ASK, Out)
    assert e.value.usage.calls == 2, "a failed call still costs something"
    assert [b["temperature"] for b in h.seen] == [0, 0.7] * 2


def test_cache_replays_with_the_original_timing(server, tmp_path):
    h, url = server
    h.answers = [(200, '{"x": 1}')]
    path = tmp_path / "c.jsonl"
    _, first = ChatModel("m", url, cache=path).ask(ASK, Out)
    _, again = ChatModel("m", url, cache=path).ask(ASK, Out)
    assert again.seconds == first.seconds and len(h.seen) == 1


def test_server_errors_are_reported(server):
    h, url = server
    h.answers = [(400, "x")]
    with pytest.raises(LLMError, match="400"):
        ChatModel("m", url).ask(ASK, Out)


def test_roles_can_use_another_model(monkeypatch):
    monkeypatch.setenv("AUDITOR_MODEL", "big")
    monkeypatch.setenv("AUDITOR_HELPER_MODEL", "small")
    monkeypatch.setenv("AUDITOR_BASE_URL", "https://api.example.com/v1")
    assert ChatModel.from_env().name == "big" and ChatModel.from_env("helper").name == "small"
    assert ChatModel.from_env().extra == {}
