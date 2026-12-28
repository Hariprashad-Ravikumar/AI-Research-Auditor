"""One client for every OpenAI-compatible server: llama.cpp, Ollama, OpenRouter, Groq, OpenAI, Gemini.

A provider library would hide little here. The request is one POST, and the parts that matter
(schema-constrained output, a replay cache, honest timings) need to be visible.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)
Message = dict[str, str]


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def add(self, other: Usage) -> None:
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.output_tokens += other.output_tokens
        self.seconds += other.seconds


class LLMError(RuntimeError):
    """A model call that failed. `usage` is what it cost anyway."""

    def __init__(self, message: str, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage or Usage()


class LLM(Protocol):
    name: str

    def ask(self, messages: list[Message], schema: type[T], *, max_tokens: int = 700) -> tuple[T, Usage]: ...


@dataclass
class ChatModel:
    """Chat completions with a JSON schema. `cache` replays earlier answers with their original timings."""

    name: str
    base_url: str
    api_key: str = ""
    cache: Path | None = None
    timeout: float = 900
    extra: dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _seen: dict[str, dict[str, Any]] | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls, role: str = "", cache: Path | None = None) -> ChatModel:
        """`AUDITOR_MODEL`, `AUDITOR_BASE_URL` and `AUDITOR_API_KEY`.

        Add a role to override one step, for example `AUDITOR_REWRITE_MODEL` for a cheaper rewriter.
        """

        def env(key: str, default: str = "") -> str:
            return (role and os.environ.get(f"AUDITOR_{role.upper()}_{key}")) or os.environ.get(f"AUDITOR_{key}", default)

        url = env("BASE_URL", "http://localhost:11434/v1")
        local = bool(re.match(r"https?://(localhost|127\.|host\.docker\.internal|llm\b)", url))
        extra = {"chat_template_kwargs": {"enable_thinking": False}} if local else {}
        return cls(env("MODEL", "qwen3.5:4b"), url, env("API_KEY"), cache, extra=extra)

    # ---- cache

    def _load(self) -> dict[str, dict[str, Any]]:
        if self._seen is None:
            self._seen = {}
            if self.cache and self.cache.exists():
                for line in self.cache.read_text().splitlines():
                    rec = json.loads(line)
                    self._seen[rec["key"]] = rec
        return self._seen

    def _remember(self, rec: dict[str, Any]) -> None:
        with self._lock:
            self._load()[rec["key"]] = rec
            if self.cache:
                self.cache.parent.mkdir(parents=True, exist_ok=True)
                with self.cache.open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- calls

    def _post(self, body: dict[str, Any]) -> tuple[str, Usage]:
        key = hashlib.sha256(json.dumps([self.name, body], sort_keys=True).encode()).hexdigest()[:24]
        if (hit := self._load().get(key)) is not None:
            return hit["text"], Usage(1, hit["in"], hit["out"], hit["s"])
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        t0 = time.perf_counter()
        for attempt in range(4):
            try:
                r = httpx.post(
                    f"{self.base_url}/chat/completions",
                    json={**body, **self.extra},
                    headers=headers,
                    timeout=self.timeout,
                )
            except httpx.TransportError as e:
                if attempt == 3:
                    raise LLMError(f"cannot reach {self.base_url}: {e}") from e
                time.sleep(2**attempt)
                continue
            if r.status_code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(float(r.headers.get("retry-after") or 2**attempt))
                t0 = time.perf_counter()
                continue
            break
        if r.status_code != 200:
            raise LLMError(f"{self.base_url} answered {r.status_code}: {r.text[:300]}")
        data = r.json()
        text = data["choices"][0]["message"].get("content") or ""
        u = data.get("usage") or {}
        usage = Usage(1, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), round(time.perf_counter() - t0, 3))
        self._remember({"key": key, "text": text, "in": usage.prompt_tokens, "out": usage.output_tokens, "s": usage.seconds})
        return text, usage

    def ask(self, messages: list[Message], schema: type[T], *, max_tokens: int = 700) -> tuple[T, Usage]:
        """Ask for JSON that fits `schema`. One retry, then give up.

        Small models sometimes fall into a loop at temperature 0, so the retry uses a higher one.
        """
        total = Usage()
        for attempt in range(2):
            text, usage = self._post(
                {
                    "model": self.name,
                    "messages": list(messages),
                    "temperature": 0.7 if attempt else 0,
                    **({"seed": 1} if attempt else {}),
                    "max_tokens": max_tokens,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema.__name__,
                            "strict": True,
                            "schema": _strict(schema.model_json_schema()),
                        },
                    },
                }
            )
            total.add(usage)
            try:
                return schema.model_validate_json(_json_part(text)), total
            except ValidationError as e:
                if attempt:
                    raise LLMError(f"{self.name} did not return valid {schema.__name__} JSON: {text[-160:]!r}", total) from e
        raise AssertionError  # pragma: no cover


def _json_part(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    a, b = text.find("{"), text.rfind("}")
    return text[a : b + 1] if a >= 0 < b else text


def _strict(schema: dict[str, Any]) -> dict[str, Any]:
    """OpenAI's strict mode wants every property required and no extras."""
    if schema.get("type") == "object":
        schema["additionalProperties"] = False
        schema["required"] = list(schema.get("properties", {}))
    for v in list(schema.values()):
        if isinstance(v, dict):
            for w in [v, *[x for x in v.values() if isinstance(x, dict)]]:
                _strict(w)
    schema.pop("title", None)
    return schema
