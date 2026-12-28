"""Build a ready-to-use auditor from the shipped corpus and the default models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .graph import Auditor, Config
from .models.llm import LLM, ChatModel
from .store import Store
from .tools import LocalTools, MCPTools, Tools

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data/corpus"
CACHE = Path.home() / ".cache/research-auditor"


def load_store(corpus: Path = CORPUS, *, models: bool = True, cache: Path | None = CACHE) -> Store:
    """With `models=False` search uses keywords only and downloads nothing."""
    if not models:
        return Store.from_corpus(corpus)
    from .models.scorers import OnnxEmbedder

    return Store.from_corpus(corpus, OnnxEmbedder(), cache)


def load_scorers() -> dict[str, Any]:
    from .models.scorers import OnnxEntailment, OnnxRelevance

    return {"relevance": OnnxRelevance(), "entailment": OnnxEntailment()}


def build(
    store: Store,
    *,
    llm: LLM | None = None,
    config: Config | None = None,
    mcp: Any = None,
    scorers: dict[str, Any] | None = None,
) -> Auditor:
    tools: Tools = MCPTools(mcp) if mcp is not None else LocalTools(store)
    return Auditor(
        tools,
        llm or ChatModel.from_env(),
        helper=None if llm else ChatModel.from_env("helper"),
        config=config,
        **(load_scorers() if scorers is None else scorers),
    )
