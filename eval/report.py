"""Write the result tables into README.md and eval/README.md from results/summary.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SYSTEMS = {
    "plain": "Plain RAG",
    "rerank": "Plain RAG with a reranker",
    "loop": "This agent",
}
ABLATIONS = {
    "loop": "The full agent",
    "loop-no-cover": "without the coverage check",
    "loop-no-numbers": "without the number gate",
    "loop-no-entailment": "without the entailment gate",
    "loop-no-repair": "without sending sentences back",
}
VERIFIERS = {
    "numbers": "Number gate alone",
    "numbers+nli": "Number gate, plus entailment for sentences without a measurement (used here)",
    "nli": "Entailment (DeBERTa NLI, best passage window)",
    "hhem": "Vectara HHEM-2.1",
    "judge:gemma-4-e4b": "Gemma 4 E4B as judge",
    "judge:qwen3.5-4b": "Qwen3.5 4B as judge",
}
MODELS = {"qwen3.5-4b": "Qwen3.5 4B", "gemma-4-e4b": "Gemma 4 E4B"}


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows]]
    return "\n".join(lines)


def answers(run: dict[str, Any], systems: dict[str, str]) -> str:
    rows = []
    for m, name in MODELS.items():
        for s, label in systems.items():
            if (r := run.get(m, {}).get(s)) is None:
                continue
            rows.append([name, label, str(r["right"]), str(r["partial"]), str(r["wrong"]), str(r["refused"]),
                         f"{r['seconds_median']:.0f} s", f"{r['tokens_mean']:,}"])  # fmt: skip
    head = ["Model", "System", "Right", "Partly right", "Wrong", "Refused, though answerable", "Median time", "Tokens"]
    return table(head, rows)


def share(k: int, n: int) -> str:
    return f"{k} of {n}"


def claims(summary: dict[str, Any]) -> str:
    syn, nat = summary["claims_synthetic"]["test"], summary["claims_natural"].get("all", {})
    rows = []
    for v, label in VERIFIERS.items():
        if v not in syn:
            continue
        a, b, ms = syn[v], nat.get(v), syn[v]["ms_median"]
        time = f"{ms:.0f} ms" if ms and ms < 1000 else f"{ms / 1000:.1f} s" if ms else ""
        if v == "numbers+nli":
            time = "2 ms or 1.1 s"  # one of the two checks runs, see the rows around it
        rows.append([label, share(*a["true_kept"]), share(*a["false_caught"]),
                     share(*b["true_kept"]) if b else "", share(*b["false_caught"]) if b else "",
                     time])  # fmt: skip
    head = ["Check", "Edited claims: true kept", "false caught", "Model-written: true kept", "false caught", "Time each"]
    return table(head, rows)


def render(summary: dict[str, Any]) -> dict[str, str]:
    return {
        "final": answers(summary["final"], SYSTEMS),
        "claims": claims(summary),
        "first-run": answers(summary["first_run"]["test"], SYSTEMS),
        "second-run": answers(summary["second_run"]["test"], SYSTEMS),
        "development": answers(summary["development"]["test"], SYSTEMS),
        "ablations": answers(summary["first_run"]["test"], ABLATIONS),
    }


def fill(text: str, blocks: dict[str, str]) -> str:
    for name, body in blocks.items():
        a, b = f"<!-- {name} -->\n", f"\n<!-- /{name} -->"
        if a in text and b in text:
            text = text[: text.index(a) + len(a)] + body + text[text.index(b) :]
    return text


def main() -> int:
    blocks = render(json.loads((ROOT / "eval/results/summary.json").read_text()))
    stale = 0
    for path in (ROOT / "README.md", ROOT / "eval/README.md"):
        old = path.read_text()
        new = fill(old, blocks)
        stale += old != new
        if "--check" not in sys.argv:
            path.write_text(new)
    return stale if "--check" in sys.argv else 0


if __name__ == "__main__":
    sys.exit(main())
