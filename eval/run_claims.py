"""Score every claim in the benchmark with every verifier and save the raw scores.

numbers     the number gate: pass or fail, plain code
nli         DeBERTa NLI, best window of the passage
hhem        Vectara HHEM-2.1 on the whole passage (only with --hhem, needs PyTorch)
judge       the chat model, asked whether the passage states the claim
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pydantic import BaseModel

from research_auditor.gates import best_window, number_gate
from research_auditor.ingest.arxiv import load
from research_auditor.models.llm import ChatModel, LLMError
from research_auditor.models.scorers import OnnxEntailment

ROOT = Path(__file__).resolve().parent.parent
HHEM = ("vectara/hallucination_evaluation_model", "main")


class Judgement(BaseModel):
    supported: bool


def judge(llm: ChatModel, passage: str, claim: str) -> tuple[float | None, float]:
    system = (
        "You check claims against a passage from a physics paper. The claim is supported only if the passage "
        "states it. Compare every number, uncertainty, unit, sign and symbol, and what each number refers to. "
        "A correctly rounded number or a correct unit conversion is supported. Any other difference is not."
    )
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"<passage>\n{passage}\n</passage>\n\nClaim: {claim}\n\nIs the claim supported?"},
    ]
    try:
        got, usage = llm.ask(msgs, Judgement, max_tokens=20)
    except LLMError:
        return None, 0.0
    return float(got.supported), usage.seconds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="synthetic")
    ap.add_argument("--hhem", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    args = ap.parse_args()
    passages = {p.id: p for f in (ROOT / "data/corpus").glob("*.json") for p in load(f)[1]}
    raw = ROOT / "eval/results/raw"
    raw.mkdir(parents=True, exist_ok=True)
    llm = None if args.no_judge else ChatModel.from_env(cache=ROOT / f".cache/judge-{args.shard}.jsonl")
    nli = OnnxEntailment()
    hhem = None
    if args.hhem:
        from transformers import AutoModelForSequenceClassification

        # The model ships its own code, so it only ever runs on a throwaway benchmark machine.
        hhem = AutoModelForSequenceClassification.from_pretrained(HHEM[0], revision=HHEM[1], trust_remote_code=True)
    for name in args.sets.split(","):
        rows = [json.loads(x) for x in (ROOT / f"eval/data/claims_{name}.jsonl").read_text().splitlines()]
        rows = [r for i, r in enumerate(rows) if i % args.of == args.shard]
        tag = llm.name if llm else ("hhem" if hhem else "nli")
        with (raw / f"claims-{name}-{tag}-{args.shard:02d}.jsonl").open("w") as f:
            for n, r in enumerate(rows):
                cited = [passages[i] for i in r["passage"].split(",")]
                body = "\n".join(p.text for p in cited)
                t0 = time.perf_counter()
                check, results = number_gate(r["claim"], cited)
                t1 = time.perf_counter()
                score, _ = best_window(r["claim"], cited, nli, results)
                t2 = time.perf_counter()
                rec = {
                    "id": r["id"],
                    "numbers": check.ok,
                    "why": check.detail,
                    "nli": round(score or 0.0, 4),
                    "nli_whole": round(nli.score([(body, r["claim"])])[0], 4),
                    "ms": {"numbers": round((t1 - t0) * 1000, 2), "nli": round((t2 - t1) * 1000, 1)},
                }
                if hhem is not None:
                    t3 = time.perf_counter()
                    rec["hhem_revision"] = getattr(hhem.config, "_commit_hash", None)
                    rec["hhem"] = round(float(hhem.predict([(body, r["claim"])])[0]), 4)
                    rec["ms"]["hhem"] = round((time.perf_counter() - t3) * 1000, 1)
                if llm:
                    rec["judge"], secs = judge(llm, body[:6000], r["claim"])
                    rec["ms"]["judge"] = round(secs * 1000)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if n % 25 == 0:
                    print(name, n, len(rows), flush=True)


if __name__ == "__main__":
    main()
