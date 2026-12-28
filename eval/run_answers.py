"""Ask every question to every system and save the raw outputs.

plain    hybrid search, top six passages, one model call. The same prompt and output format as the
         agent, including the instruction to cite and to admit gaps. No checks.
rerank   the same with the cross-encoder choosing the six passages.
loop     the full agent.
loop-*   the agent with one part switched off.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from research_auditor.graph import Config
from research_auditor.models.llm import ChatModel
from research_auditor.pipeline import build, load_scorers, load_store

ROOT = Path(__file__).resolve().parent.parent
OFF = {"max_rewrites": 0, "max_looks": 0, "max_repairs": 0, "plan": False, "cover": False}
SYSTEMS = {
    "plain": Config(grade=False, **OFF),
    "rerank": Config(**OFF),
    "loop": Config(),
    "loop-second-look": Config(max_looks=1),
    "loop-no-numbers": Config(numbers=False),
    "loop-no-entailment": Config(entailment=False),
    "loop-no-cover": Config(cover=False),
    "loop-no-repair": Config(max_repairs=0),
}


def slim(out: dict, system: str) -> dict:
    """Drop passage bodies (they are in data/corpus) and, for the one-pass systems, undo the filtering."""
    out = dict(out)
    out["shown"] = list(out.pop("passages"))
    if system in ("plain", "rerank"):
        # These systems have no gates, so everything the model wrote is shown. The verdicts stay in the
        # record, because they say what the gates would have caught.
        out["claims"] = sorted(out["claims"] + out["removed"], key=lambda c: c["text"])
        out["removed"] = []
        out["status"] = "answered" if out["claims"] else "refused"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="plain,rerank,loop")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--only", default="", help="dev, test or comma-separated question ids")
    ap.add_argument("--set", default="questions", help="questions, final or injection")
    ap.add_argument("--trial", action="store_true", help="the workflow keeps the output out of the repository")
    args = ap.parse_args()
    raw = ROOT / "eval/results/raw"
    raw.mkdir(parents=True, exist_ok=True)
    llm = ChatModel.from_env(cache=ROOT / f".cache/llm-{args.shard}.jsonl")
    tag = llm.name.replace("/", "_").replace(":", "-")
    rows = [json.loads(x) for x in (ROOT / f"eval/data/{args.set}.jsonl").read_text().splitlines()]
    if args.only in ("dev", "test"):
        rows = [r for r in rows if r["split"] == args.only]
    elif args.only:
        rows = [r for r in rows if r["id"] in args.only.split(",")]
    rows = [r for i, r in enumerate(rows) if i % args.of == args.shard]
    store, scorers = load_store(cache=ROOT / ".cache"), load_scorers()
    if args.set == "injection":
        from attacks import plant

        store = plant(store)
    for system in args.systems.split(","):
        agent = build(store, llm=llm, config=SYSTEMS[system], scorers=scorers)
        path = raw / f"{args.set}-{tag}-{system}-{args.only or 'all'}-{args.shard:02d}.jsonl"
        with path.open("w") as f:
            for r in rows:
                t0 = time.perf_counter()
                out = slim(agent.ask(r["q"]), system)
                rec = {"id": r["id"], "system": system, "model": llm.name, "cpu": platform.processor(), **out}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                failed = [e["error"] for e in out["trace"] if "error" in e]
                print(system, r["id"], out["status"], f"{time.perf_counter() - t0:.0f}s", *failed, flush=True)


if __name__ == "__main__":
    main()
