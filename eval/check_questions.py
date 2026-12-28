"""Check the question set against the corpus, and record which passages hold each gold value."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

from research_auditor.ingest.arxiv import load
from research_auditor.quantities import check, parse

ROOT = Path(__file__).resolve().parent.parent


def holders(item: dict, passages) -> list[str]:
    out = []
    for p in passages:
        if "text" in item:
            hit = bool(re.search(item["text"], p.text, re.I))
        else:
            hit = any(
                all(m.ok or (m.claim.is_count and m.source) for m in check(v, p.text)) and parse(v)
                for v in [item["value"], *item.get("alt", [])]
            )
        if hit:
            out.append(p.id)
    return out


def main() -> int:
    passages = [p for f in sorted((ROOT / "data/corpus").glob("*.json")) for p in load(f)[1]]
    rows, bad = [], 0
    for q in yaml.safe_load((ROOT / "eval/data/questions.yaml").read_text()):
        papers = set(q.get("paper", "").split(","))
        q["evidence"] = [holders(it, [p for p in passages if p.paper in papers]) for it in q.get("need", [])]
        if q["type"] != "unanswerable" and not all(q["evidence"]):
            bad += 1
            print("NO EVIDENCE", q["id"], [n for n, e in zip(q["need"], q["evidence"], strict=True) if not e])
        rows.append(q)
    out = ROOT / "eval/data/questions.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    kinds = {k: sum(r["type"] == k for r in rows) for k in ("lookup", "buried", "multihop", "unanswerable")}
    print(len(rows), "questions", kinds, "problems:", bad)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
