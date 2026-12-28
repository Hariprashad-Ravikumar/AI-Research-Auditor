"""List the sentences the one-pass systems wrote, for labelling by hand.

Only `plain` and `rerank` are used: they show what a model writes before any check has touched it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "eval/results/raw"


def main() -> None:
    known = {json.loads(x)["id"]: json.loads(x) for x in (ROOT / "eval/data/questions.jsonl").read_text().splitlines()}
    path = ROOT / "eval/data/claims_natural.jsonl"
    old = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    have = {(r["claim"], r["passage"]) for r in old}
    new = []
    for f in sorted(RAW.glob("questions-*")):
        if not re.search(r"-(plain|rerank)-", f.stem):
            continue
        for r in map(json.loads, f.read_text().splitlines()):
            for c in r["claims"]:
                key = (c["text"], ",".join(c["cites"]))
                if key in have or not all(":" in i for i in c["cites"]) or not c["cites"]:
                    continue
                have.add(key)
                new.append({"model": r["model"], "question": r["id"], "split": known[r["id"]]["split"],
                            "claim": c["text"], "passage": key[1], "label": ""})  # fmt: skip
    rows = old + [{"id": f"n{len(old) + i:03d}", **r} for i, r in enumerate(new)]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(len(old), "labelled,", len(new), "new")


if __name__ == "__main__":
    main()
