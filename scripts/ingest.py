"""Fetch the papers named in data/papers.txt into data/corpus."""

import sys
import time
from pathlib import Path

from research_auditor.ingest.arxiv import client, fetch_paper, save

root = Path(__file__).resolve().parent.parent
ids = [ln.split("#")[0].strip() for ln in (root / "data/papers.txt").read_text().splitlines()]
failed = 0
with client() as http:
    for pid in filter(None, ids):
        try:
            paper, passages = fetch_paper(pid, http)
            save(paper, passages, root / "data/corpus")
            kinds = {k: sum(p.kind == k for p in passages) for k in ("text", "table", "caption")}
            print(f"{pid}{paper.version}  {len(passages):4d} passages {kinds}  {paper.title[:80]}")
        except Exception as e:
            failed += 1
            print(f"{pid}  FAILED: {type(e).__name__}: {e}")
        time.sleep(3)
sys.exit(1 if failed else 0)
