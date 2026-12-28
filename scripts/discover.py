"""List openly licensed hep-lat papers that have an HTML version, for picking a corpus."""

import sys
from pathlib import Path

from research_auditor.ingest.arxiv import client, discover

since, out = sys.argv[1], Path(sys.argv[2])
with client() as http:
    rows = discover("physics:hep-lat", since, http)
rows = [r for r in rows if r["id"][:4].isdigit() and r["id"][:4] >= "2312"]
rows.sort(key=lambda r: r["id"])
out.parent.mkdir(parents=True, exist_ok=True)
lines = ["\t".join((r["id"], r["categories"].split()[0], r["license"].split("/")[-3], r["title"])) for r in rows]
out.write_text("\n".join(lines) + "\n")
print(len(rows), "papers")
