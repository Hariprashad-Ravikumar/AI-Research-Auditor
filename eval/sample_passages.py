"""Draw the passages that the final questions are about, so that nobody picks the easy ones.

Prints passages in a random but fixed order. Questions F01 to F30 use the first ones that state a fact
a reader could ask about, two passages for a question that needs several facts.
"""

import random
from pathlib import Path

from research_auditor.ingest.arxiv import load
from research_auditor.quantities import parse

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    passages = [p for f in sorted((ROOT / "data/corpus").glob("*.json")) for p in load(f)[1]]
    pool = [p for p in passages if any(q.errors or q.unit for q in parse(p.text))]
    random.Random(2027).shuffle(pool)
    for p in pool[:70]:
        print(f"\n[{p.id}] {p.section_title}\n{p.text[:700]}")


if __name__ == "__main__":
    main()
