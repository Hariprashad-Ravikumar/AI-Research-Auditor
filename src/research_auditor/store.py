"""The index: SQLite FTS5 for keywords, a NumPy matrix for vectors, one join to fuse them.

A few thousand passages fit in memory, and an exact dot product over them takes well under a
millisecond, so a vector database would add a service and remove nothing.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .gates import stated_concepts
from .ingest.arxiv import load
from .lexicon import Concept, Lexicon
from .models.scorers import Embedder
from .passages import Paper, Passage

_GREEK = dict(
    zip(
        "αβγδεζηθκλμνξπρστφχψωΓΔΘΛΞΠΣΦΨΩℓ",
        re.split(
            r"\s+",
            "alpha beta gamma delta epsilon zeta eta theta kappa lambda mu nu xi pi rho sigma tau phi chi psi omega "
            "gamma delta theta lambda xi pi sigma phi psi omega ell",
        ),
        strict=True,
    )
)
_TOKEN = re.compile(r"\d[\d.]*(?:\(\d[\d.]*\))+|[A-Za-zα-ωΑ-Ωℓ]+_\{?[A-Za-zα-ω0-9]+|\d+\.\d+|[A-Za-zα-ωΑ-Ωℓ]+\d*|\d+")
_STOP = frozenset(
    re.split(
        r"\s+",
        "a an and are as at be by for from has have how in is it its of on or that the their them these this to was we "
        "were what when where which who with do does did than then into paper report reported value",
    )
)


def tokenize(text: str) -> list[str]:
    """Words, symbols and numbers as safe index terms. `g_A` and `1.246(28)` each stay one term."""
    out = []
    text = re.sub(r"_\{([^{}]{1,12})\}", lambda m: "_" + m[1].replace(" ", ""), text)  # σ_{π N} and sigma_piN agree
    for m in _TOKEN.finditer(text):
        t = "".join(_GREEK.get(ch, ch) for ch in m[0]).lower()
        if t in _STOP:
            continue
        if m[0][0].isdigit() and "(" in t:
            out.append(re.sub(r"\W", "x", t.split("(")[0]))
        out.append(re.sub(r"[^a-z0-9]", "x", t))
    return out


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float
    ranks: dict[str, int] = field(default_factory=dict)


class Store:
    """Papers and passages, with keyword, vector and metadata lookup."""

    def __init__(
        self,
        papers: Sequence[Paper],
        passages: Sequence[Passage],
        *,
        embedder: Embedder | None = None,
        lexicon: Lexicon | None = None,
        vectors: np.ndarray | None = None,
    ) -> None:
        self.papers = {p.id: p for p in papers}
        self.passages = list(passages)
        self.by_id = {p.id: i for i, p in enumerate(self.passages)}
        if len(self.by_id) != len(self.passages):
            raise ValueError("passage ids are not unique")
        self.embedder = embedder
        self.lexicon = lexicon or Lexicon()
        self.vectors = vectors
        self._stated: dict[int, frozenset[Concept]] = {}
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.execute("CREATE VIRTUAL TABLE fts USING fts5(body, tokenize='porter ascii')")
        self.db.executemany(
            "INSERT INTO fts(rowid, body) VALUES (?, ?)",
            ((i, " ".join(tokenize(self.context(p)))) for i, p in enumerate(self.passages)),
        )
        self.db.execute(
            "CREATE TABLE papers(id TEXT PRIMARY KEY, title TEXT, authors TEXT, published TEXT, license TEXT, url TEXT)"
        )
        self.db.executemany(
            "INSERT INTO papers VALUES (?,?,?,?,?,?)",
            ((p.id, p.title, "; ".join(p.authors), p.published, p.license, p.url) for p in papers),
        )

    # ---- loading

    @classmethod
    def from_corpus(cls, folder: Path, embedder: Embedder | None = None, cache: Path | None = None) -> Store:
        papers, passages = [], []
        for path in sorted(folder.glob("*.json")):
            paper, ps = load(path)
            papers.append(paper)
            passages += ps
        if not papers:
            raise FileNotFoundError(f"no papers in {folder}")
        store = cls(papers, passages, embedder=embedder)
        if embedder:
            store.vectors = store._embed_all(embedder, cache)
        return store

    def _embed_all(self, embedder: Embedder, cache: Path | None) -> np.ndarray:
        texts = [self.context(p) for p in self.passages]
        key = f"{embedder.name}-{_digest(texts)}"
        path = cache / f"vectors-{key}.npy" if cache else None
        if path and path.exists():
            return np.load(path, allow_pickle=False)
        vecs = embedder.embed(texts)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vecs)
        return vecs

    # ---- search

    def context(self, p: Passage) -> str:
        """The passage with its paper and section in front, which is what gets indexed."""
        return f"{self.papers[p.paper].title}. {p.section_title}. {p.text}"

    def keyword(self, query: str, k: int) -> list[int]:
        terms = list(dict.fromkeys(tokenize(" ".join([query, *self.lexicon.expand(query)]))))
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        rows = self.db.execute("SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?", (match, k))
        return [r[0] for r in rows]

    def dense(self, query: str, k: int) -> list[int]:
        if self.embedder is None or self.vectors is None:
            return []
        scores = self.vectors @ self.embedder.embed([query], query=True)[0]
        return [int(i) for i in np.argsort(-scores)[:k]]

    def by_value(self, query: str, k: int, pool: int = 300) -> list[int]:
        """Passages that report a value of the quantity the query asks for, in keyword order.

        A paper talks about g_T on every page and gives it on two. Neither other ranking knows the difference.
        """
        wanted = self.lexicon.asked(query)
        if not wanted:
            return []
        out = []
        for i in self.keyword(query, pool):
            if i not in self._stated:
                self._stated[i] = stated_concepts(self.passages[i].text, self.lexicon)
            if any(not w.clashes(c) for w in wanted for c in self._stated[i]):
                out.append(i)
        return out[:k]

    def search(self, query: str, k: int = 20, *, pool: int = 40, papers: Iterable[str] | None = None) -> list[Hit]:
        """Reciprocal rank fusion of the rankings. Works without an embedder too."""
        rankings = {
            "keyword": self.keyword(query, pool),
            "dense": self.dense(query, pool),
            "value": self.by_value(query, pool),
        }
        allowed = set(papers) if papers is not None else None
        score: dict[int, float] = {}
        ranks: dict[int, dict[str, int]] = {}
        for name, ids in rankings.items():
            for r, i in enumerate(ids):
                score[i] = score.get(i, 0.0) + 1 / (60 + r)
                ranks.setdefault(i, {})[name] = r + 1
        order = sorted(score, key=lambda i: (-score[i], i))
        hits = [Hit(self.passages[i], score[i], ranks[i]) for i in order]
        return [h for h in hits if allowed is None or h.passage.paper in allowed][:k]

    # ---- lookup

    def get(self, passage_id: str) -> Passage | None:
        i = self.by_id.get(passage_id)
        return None if i is None else self.passages[i]

    def section(self, passage_id: str) -> list[Passage]:
        """The parent: every passage of the section the given one belongs to."""
        p = self.get(passage_id)
        return [q for q in self.passages if p and q.paper == p.paper and q.section == p.section]

    def list_papers(self, text: str = "") -> list[dict[str, str]]:
        like = f"%{text}%"
        cols = ("id", "title", "authors", "published", "license", "url")
        rows = self.db.execute(
            f"SELECT {', '.join(cols)} FROM papers WHERE title LIKE ? OR authors LIKE ? ORDER BY id", (like, like)
        )
        return [dict(zip(cols, r, strict=True)) for r in rows]


def _digest(texts: list[str]) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(texts).encode()).hexdigest()[:12]
