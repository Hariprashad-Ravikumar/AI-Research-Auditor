"""Fetch openly licensed papers from arXiv and cut them into passages.

arXiv publishes an HTML version of most papers since late 2023. It keeps section numbers, tables
and the LaTeX of every formula, and each paragraph has an anchor, so a citation can link to the
exact paragraph on arxiv.org. That is why this reads HTML and not PDF.

Only papers under CC BY or CC0 are accepted, because the passages are redistributed in this repo.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag

from ..latex import to_text
from ..passages import Paper, Passage, Segment, seg_text, sentence_spans

OAI = "https://oaipmh.arxiv.org/oai"
OPEN = re.compile(r"creativecommons\.org/(licenses/by/|publicdomain/zero/)")
USER_AGENT = "ai-research-auditor/0.1 (+https://github.com/Hariprashad-Ravikumar/AI-Research-Auditor)"
MAX_WORDS = 170
_SECTIONS = {"ltx_section", "ltx_subsection", "ltx_subsubsection", "ltx_appendix", "ltx_paragraph"}
_SKIP = {"ltx_note", "ltx_ERROR", "ltx_tag_note", "ltx_bibliography", "ltx_authors", "ltx_role_footnote"}


def client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True)


def fetch_metadata(arxiv_id: str, http: httpx.Client) -> dict[str, Any]:
    """Title, authors and licence from arXiv's OAI-PMH interface, the only one that states the licence."""
    r = http.get(
        OAI, params={"verb": "GetRecord", "identifier": f"oai:arXiv.org:{arxiv_id}", "metadataPrefix": "arXiv"}
    )
    r.raise_for_status()
    soup = BeautifulSoup(r.content, "xml")
    meta = soup.find("arXiv")
    if not isinstance(meta, Tag):
        raise ValueError(f"no arXiv record for {arxiv_id}")
    return record(meta)


def record(meta: Tag) -> dict[str, Any]:
    def get(name: str) -> str:
        el = meta.find(name)
        return re.sub(r"\s+", " ", el.get_text()).strip() if el else ""

    authors = []
    for a in meta.find_all("author"):
        fore, last = a.find("forenames"), a.find("keyname")
        authors.append(" ".join(x.get_text(strip=True) for x in (fore, last) if x))
    return {
        "id": get("id"),
        "title": get("title"),
        "authors": authors,
        "license": get("license"),
        "created": get("created"),
        "categories": get("categories"),
        "abstract": get("abstract"),
    }


# --------------------------------------------------------------------------- HTML to segments


def _push(segs: list[Segment], text: str) -> None:
    text = re.sub(r"\s+", " ", text)
    if segs and segs[-1][0] == "t":
        if segs[-1][1].endswith(" "):
            text = text.lstrip()
        segs[-1][1] += text
    elif text:
        segs.append(["t", text])


def _segments(node: Tag, segs: list[Segment] | None = None) -> list[Segment]:
    segs = [] if segs is None else segs
    for ch in node.children:
        if isinstance(ch, NavigableString):
            if type(ch) is NavigableString:
                _push(segs, str(ch))
            continue
        if not isinstance(ch, Tag):
            continue
        cls = set(ch.get("class") or [])
        if cls & _SKIP or ch.name in ("script", "style", "svg", "button"):
            continue
        if ch.name == "math":
            tex = str(ch.get("alttext") or "").strip()
            if tex:
                segs.append(["m", tex, to_text(tex)])
            continue
        if ch.name == "table" and cls & {"ltx_equation", "ltx_equationgroup", "ltx_eqn_table"}:
            _push(segs, " ")
            for eq in ch.find_all("math"):
                tex = str(eq.get("alttext") or "").strip()
                if tex:
                    segs.append(["m", tex, to_text(tex)])
                    _push(segs, " ")
            continue
        if "ltx_tabular" in cls:
            continue
        if ch.name in ("sup", "sub") and re.fullmatch(r"[-−+]?\d{1,2}", ch.get_text(strip=True)):
            _push(segs, {"sup": "^", "sub": "_"}[ch.name] + ch.get_text(strip=True))
            continue
        _segments(ch, segs)
        if ch.name in ("p", "li", "div"):
            _push(segs, " ")
    return segs


def _join_numbers(segs: list[Segment]) -> list[Segment]:
    """Trim the ends, and drop the gap in `<math>1.246</math> (28)`."""
    segs = [s for s in segs if s[-1]]
    if segs and segs[0][0] == "t":
        segs[0][1] = segs[0][1].lstrip()
    if segs and segs[-1][0] == "t":
        segs[-1][1] = segs[-1][1].rstrip()
    return [s for s in segs if s[-1]]


def _split(segs: list[Segment], limit: int = MAX_WORDS) -> list[list[Segment]]:
    """Cut a long paragraph at sentence ends into pieces of roughly `limit` words."""
    text = seg_text(segs)
    if len(text.split()) <= limit * 1.3:
        return [segs]
    cuts, words, last = [], 0, 0
    for a, b in sentence_spans(text):
        n = len(text[a:b].split())
        if words and words + n > limit:
            cuts.append(a)
            words = 0
        words += n
        last = b
    del last
    pieces: list[list[Segment]] = [[]]
    pos = 0
    pending = list(cuts)
    for s in segs:
        body = s[-1]
        if s[0] == "m":
            while pending and pending[0] <= pos:
                pending.pop(0)
                pieces.append([])
            pieces[-1].append(s)
            pos += len(body)
            continue
        start = 0
        while pending and pending[0] < pos + len(body):
            k = pending.pop(0) - pos
            if body[start:k]:
                pieces[-1].append(["t", body[start:k]])
            pieces.append([])
            start = k
        if body[start:]:
            pieces[-1].append(["t", body[start:]])
        pos += len(body)
    return [p for p in (_join_numbers(p) for p in pieces) if p]


# --------------------------------------------------------------------------- tables


def _grid(table: Tag) -> list[list[list[Segment]]]:
    """Expand rowspan and colspan so every row has one cell per column."""
    rows: list[list[list[Segment] | None]] = []
    spill: dict[tuple[int, int], list[Segment]] = {}
    trs = [tr for tr in table.find_all("tr") if tr.find_parent("table") is table]
    for r, tr in enumerate(trs):
        row: list[list[Segment] | None] = []
        c = 0
        for td in tr.find_all(["td", "th"], recursive=False):
            while (r, c) in spill:
                row.append(spill[r, c])
                c += 1
            cell = _join_numbers(_segments(td))
            cs, rs = (int(str(td.get(k) or 1)) if str(td.get(k) or 1).isdigit() else 1 for k in ("colspan", "rowspan"))
            for dc in range(cs):
                row.append(cell)
                for dr in range(1, rs):
                    spill[r + dr, c + dc] = cell
            c += cs
        while (r, c) in spill:
            row.append(spill[r, c])
            c += 1
        if any(cell and seg_text(cell).strip() for cell in row):
            rows.append(row)
    width = max((len(r) for r in rows), default=0)
    return [[cell or [] for cell in r] + [[] for _ in range(width - len(r))] for r in rows]


def _numeric(cell: str) -> bool:
    return bool(re.match(r"^[-−–+(~≈<>]*\s*\d", cell)) and not re.search(r"[A-Za-z]{4,}", cell)


def _header_rows(grid: list[list[list[Segment]]]) -> int:
    for i, row in enumerate(grid):
        cells = [seg_text(c).strip() for c in row[1:]]
        filled = [c for c in cells if c]
        if filled and sum(map(_numeric, filled)) >= max(1, len(filled) / 3):
            return i
    return min(1, len(grid))


def _clip(segs: list[Segment], limit: int) -> list[Segment]:
    """A caption, cut at a segment edge if it is long. The full caption stays on the page it came from."""
    out: list[Segment] = []
    size = 0
    for s in segs:
        if size + len(s[-1]) > limit and s[0] == "t":
            out.append(["t", s[1][: max(0, limit - size)].rsplit(" ", 1)[0] + " ..."])
            break
        out.append(list(s))
        size += len(s[-1])
    return out


def _table_passages(
    grid: list[list[list[Segment]]], caption: list[Segment], pid: str, base: dict[str, Any], budget: int = 1300
) -> list[Passage]:
    """One passage per block of rows. Every cell repeats its column header, so units survive retrieval."""
    nh = _header_rows(grid)
    width = len(grid[0]) if grid else 0
    heads = []
    for c in range(width):
        parts: list[str] = []
        for r in range(nh):
            t = seg_text(grid[r][c]).strip()
            if t and t not in parts:
                parts.append(t)
        heads.append(" ".join(parts))
    body = grid[nh:] or grid
    head_len = sum(len(h) + 2 for h in heads)
    blocks: list[list[list[list[Segment]]]] = [[]]
    size = 0
    for row in body:
        n = head_len + sum(len(seg_text(c)) + 2 for c in row)
        if blocks[-1] and size + n > budget:
            blocks.append([])
            size = 0
        blocks[-1].append(row)
        size += n
    out: list[Passage] = []
    for n, block in enumerate(blocks):
        segs = _clip(caption, 420)
        _push(segs, " ")
        spans: list[tuple[int, int]] = [(0, 0)] * nh
        for row in block:
            start = len(seg_text(segs))
            for c, cell in enumerate(row):
                if not cell or not seg_text(cell).strip():
                    continue
                if heads[c]:
                    _push(segs, f"{heads[c]}: ")
                segs.extend(list(s) for s in cell)
                _push(segs, "; ")
            if segs[-1][0] == "t":
                segs[-1][1] = segs[-1][1].rstrip("; ")
            _push(segs, ". ")
            spans.append((start, len(seg_text(segs)) - 1))
        out.append(
            Passage(
                id=pid + (f"~{n + 1}" if len(blocks) > 1 else ""),
                kind="table",
                segs=segs,
                grid=grid[:nh] + block,
                row_spans=spans,
                **base,
            )
        )
    return out


# --------------------------------------------------------------------------- documents


def parse_html(html: str | bytes, paper: Paper) -> list[Passage]:
    soup = BeautifulSoup(html, "lxml")
    doc = soup.find(class_="ltx_document") or soup.body
    if not isinstance(doc, Tag):
        raise ValueError(f"{paper.id}: no document body")
    out: list[Passage] = []

    def section_of(el: Tag) -> tuple[str, str]:
        for up in el.parents:
            cls = set(up.get("class") or [])
            if cls & _SECTIONS and up.get("id"):
                title = up.find(class_="ltx_title", recursive=False)
                name = seg_text(_join_numbers(_segments(title))) if isinstance(title, Tag) else ""
                return str(up["id"]), name
        return "body", ""

    abstract = doc.find(class_="ltx_abstract")
    if isinstance(abstract, Tag):
        for t in abstract.find_all(class_="ltx_title"):
            t.decompose()
        for i, piece in enumerate(_split(_join_numbers(_segments(abstract)))):
            out.append(
                Passage(
                    f"{paper.id}:abstract" + (f"~{i + 1}" if i else ""),
                    paper.id,
                    "abstract",
                    "Abstract",
                    "abstract",
                    piece,
                )
            )
        abstract.decompose()
    elif paper.abstract:  # some HTML versions lose it, so take the one from the metadata
        parts = re.split(r"\$([^$]+)\$", paper.abstract)
        segs: list[Segment] = [["m", t, to_text(t)] if i % 2 else ["t", t] for i, t in enumerate(parts)]
        pieces = _split(_join_numbers(segs))
        for i, piece in enumerate(pieces):
            out.append(
                Passage(
                    f"{paper.id}:abstract" + (f"~{i + 1}" if i else ""),
                    paper.id,
                    "abstract",
                    "Abstract",
                    "abstract",
                    piece,
                )
            )

    seen: set[str] = set()
    for el in doc.find_all(["div", "figure"]):
        cls = set(el.get("class") or [])
        if el.find_parent(class_="ltx_bibliography") or el.find_parent(class_="ltx_authors"):
            continue
        anchor = str(el.get("id") or "")
        if not anchor or anchor in seen:
            continue
        sec, title = section_of(el)
        base: dict[str, Any] = {"paper": paper.id, "section": sec, "section_title": title}
        if "ltx_para" in cls:
            if el.find_parent(class_="ltx_para") or el.find_parent("figure"):
                continue
            seen.add(anchor)
            segs = _join_numbers(_segments(el))
            if len(seg_text(segs)) < 25:
                continue
            pieces = _split(segs)
            for i, piece in enumerate(pieces):
                out.append(
                    Passage(
                        f"{paper.id}:{anchor}" + (f"~{i + 1}" if len(pieces) > 1 else ""),
                        kind="text",
                        segs=piece,
                        **base,
                    )
                )
        elif el.name == "figure" and cls & {"ltx_table", "ltx_figure"}:
            if el.find_parent("figure"):
                continue
            seen.add(anchor)
            cap = el.find("figcaption")
            caption = _join_numbers(_segments(cap)) if isinstance(cap, Tag) else []
            tables = [t for t in el.find_all(class_="ltx_tabular") if not t.find_parent(class_="ltx_tabular")]
            grids = [g for g in (_grid(t) for t in tables if t.name == "table") if len(g) > 1]
            if grids:
                for j, g in enumerate(grids):
                    out += _table_passages(g, caption, f"{paper.id}:{anchor}" + (f"~t{j + 1}" if j else ""), base)
            elif len(seg_text(caption)) > 40:
                out.append(Passage(f"{paper.id}:{anchor}", kind="caption", segs=caption, **base))
    for i, p in enumerate(out):
        p.order = i
    return out


def fetch_paper(arxiv_id: str, http: httpx.Client) -> tuple[Paper, list[Passage]]:
    meta = fetch_metadata(arxiv_id, http)
    if not OPEN.search(meta["license"]):
        raise PermissionError(f"{arxiv_id} is not CC BY or CC0: {meta['license'] or 'no licence stated'}")
    r = http.get(f"https://arxiv.org/html/{arxiv_id}")
    r.raise_for_status()
    m = re.search(rf"{re.escape(arxiv_id)}(v\d+)", r.text)
    version = m.group(1) if m else ""
    title = to_text(meta["title"]) if "\\" in meta["title"] else meta["title"].replace("$", "")
    paper = Paper(
        arxiv_id,
        version,
        title,
        meta["authors"],
        meta["license"],
        f"https://arxiv.org/html/{arxiv_id}{version}",
        meta["created"],
        meta["abstract"],
    )
    return paper, parse_html(r.content, paper)


def save(paper: Paper, passages: list[Passage], folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{paper.id.replace('/', '_')}.json"
    path.write_text(
        json.dumps(
            {"paper": paper.__dict__, "passages": [p.to_json() for p in passages]},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
    )
    return path


def load(path: Path) -> tuple[Paper, list[Passage]]:
    d = json.loads(path.read_text())
    return Paper(**d["paper"]), [Passage.from_json(p) for p in d["passages"]]


def discover(set_spec: str, since: str, http: httpx.Client) -> list[dict[str, Any]]:
    """List every openly licensed record in an arXiv set. Follows resumption tokens politely."""
    params: dict[str, str] = {"verb": "ListRecords", "set": set_spec, "metadataPrefix": "arXiv", "from": since}
    out: list[dict[str, Any]] = []
    while True:
        r = http.get(OAI, params=params)
        if r.status_code == 503:
            time.sleep(int(r.headers.get("retry-after", "20")))
            continue
        r.raise_for_status()
        soup = BeautifulSoup(r.content, "xml")
        out += [rec for m in soup.find_all("arXiv") if OPEN.search((rec := record(m))["license"])]
        token = soup.find("resumptionToken")
        if not token or not token.get_text(strip=True):
            return out
        params = {"verb": "ListRecords", "resumptionToken": token.get_text(strip=True)}
        time.sleep(3)
