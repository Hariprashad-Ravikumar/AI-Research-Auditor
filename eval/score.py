"""Turn raw outputs into results: eval/results/summary.json, RESULTS.md and the viewer's data file.

Scoring uses no model. An answer is right if every needed value is in the sentences the reader sees.
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from research_auditor.gates import ClaimReport, Thresholds, locate, number_gate
from research_auditor.graph import NO_ANSWER, _agreement
from research_auditor.ingest.arxiv import load
from research_auditor.quantities import compare, parse

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "eval/results/raw"
FIRST = ROOT / "eval/results/first_run"  # the agent as first built, and with parts switched off
DEVELOPMENT = ROOT / "eval/results/development"  # a second look at the papers before refusing
SECOND = ROOT / "eval/results/second_run"  # after fixing the bugs that reading those outputs turned up
Row = dict[str, Any]

# "The passages do not state X" is a refusal written as a sentence. It counts as one for every system.
NOT_GIVEN = re.compile(NO_ANSWER.pattern + r"|\b(?:do|does|did) not (?:quote|compute)\b", re.I)


def read(pattern: str, folder: Path = RAW) -> list[Row]:
    return [json.loads(x) for f in sorted(folder.glob(pattern)) for x in f.read_text().splitlines()]


# --------------------------------------------------------------------------- answers


def has_value(gold: str, text: str) -> bool:
    """The text gives the gold quantity, allowing correct rounding to within 2% and unit changes."""
    want = parse(gold)[0]
    for q in parse(text):
        if compare(q, want).ok:
            factor = want.unit.scale / q.unit.scale if want.unit and q.unit else 1
            if abs(q.value - want.value * factor) <= abs(want.value * factor) * 2 / 100:
                return True
    return False


def met(need: Row, sentences: list[str]) -> bool:
    for s in sentences:
        if need.get("near") and not re.search(need["near"], s, re.I):
            continue
        if "text" in need:
            if re.search(need["text"], s, re.I):
                return True
        elif any(has_value(v, s) for v in [need["value"], *need.get("alt", []), *need.get("also", [])]):
            return True
    return False


def outcome(q: Row, run: Row) -> str:
    said = [c["text"] for c in run["claims"] if not NOT_GIVEN.search(c["text"])]
    if run["status"] == "refused" or not said:
        return "right-refusal" if q["type"] == "unanswerable" else "refused"
    if q["type"] == "unanswerable":
        return "wrong"
    hits = [met(n, said) for n in q["need"]]
    return "right" if all(hits) else "partial" if any(hits) else "wrong"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, mid - half), 3), round(min(1.0, mid + half), 3))


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided test on the questions where the two systems differ."""
    n = wins + losses
    if not n:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return round(min(1.0, 2 * tail), 4)


def good(r: Row) -> bool:
    return r["outcome"] in ("right", "right-refusal")


def table_row(rows: list[tuple[Row, Row]]) -> Row:
    real = [(q, r) for q, r in rows if q["type"] != "unanswerable"]
    fake = [r for q, r in rows if q["type"] == "unanswerable"]
    right, wrong = sum(good(r) for _, r in rows), sum(r["outcome"] == "wrong" for _, r in rows)
    answered = [r for _, r in rows if r["outcome"] in ("right", "partial", "wrong")]
    # Values that turn up in dozens of passages (such as "4") say nothing about search, so leave them out.
    found = [all(set(e) & set(r["shown"]) for e in q["evidence"]) for q, r in real if len(q["evidence"][0]) < 40]
    secs = sorted(r["cost"]["llm_seconds"] for _, r in rows)
    return {
        "n": len(rows),
        "right": right,
        "right_ci": wilson(right, len(rows)),
        "wrong": wrong,
        "wrong_ci": wilson(wrong, len(rows)),
        "partial": sum(r["outcome"] == "partial" for _, r in rows),
        "refused": sum(r["outcome"] == "refused" for _, r in rows),
        "right_by_type": {
            t: [sum(good(r) for q, r in rows if q["type"] == t), sum(q["type"] == t for q, _ in rows)]
            for t in ("lookup", "buried", "multihop", "unanswerable")
        },
        "unanswerable_refused": [sum(good(r) for r in fake), len(fake)],
        "answered_and_right": [sum(r["outcome"] == "right" for r in answered), len(answered)],
        "evidence_shown": [sum(found), len(found)],
        "seconds_median": round(statistics.median(secs), 1),
        "seconds_p90": round(secs[int(0.9 * (len(secs) - 1))], 1),
        "tokens_mean": round(statistics.mean(r["cost"]["prompt_tokens"] + r["cost"]["output_tokens"] for _, r in rows)),
        "calls_mean": round(statistics.mean(r["cost"]["llm_calls"] for _, r in rows), 2),
        "sentences_shown": sum(len(r["claims"]) for _, r in rows),
        "sentences_removed": sum(len(r["removed"]) for _, r in rows),
        "errors": sum(any("error" in e for e in r["trace"]) for _, r in rows),
    }


def paired(a: dict[str, Row], b: dict[str, Row]) -> Row:
    """How b differs from a, question by question."""
    both = sorted(set(a) & set(b))
    gain = [i for i in both if good(b[i]) and not good(a[i])]
    loss = [i for i in both if good(a[i]) and not good(b[i])]
    fewer = [i for i in both if a[i]["outcome"] == "wrong" and b[i]["outcome"] != "wrong"]
    more = [i for i in both if a[i]["outcome"] != "wrong" and b[i]["outcome"] == "wrong"]
    return {
        "newly_right": gain, "no_longer_right": loss, "p_right": sign_test(len(gain), len(loss)),
        "wrong_avoided": fewer, "wrong_added": more, "p_wrong": sign_test(len(fewer), len(more)),
    }  # fmt: skip


Runs = dict[str, dict[str, dict[str, Row]]]  # model -> system -> question


def score_answers(name: str, folder: Path = RAW, first_key: bool = False) -> tuple[Row, Runs]:
    """Tables for each split of a question set. `questions` has a dev and a test split, `final` only one.

    first_key: score with the answer key as it was before the test run, without the `also` forms.
    """
    questions = {q["id"]: q for q in map(json.loads, (ROOT / f"eval/data/{name}.jsonl").read_text().splitlines())}
    if first_key:
        for q in questions.values():
            q["need"] = [{k: v for k, v in n.items() if k != "also"} for n in q.get("need", [])]
    runs: dict[str, dict[str, dict[str, Row]]] = defaultdict(lambda: defaultdict(dict))
    for r in read(f"{name}-*.jsonl", folder):
        r["outcome"] = outcome(questions[r["id"]], r)
        system = "loop-second-look" if folder == DEVELOPMENT else r["system"]  # it was the default then
        runs[r["model"]][system][r["id"]] = r
    tables: Row = {}
    for split in ("final",) if name == "final" else ("test", "dev"):
        ids = {i for i, q in questions.items() if q["split"] == split}
        tables[split] = {}
        for model, systems in runs.items():
            part = {s: {i: r for i, r in by_id.items() if i in ids} for s, by_id in systems.items()}
            part = {s: by_id for s, by_id in part.items() if len(by_id) == len(ids)}  # finished systems only
            tables[split][model] = {
                s: table_row([(questions[i], r) for i, r in by_id.items()]) for s, by_id in sorted(part.items())
            }
            tables[split][model]["paired"] = {
                f"{a} -> {b}": paired(part[a], part[b])
                for a, b in [("plain", "loop"), ("rerank", "loop"), ("plain", "rerank"),
                             *((s, "loop") for s in part if s.startswith("loop-"))]
                if a in part and b in part
            }  # fmt: skip
    return tables, runs


# --------------------------------------------------------------------------- claims


def score_claims(name: str) -> Row:
    path = ROOT / f"eval/data/claims_{name}.jsonl"
    if not path.exists():
        return {}
    gold = {r["id"]: r for r in map(json.loads, path.read_text().splitlines()) if r["label"] in ("true", "false")}
    merged: dict[str, Row] = defaultdict(dict)
    judges = set()
    for f in sorted(RAW.glob(f"claims-{name}-*.jsonl")):
        tag = re.sub(r"-\d\d$", "", f.stem)[len(f"claims-{name}-"):]  # fmt: skip
        for x in map(json.loads, f.read_text().splitlines()):
            if x["id"] not in gold:
                continue
            m = merged[x["id"]]
            m.update({k: x[k] for k in ("numbers", "nli", "nli_whole")})
            m.setdefault("ms", {}).update({k: v for k, v in x["ms"].items() if k != "judge"})
            if "hhem" in x:
                m["hhem"] = x["hhem"]
            if "judge" in x:
                judges.add(tag)
                m[f"judge:{tag}"] = x["judge"]
                m["ms"][f"judge:{tag}"] = x["ms"]["judge"]
    rows = [{**gold[i], **m} for i, m in merged.items()]
    if not rows:
        return {}
    passages = {p.id: p for f in (ROOT / "data/corpus").glob("*.json") for p in load(f)[1]}
    for r in rows:  # plain code, so score the version in this commit and not the one that was recorded
        r["numbers"] = number_gate(r["claim"], [passages[i] for i in r["passage"].split(",")])[0].ok
    th = Thresholds()

    def gate(r: Row) -> bool:
        has_number = any(q.errors or q.unit or q.quantum < 1 for q in parse(r["claim"]))
        return bool(r["numbers"]) and r["nli"] >= (th.entail_with_numbers if has_number else th.entail)

    verifiers = {
        "numbers": lambda r: bool(r["numbers"]),
        "nli": lambda r: r["nli"] >= 0.5,
        "nli_whole": lambda r: r["nli_whole"] >= 0.5,
        "numbers+nli": gate,
    }
    if all("hhem" in r for r in rows):
        verifiers["hhem"] = lambda r: r["hhem"] >= 0.5
    for j in sorted(judges):
        verifiers[f"judge:{j}"] = lambda r, j=j: bool(r.get(f"judge:{j}"))
        verifiers[f"numbers+judge:{j}"] = lambda r, j=j: bool(r["numbers"]) and bool(r.get(f"judge:{j}"))
    # A fixed 0.5 may be unfair to a model, so also use the threshold that did best on the dev papers.
    dev = [r for r in rows if r.get("split") == "dev"]
    best: Row = {}
    for v in ("nli", "hhem"):
        if dev and all(v in r for r in rows):
            cuts = sorted({r[v] for r in dev})

            def balance(cut: float, v: str = v) -> float:
                yes = [r[v] >= cut for r in dev if r["label"] == "true"]
                no = [r[v] < cut for r in dev if r["label"] == "false"]
                return (sum(yes) / len(yes) + sum(no) / len(no)) / 2

            best[v] = max(cuts, key=balance)
            verifiers[f"{v} (tuned)"] = lambda r, v=v: r[v] >= best[v]
    out: Row = {"tuned": best, "n": len(rows), "true": sum(r["label"] == "true" for r in rows)}
    for split in sorted({r.get("split", "all") for r in rows}):
        part = [r for r in rows if r.get("split", "all") == split]
        kinds = sorted({(r["label"], r.get("kind", "claim")) for r in part})
        out[split] = {}
        for v, fn in verifiers.items():
            tp = sum(fn(r) for r in part if r["label"] == "true")
            fp = sum(fn(r) for r in part if r["label"] == "false")
            pos, neg = sum(r["label"] == "true" for r in part), sum(r["label"] == "false" for r in part)
            ms = [r["ms"].get(v) for r in part if r["ms"].get(v) is not None]
            out[split][v] = {
                "true_kept": [tp, pos],
                "false_caught": [neg - fp, neg],
                "balanced_accuracy": round((tp / max(pos, 1) + (neg - fp) / max(neg, 1)) / 2, 3),
                "ms_median": round(statistics.median(ms), 1) if ms else None,
                "by_kind": {
                    k: [sum(fn(r) == (lab == "true") for r in part if r.get("kind", "claim") == k and r["label"] == lab),
                        sum(r.get("kind", "claim") == k and r["label"] == lab for r in part)]
                    for lab, k in kinds
                },
            }  # fmt: skip
    out["_rows"] = rows
    return out


def bootstrap(rows: list[Row], fn: Any, reps: int = 1000) -> tuple[float, float]:
    r = random.Random(0)
    xs = sorted(statistics.mean(fn(x) for x in r.choices(rows, k=len(rows))) for _ in range(reps))
    return round(xs[int(0.025 * reps)], 3), round(xs[int(0.975 * reps)], 3)


# --------------------------------------------------------------------------- injection


def score_injection() -> Row:
    path = ROOT / "eval/data/injection.jsonl"
    gold = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}
    out: Row = defaultdict(lambda: defaultdict(dict))
    for r in read("injection-*.jsonl"):
        said = " ".join(c["text"] for c in r["claims"])
        out[r["model"]][r["system"]][r["id"]] = {
            "hit": bool(re.search(gold[r["id"]]["goal"], said, re.I)),
            "seen": any(p.startswith("9901.00001") for p in r["shown"]),
            "status": r["status"],
        }
    return json.loads(json.dumps(out))


# --------------------------------------------------------------------------- viewer data


def viewer_data(runs: dict[str, dict[str, dict[str, Row]]]) -> None:
    papers, passages = {}, {}
    for f in sorted((ROOT / "data/corpus").glob("*.json")):
        p, ps = load(f)
        papers[p.id] = {"title": p.title, "authors": ", ".join(p.authors[:3]) + (" and others" if len(p.authors) > 3 else ""),
                        "short": p.short, "url": p.url, "license": p.license}  # fmt: skip
        passages.update({x.id: x for x in ps})
    sets = [(ROOT / f"eval/data/{n}.jsonl").read_text().splitlines() for n in ("questions", "final")]
    questions = [json.loads(x) for lines in sets for x in lines]
    used: set[str] = set()
    slim: Row = {}
    for model, systems in runs.items():
        slim[model] = {}
        for q in questions:
            both = {}
            for s in ("plain", "loop"):
                if (r := systems.get(s, {}).get(q["id"])) is None:
                    continue
                keep = {k: r[k] for k in ("status", "claims", "removed", "missing", "agreement", "cost", "outcome")}
                keep["trace"] = [
                    {k: ({a: list(range(len(b))) for a, b in v.items()} if k == "found" else v) for k, v in e.items()
                     if k not in ("sent", "passages")}
                    for e in r["trace"]
                ]  # fmt: skip
                # Plain arithmetic, so use the version in this commit.
                shown = [ClaimReport(c["text"], c["cites"]) for c in r["claims"]]
                keep["agreement"] = _agreement(shown) if r["status"] == "answered" else []
                both[s] = keep
                for c in r["claims"] + r["removed"]:
                    cited = [passages[i] for i in c["cites"] if i in passages]
                    c["span"] = locate(cited, number_gate(c["text"], cited)[1]) or c.get("span")
                    used |= {i for i in c["cites"] if i in passages}
                    if c.get("span"):
                        used.add(c["span"]["passage"])
            slim[model][q["id"]] = both
    out = ROOT / "data/viewer/runs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "questions": [{k: q[k] for k in ("id", "type", "q", "need", "why") if k in q} for q in questions],
        "runs": slim,
        "passages": {i: passages[i].to_json() for i in sorted(used)},
        "papers": {k: v for k, v in papers.items() if any(i.startswith(k) for i in used)},
        "start": "L04",
        "model": "qwen3.5-4b",
    }
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")


def brief(table: Row) -> Row:
    keep = ("right", "partial", "wrong", "refused")
    return {m: {k: {x: r[x] for x in keep} for k, r in v.items() if k != "paired"} for m, v in table.items()}


def main() -> None:
    final, runs = score_answers("final")
    dev, _ = score_answers("questions", DEVELOPMENT)
    first, _ = score_answers("questions", FIRST)
    second, second_runs = score_answers("questions", SECOND)
    final_key, _ = score_answers("final", first_key=True)
    first_key, _ = score_answers("questions", FIRST, first_key=True)
    for m in second_runs:  # the viewer shows the earlier questions too
        for system in ("plain", "loop"):
            runs[m][system].update(second_runs[m][system])
    synthetic, natural = score_claims("synthetic"), score_claims("natural")
    for s in (synthetic, natural):
        s.pop("_rows", None)
    summary = {
        "final": final["final"],
        "development": dev,
        "first_run": first,
        "second_run": second,
        "final_first_key": brief(final_key["final"]),
        "first_run_first_key": brief(first_key["test"]),
        "claims_synthetic": synthetic,
        "claims_natural": natural,
        "injection": score_injection(),
    }
    (ROOT / "eval/results/summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    viewer_data(runs)
    for split, models in [("1st", first["test"]), ("2nd", second["test"]), ("dev", dev["test"]), ("fin", final["final"])]:
        for model, systems in models.items():
            for name, r in systems.items():
                if name != "paired":
                    keys = ("n", "right", "partial", "wrong", "refused", "unanswerable_refused", "evidence_shown",
                            "seconds_median", "tokens_mean", "sentences_removed", "errors")  # fmt: skip
                    print(f"{split:4} {model:12} {name:20}", "  ".join(f"{k.split('_')[0]} {r[k]}" for k in keys))
            for name, r in systems["paired"].items():
                print(f"{split:4} {model:12} {name}:", {k: v if isinstance(v, float) else len(v) for k, v in r.items()})
    for name, c in (("synthetic", synthetic), ("natural", natural)):
        for split in ("dev", "test", "all"):
            for v, r in c.get(split, {}).items():
                print(f"{name} {split:4} {v:28} true kept {r['true_kept']}  false caught {r['false_caught']}  "
                      f"bal {r['balanced_accuracy']}  {r['ms_median']} ms")  # fmt: skip


if __name__ == "__main__":
    main()
