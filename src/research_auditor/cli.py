"""Command line: ask, check, compare, serve, export, mcp."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .gates import check_numbers
from .quantities import parse, tension

STATUS = {
    "plan": "splitting the question",
    "retrieve": "searching",
    "grade": "grading passages",
    "rewrite": "rewriting the search",
    "draft": "drafting",
    "verify": "checking claims",
    "repair": "sending failed claims back",
    "cover": "checking that the question is answered",
    "look_again": "looking for what is missing",
}


def _ask(args: argparse.Namespace) -> int:
    from .models.llm import LLMError
    from .pipeline import build, load_scorers, load_store

    store = load_store(Path(args.corpus), models=not args.no_models)
    target = None
    if args.mcp:
        from mcp import StdioServerParameters

        target = StdioServerParameters(command=sys.executable, args=["-m", "research_auditor", "mcp", "--corpus", args.corpus])
    agent = build(store, mcp=target, scorers={} if args.no_models else load_scorers())
    state: dict = {}
    try:
        for node, update in agent.stream(args.question):
            state.update(update)
            if node in STATUS:
                print(f"  {STATUS[node]} ...", file=sys.stderr)
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = state["answer"]
    if args.json:
        print(json.dumps(out | {"trace": state["trace"]}, ensure_ascii=False, indent=1))
        return 0
    if out["status"] == "refused":
        errors = [e["error"] for e in state["trace"] if "error" in e]
        print("No verified answer." if not errors else f"The model call failed: {errors[0]}")
        print(f"Missing: {out['missing']}")
    for c in out["claims"]:
        print(f"{'✓' if out['status'] == 'answered' else '·'} {c['text']}  [{', '.join(c['cites'])}]")
    for a in out["agreement"]:
        print(f"= {a['a']} and {a['b']} are {a['sigma']}σ apart ({a['quantity']}, assuming independent errors)")
    for c in out["removed"]:
        print(f"✗ removed: {c['text']}  ({'; '.join(c['problems'])})")
    return 0


def _check(args: argparse.Namespace) -> int:
    source = Path(args.source[1:]).read_text() if args.source.startswith("@") else args.source
    results = check_numbers(args.claim, source)
    for r in results:
        print(f"{'✓' if r.ok else '✗'} {r.reason or r.match.explain()}")
    if not results:
        print("no numbers in the claim")
    return 0 if all(r.ok for r in results) else 1


def _compare(args: argparse.Namespace) -> int:
    a, b = parse(args.a), parse(args.b)
    if len(a) != 1 or len(b) != 1:
        print("give exactly one number with its uncertainty on each side", file=sys.stderr)
        return 2
    try:
        print(tension(a[0], b[0]))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


def _mcp(args: argparse.Namespace) -> int:
    from .pipeline import load_store
    from .tools import build_server

    build_server(load_store(Path(args.corpus), models=not args.no_models)).run(transport="stdio")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server import create_app

    print(f"open http://{args.host}:{args.port}", file=sys.stderr)
    uvicorn.run(create_app(live=args.live), host=args.host, port=args.port, log_level="warning")
    return 0


def _export(args: argparse.Namespace) -> int:
    import shutil

    from .server import RUNS, VIEWER

    out = Path(args.folder)
    if out.exists() and any(out.iterdir()):
        print(f"error: {out} is not empty", file=sys.stderr)
        return 2
    shutil.copytree(VIEWER, out, dirs_exist_ok=True)
    (out / "data").mkdir()
    shutil.copy(RUNS, out / "data/runs.json")
    page = out / "index.html"
    page.write_text(page.read_text().replace('<html lang="en">', '<html lang="en" data-static>'))
    print(f"wrote {out}, ready for any static host")
    return 0


def main(argv: list[str] | None = None) -> int:
    from .pipeline import CORPUS

    ap = argparse.ArgumentParser(prog="research-auditor", description="Ask papers questions and check every claim.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ask", help="answer a question from the papers")
    p.add_argument("question")
    p.add_argument("--json", action="store_true", help="print the full record, trace included")
    p.add_argument("--mcp", action="store_true", help="reach the papers through an MCP server in another process")
    p.set_defaults(fn=_ask)

    p = sub.add_parser("check", help="check the numbers in a sentence against a source text. Needs no model")
    p.add_argument("claim")
    p.add_argument("source", help="the text, or @file")
    p.set_defaults(fn=_check)

    p = sub.add_parser("compare", help="how many sigma apart two results are")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(fn=_compare)

    p = sub.add_parser("serve", help="open the viewer with the recorded benchmark runs")
    p.add_argument("--live", action="store_true", help="also answer new questions with the configured model")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(fn=_serve)

    p = sub.add_parser("export", help="write the viewer and the recorded runs as a static site")
    p.add_argument("folder")
    p.set_defaults(fn=_export)

    p = sub.add_parser("mcp", help="run the MCP server on stdin and stdout")
    p.set_defaults(fn=_mcp)

    for name in ("ask", "mcp"):
        s = sub.choices[name]
        s.add_argument("--corpus", default=str(CORPUS))
        s.add_argument("--no-models", action="store_true", help="skip the encoder downloads and search by keyword only")

    args = ap.parse_args(argv)
    return args.fn(args)
