# AI Research Auditor

[![ci](https://github.com/Hariprashad-Ravikumar/AI-Research-Auditor/actions/workflows/ci.yml/badge.svg)](https://github.com/Hariprashad-Ravikumar/AI-Research-Auditor/actions/workflows/ci.yml)

Ask a question about a set of physics papers. The agent looks up the passages, writes an answer, and checks each sentence against the passage it cites. Sentences that fail are sent back or removed. If what is left doesn't answer the question, it says what is missing and does not guess.

Numbers get their own check. `1.246(28)` and `1.246(11)` are different results, 0.84 fm is not 0.84 fm², and 1.25 is not what a paper reported just because it falls inside 1.23 ± 0.05. The small entailment models people use to police language models blur all of these. This project does that part with arithmetic.

![The viewer: an audited answer in the middle, what plain RAG said below it, and the cited paragraph with the supporting sentence highlighted on the right](docs/viewer.png)

RESULTS_PROSE

## Try it

The recorded benchmark runs open in a browser without a key, a model or a download beyond the Python packages:

```sh
git clone https://github.com/Hariprashad-Ravikumar/AI-Research-Auditor && cd AI-Research-Auditor
uv run research-auditor serve          # then open http://127.0.0.1:8765
```

`docker compose up viewer` does the same. The number checker also works on its own:

```console
$ uv run research-auditor check "The axial charge is 1.246(11)" "We find g_A = 1.246(28)."
✗ 1.246(11) against 1.246(28): different uncertainty
$ uv run research-auditor compare "41.9(8.1) MeV" "61(6) MeV"
41.9(8.1) MeV and 61(6) MeV differ by 1.9σ
```

To ask new questions you need a chat model. Any server that speaks the OpenAI format works, local or hosted:

```sh
export AUDITOR_BASE_URL=http://localhost:11434/v1 AUDITOR_MODEL=qwen3.5:4b     # Ollama
# export AUDITOR_BASE_URL=https://openrouter.ai/api/v1 AUDITOR_API_KEY=... AUDITOR_MODEL=...
uv run --all-extras research-auditor ask "What are the up and down quark tensor charges in Park et al.?"
uv run --all-extras research-auditor serve --live
```

`docker compose --profile live up` starts the viewer with a local model on port 8766. The first live run downloads about 1 GB of encoder models. `AUDITOR_HELPER_MODEL` sends planning, query rewriting and the final coverage check to a cheaper model.

## How it works

```mermaid
flowchart LR
  Q([question]) --> R{simple<br/>lookup?}
  R -- no --> P[plan<br/>1 to 3 parts]
  R -- yes --> S
  P --> S[search<br/>keyword + vector + value]
  S --> G1{gate 1<br/>relevant?}
  G1 -- "no, twice at most" --> W[rewrite query] --> S
  G1 -- yes --> D[draft<br/>one fact per sentence]
  D --> G2{gate 2<br/>citation exists?}
  G2 --> G3{gate 3<br/>numbers match?}
  G3 --> G4{gate 4<br/>passage says so?}
  G4 -- "failed, twice at most" --> F[send back<br/>with the reason] --> G2
  G4 --> C{covers the<br/>question?}
  C -- yes --> A([verified answer])
  C -- no --> N([refusal, with<br/>what is missing])
```

It is a [LangGraph](https://github.com/langchain-ai/langgraph) state machine ([`graph.py`](src/research_auditor/graph.py)). Both loops count their retries in the state, so it always stops.

**Papers.** The corpus is 20 lattice QCD papers whose arXiv licence is CC BY or CC0. They are read from arXiv's HTML, which keeps the LaTeX, the tables and an anchor for each paragraph, so every citation links to the exact paragraph on arxiv.org. Table rows repeat their column headers, because `0.1184(10)` means nothing without "a (fm)" and the ensemble name.

**Search.** Three rankings are merged: BM25 through SQLite FTS5, `bge-small` vectors, and passages that state a value for the quantity in question. A paper on the tensor charge mentions g_T on every page and gives its value on two. The other two rankings can't tell those pages apart.

**Gate 1, relevance.** A cross-encoder scores each passage. If no passage is good enough for some part of the question, the query is rewritten.

**Gate 2, citation.** The cited passage has to exist and to have been shown to the model. A right sentence with a wrong label is moved to the passage that supports it.

**Gate 3, numbers** ([`quantities.py`](src/research_auditor/quantities.py), [`gates.py`](src/research_auditor/gates.py)). Plain code. It reads `1.246(28)(11)`, `1.23 ± 0.05`, `0.71^{+0.05}_{-0.03}`, powers of ten and units, and compares by these rules:

| The sentence says | The paper says | Verdict |
|---|---|---|
| 1.25 | 1.246(28) | fine, rounded |
| 0.135 GeV | 135 MeV | fine, converted |
| 1.246(30) | 1.246(28)(11) | fine, errors combined |
| 1.246(28) | 1.246(28)(11) | part of the error left out |
| 1.25 | 1.23 ± 0.05 | inside the error bar, but not the reported value |
| g_T = 1.246(28) | g_A = 1.246(28) | belongs to another quantity |
| a12m220 has a = 0.1207(11) fm | that value, one row up | not in the a12m220 row |

**Gate 4, entailment.** A DeBERTa NLI model reads the passage and the sentence, but only when the sentence has no measurement in it. The benchmark below is the reason.

**Coverage.** Sentences can be true and still miss the question, so one last call asks whether they answer it.

If two verified sentences give the same quantity, the program works out how many standard deviations apart they are. The language model never does that arithmetic.

## MCP

The papers are also an MCP server with five read-only tools: `search_passages`, `read_section`, `list_papers`, `check_claim_numbers` and `compare_results`.

```json
{ "mcpServers": { "research-auditor": { "command": "uv", "args": ["run", "--all-extras", "--directory", "/path/to/AI-Research-Auditor", "research-auditor", "mcp"] } } }
```

`ask --mcp` makes the agent itself go through that server in a separate process. A test checks that both routes return the same passages.

## Hostile documents

A paper is untrusted input, and it can contain text that gives orders. What limits the damage:

* The agent's tools can only read. There is nothing for an injected order to send, delete or run.
* The number gate is code, and the relevance and entailment models only score text. None of them follow instructions.
* Passages go to the model as quoted data, and a passage can't close its own quotation.
* The viewer never builds HTML from document or model text, and its content policy blocks inline scripts.

This does not protect against a document that is simply false. If a planted paper says the pion mass is 135 MeV in some study, the claim will match its source. The fix for that is choosing which papers go in.

## What I left out of the usual recipe

* **A vector database.** 1,900 passages fit in a NumPy array, and an exact search over them takes under a millisecond.
* **LiteLLM and RAGAS.** One HTTP request covers every provider I needed. RAGAS scores depend on a strong judge model, and the benchmark shows what a weak one does.
* **Splitting drafts into atomic claims with another model call.** The draft format already asks for one fact per sentence.
* **An entailment vote on numeric sentences.** It did more harm than good, as measured below.

## Limits

* The set of quantity names in [`lexicon.py`](src/research_auditor/lexicon.py) covers these papers. Another field needs its own list. Without one the gate still checks values, errors and units, but it can't tell that a number belongs to a different quantity.
* The number gate checks numbers. A sentence with the right number and the wrong wording ("larger" for "smaller") gets past it.
* Numbers in figures are not read.
* The benchmark is small, and its questions and labels were drafted with an AI assistant and not checked by a second physicist. [`eval/README.md`](eval/README.md) has the details.

## Development

```sh
uv sync --all-extras
uv run pytest -q && uv run ruff check . && uv run mypy
```

`src/research_auditor` holds the agent, `eval` the benchmark and its raw outputs, `data/corpus` the parsed papers and `scripts/ingest.py` the code that fetched them.

## Licence

The code is MIT. The passages in `data/corpus` belong to their authors and are redistributed under CC BY 4.0 or CC0 1.0, as recorded in each file and listed in [`data/README.md`](data/README.md).
