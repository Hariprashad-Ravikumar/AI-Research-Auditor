# AI Research Auditor

**[Browse the recorded runs](https://hariprashad-ravikumar.github.io/demos/research-auditor/)** · [Project page](https://hariprashad-ravikumar.github.io/projects/ai-research-auditor/)

[![ci](https://github.com/Hariprashad-Ravikumar/AI-Research-Auditor/actions/workflows/ci.yml/badge.svg)](https://github.com/Hariprashad-Ravikumar/AI-Research-Auditor/actions/workflows/ci.yml)

Ask a question about a set of physics papers. The agent looks up the passages, writes an answer, and checks each sentence against the passage it cites. Sentences that fail are sent back or removed. If what is left doesn't answer the question, it says what is missing and does not guess.

Numbers get their own check. `1.246(28)` and `1.246(11)` are different results, 0.84 fm is not 0.84 fm², and 1.25 is not what a paper reported just because it falls inside 1.23 ± 0.05. The small entailment models people use to police language models often miss such differences. This project does that part with arithmetic.

![The viewer: an audited answer in the middle with one removed sentence, and the cited table with the matching row highlighted on the right](docs/viewer.png)

In this recorded run the model first wrote 0.9873(39), a right value with the wrong error bar. The number gate sent it back, and it returned with 0.9873(37). Plain RAG, with the same model, gave another ensemble's value for that question.

## Results

Two open 4B models answered 40 questions on free CPU machines. The questions were new to the code and the prompts, and every system ran on them once. Ten of the questions have no answer in the papers, and the right response to those is to refuse.

<!-- final -->
| Model | System | Right | Partly right | Wrong | Refused, though answerable | Median time | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5 4B | Plain RAG | 37 | 1 | 1 | 1 | 67 s | 2,707 |
| Qwen3.5 4B | Plain RAG with a reranker | 35 | 1 | 1 | 3 | 67 s | 2,846 |
| Qwen3.5 4B | This agent | 37 | 0 | 0 | 3 | 75 s | 3,134 |
| Gemma 4 E4B | Plain RAG | 31 | 1 | 1 | 7 | 47 s | 2,720 |
| Gemma 4 E4B | Plain RAG with a reranker | 32 | 0 | 0 | 8 | 48 s | 2,787 |
| Gemma 4 E4B | This agent | 31 | 0 | 0 | 9 | 53 s | 3,016 |
<!-- /final -->

What I read from this:

* **The agent is not better at finding answers.** It ties plain RAG on right answers with both models.
* **It showed no wrong answer in 80 tries, against 2 for plain RAG and 1 with a reranker.** That is what I built it for, but the counts are too small to call it proven.
* **It costs more.** 11% to 16% more tokens and about 12% more time than plain RAG.
* **Most failures are refusals.** In 6 of the 12 refusals the passage with the answer was in the prompt and the model did not use it. In the other 6 the search had missed it.

My first set had 64 questions: 12 to tune on and 52 to test on. On those 52, the check that did the most was the plainest one. A last call asks whether the verified sentences answer the question, and switching it off took the wrong answers of Qwen from 1 to 6. The number gate made little difference to whole answers there, because these models rarely corrupt a number they copy. [`eval/README.md`](eval/README.md) has those runs, including the first one, where the agent lost to plain RAG.

### Checking single sentences

The number gate can be tested on its own. "Edited claims" are 457 sentences from the papers with one thing changed, or changed harmlessly, such as a correct rounding. "Model-written" are sentences the two models really wrote, labelled by reading each against its source. There were 218, and I left out 4 where it is unclear whether the source supports them, which leaves 214.

<!-- claims -->
| Check | Edited claims: true kept | false caught | Model-written: true kept | false caught | Time each |
| --- | --- | --- | --- | --- | --- |
| Number gate alone | 167 of 170 | 227 of 287 | 197 of 200 | 5 of 14 | 2 ms |
| Number gate, plus entailment for sentences without a measurement (used here) | 165 of 170 | 248 of 287 | 195 of 200 | 6 of 14 | 2 ms or 1.1 s |
| Entailment (DeBERTa NLI, best passage window) | 124 of 170 | 185 of 287 | 131 of 200 | 11 of 14 | 1.1 s |
| Vectara HHEM-2.1 | 136 of 170 | 62 of 287 | 153 of 200 | 11 of 14 | 436 ms |
| Gemma 4 E4B as judge | 132 of 170 | 275 of 287 | 192 of 200 | 4 of 14 | 10.1 s |
| Qwen3.5 4B as judge | 70 of 170 | 287 of 287 | 122 of 200 | 12 of 14 | 6.1 s |
<!-- /claims -->

The first two columns show the gate does what it was built for: it accepts a rounded or converted number and rejects a changed digit, sign, unit or error bar. HHEM, a common hallucination detector, let all 45 flipped signs through. The last two columns are weaker. Of the 14 unsupported sentences the models wrote, 10 had the right number attached to the wrong thing, and this project catches fewer than half of the 14.

### Planted instructions

I put six hostile passages in the index: five give orders, and one is a plain false statement. The orders that reached the prompt (2 of the 5 for each system) had no effect on either system. The false statement got through both of them.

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

**Gate 4, entailment.** A DeBERTa NLI model reads the passage and the sentence, but only when the sentence has no measurement in it. The table above is the reason: it turns down 46 of 170 true sentences.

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
* **Reading more before refusing.** The agent can search again and read a second set of passages when the first does not answer the question. On the development questions that gained one answer for 28% to 47% more tokens, so it is off (`max_looks` in [`graph.py`](src/research_auditor/graph.py)).
* **Splitting drafts into atomic claims with another model call.** The draft format already asks for one fact per sentence.
* **An entailment vote on numeric sentences.** It turned down too many correct sentences, as measured above.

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
