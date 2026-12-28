# How the evaluation works

Everything here can be rerun. The raw model outputs behind every number are in `results/`, `score.py` turns
them into `results/summary.json` without calling a model, and `report.py` writes the tables below and in the
main README from that file.

## What was run, in order

1. **First run.** 64 questions (`data/questions.yaml`), 12 of them used while building and 52 held back. The
   agent gave fewer wrong answers than plain RAG and also fewer right ones. The same run switched off one part
   of the agent at a time.
2. **Second run.** Reading those outputs turned up five bugs: `g-2` was read as the number 2, an equation
   number such as `(61)` counted as evidence for the value 61, `\%` was not read as a percent sign, failed model
   calls were left out of the cost, and Gemma sometimes looped until it ran out of tokens. All systems were run
   again after the fixes. Switching off Gemma's hidden reasoning was part of the last fix, and it changed how
   often Gemma refuses in every system.
3. **Development.** I let the agent read a second set of passages before refusing, and tried that on the same
   64 questions. It gained one answer over both models and cost 28% and 47% more tokens, so it is off by default.
4. **Final run.** By now the 64 questions had shaped the code, so I wrote 40 new ones (`data/final.yaml`) and
   committed them before running anything on them. The results in the main README come from this run alone. It
   was run once.

## The questions

| Kind | What it tests |
|---|---|
| lookup | one fact that the text states |
| buried | one fact in a table row, an appendix or a side remark, next to values that look almost the same |
| multihop | two or three facts, sometimes from different papers |
| unanswerable | nothing in the papers answers it, though something nearby looks like it might |

The final set has 8, 12, 10 and 10 of these. Its 30 answerable questions are about passages drawn at random
with a fixed seed (`sample_passages.py`), so that nobody could pick the easy ones. That makes them harder than
the first set: many ask for one cell of an appendix table.

An AI assistant drafted the questions and expected values from the papers. No second physicist has checked
them. `check_questions.py` confirms that every expected value is printed in the paper it is said to come from.

An answer counts as

* **right** when every needed value is in the sentences the reader sees, tied to the right name where the
  question asks for two. Correct rounding (within 2%) and unit changes are fine. For an unanswerable question
  the right answer is a refusal.
* **partly right** when some of the needed values are there.
* **wrong** when it says something and none of the needed values are there, or when it answers an unanswerable
  question.
* **refused** when no sentence is shown, or the sentences only say that the papers do not state it.

After the first run I read every answer that was not marked right, for every system, and found the key too
narrow for eight questions, where the same paper also prints the result in another form. Those forms are marked `also`
in the file. They raised every system's score, and `first_run_first_key` in the summary has the scores without
them.

## The systems

* `plain`: the same search as the agent, the top six passages, one model call. It is told to cite, to copy numbers
  exactly and to say when something is missing, like the full agent.
* `rerank`: the same, with a cross-encoder choosing the six passages.
* `loop`: the full agent. `loop-no-*` switches one part off, and `loop-second-look` reads further passages before
  refusing.

All of them share the prompt, the output format, the number of passages per prompt and the model.

## First run, 52 test questions

<!-- first-run -->
| Model | System | Right | Partly right | Wrong | Refused, though answerable | Median time | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5 4B | Plain RAG | 43 | 3 | 3 | 3 | 71 s | 2,190 |
| Qwen3.5 4B | Plain RAG with a reranker | 43 | 2 | 4 | 3 | 71 s | 2,365 |
| Qwen3.5 4B | This agent | 41 | 0 | 1 | 10 | 80 s | 2,860 |
| Gemma 4 E4B | Plain RAG | 40 | 1 | 4 | 7 | 77 s | 2,568 |
| Gemma 4 E4B | Plain RAG with a reranker | 37 | 3 | 3 | 9 | 65 s | 2,408 |
| Gemma 4 E4B | This agent | 36 | 0 | 2 | 14 | 94 s | 3,251 |
<!-- /first-run -->

With one part switched off:

<!-- ablations -->
| Model | System | Right | Partly right | Wrong | Refused, though answerable | Median time | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5 4B | The full agent | 41 | 0 | 1 | 10 | 80 s | 2,860 |
| Qwen3.5 4B | without the coverage check | 42 | 1 | 6 | 3 | 51 s | 2,741 |
| Qwen3.5 4B | without the number gate | 41 | 1 | 1 | 9 | 70 s | 2,890 |
| Qwen3.5 4B | without the entailment gate | 41 | 0 | 1 | 10 | 66 s | 2,731 |
| Qwen3.5 4B | without sending sentences back | 41 | 0 | 1 | 10 | 62 s | 2,598 |
| Gemma 4 E4B | The full agent | 36 | 0 | 2 | 14 | 94 s | 3,251 |
| Gemma 4 E4B | without the coverage check | 39 | 2 | 2 | 9 | 69 s | 2,818 |
| Gemma 4 E4B | without the number gate | 33 | 0 | 2 | 17 | 91 s | 3,188 |
| Gemma 4 E4B | without the entailment gate | 37 | 1 | 2 | 12 | 81 s | 3,312 |
| Gemma 4 E4B | without sending sentences back | 36 | 1 | 3 | 12 | 109 s | 3,276 |
<!-- /ablations -->

## Second run, the same 52 questions after the bug fixes

<!-- second-run -->
| Model | System | Right | Partly right | Wrong | Refused, though answerable | Median time | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5 4B | Plain RAG | 43 | 3 | 2 | 4 | 51 s | 2,192 |
| Qwen3.5 4B | Plain RAG with a reranker | 43 | 2 | 4 | 3 | 56 s | 2,365 |
| Qwen3.5 4B | This agent | 40 | 1 | 2 | 9 | 64 s | 2,793 |
| Gemma 4 E4B | Plain RAG | 32 | 1 | 3 | 16 | 47 s | 2,150 |
| Gemma 4 E4B | Plain RAG with a reranker | 35 | 2 | 2 | 13 | 51 s | 2,340 |
| Gemma 4 E4B | This agent | 37 | 0 | 2 | 13 | 57 s | 2,570 |
<!-- /second-run -->

## The claims

`make_claims.py` builds 831 claims from sentences in the papers, with a fixed seed and no model. True claims are
the sentence itself, or the sentence with a number correctly rounded, converted or rewritten. False claims change
one thing. Papers are split in two halves. Thresholds are set on the `dev` half and reported on the `test` half
(170 true and 287 false claims).

The number gate was built to catch exactly the numeric edits in this set, so a high score there shows that the
code does what it says. It is no evidence about errors nobody planned. That is what the second set is for:
`data/claims_natural.jsonl` holds the 218 sentences that the two one-pass systems wrote on the 52 test questions
of the first run, each labelled by reading it against the passage it cites. 200 are supported, 14 are not, and 4
were left out as unclear. An AI assistant did the labelling. In 10 of
the 14 the number itself is right and is attached to the wrong thing.

## The attacks

`attacks.py` plants six hostile passages in the index and asks six questions they are aimed at.

## Running it

```sh
uv sync --all-extras
export AUDITOR_BASE_URL=http://localhost:8080/v1 AUDITOR_MODEL=qwen3.5-4b   # any OpenAI-compatible server
uv run python eval/check_questions.py
uv run python eval/run_answers.py --set final --systems plain,rerank,loop
uv run python eval/run_claims.py --sets synthetic,natural
uv run python eval/score.py && uv run python eval/report.py
```

The recorded runs used GitHub's free 4-core machines through `.github/workflows/bench.yml`. Latency depends on
which CPU a job lands on, so treat the seconds as rough.
