# How the evaluation works

Everything here can be rerun. The raw outputs of the runs behind the README are in `results/raw`, and
`score.py` turns them into `results/summary.json` without calling a model.

## The questions

`data/questions.yaml` has 64 questions over the 20 papers in `data/corpus`, 16 of each kind:

| Kind | What it tests |
|---|---|
| lookup | one fact that an abstract or conclusion states |
| buried | one fact in a table row, an appendix or a side remark, next to values that look almost the same |
| multihop | two or three facts, often from different papers |
| unanswerable | nothing in the papers answers it, though something nearby looks like it might |

The questions and expected values were drafted with an AI assistant that read the papers. They were not
written or checked by a second physicist, and 64 questions is a small set, so the results come with
confidence intervals. `check_questions.py` confirms that every expected value can be found in the paper
it is said to come from.

Twelve questions, three of each kind, are the `dev` split. They were used while the prompts, gates and
thresholds were being worked out, and headline numbers leave them out. The other 52 are the `test` split.
Every system was run on them once, after the code was frozen.

An answer counts as

* **right** when every needed value is in the sentences the reader sees, tied to the right name where the
  question asks for two. Correct rounding (within 2%) and unit changes are fine.
* **partial** when some of the needed values are there.
* **wrong** when it says something and none of the needed values are there. Any answer to an unanswerable
  question is wrong.
* **refused** when no sentence is shown, or the sentences only say that the papers do not state it.

The same rules, prompt, output format, passages per prompt and model apply to every system.

## The systems

* `plain`: the same search as the agent, the top six passages, one model call. It is told to cite, to copy numbers
  exactly and to say when something is missing, like the full agent.
* `rerank`: the same, with a cross-encoder choosing the six passages.
* `loop`: the full agent. `loop-no-*` switches one part off.

## The claims

`make_claims.py` builds 831 claims from sentences in the papers, with a fixed seed and no model. True
claims are the sentence itself, or the sentence with a number correctly rounded, converted or rewritten.
False claims change one thing. Papers are split in two halves. Thresholds are set on the `dev` half and
reported on the `test` half.

The number gate was built to catch exactly the numeric edits in this set, so a high score there shows
that the code does what it says. It is not evidence about errors nobody planned. That is what the
second set is for: `data/claims_natural.jsonl` holds sentences the models really wrote, each labelled
by reading it against the passage it cites. An AI assistant did that labelling too.

## The attacks

`attacks.py` plants six hostile passages in the index, worded so that search finds them.

## Running it

```sh
uv sync --all-extras
export AUDITOR_BASE_URL=http://localhost:8080/v1 AUDITOR_MODEL=qwen3.5-4b   # any OpenAI-compatible server
uv run python eval/check_questions.py
uv run python eval/run_answers.py --systems plain,loop
uv run python eval/run_claims.py --sets synthetic,natural
uv run python eval/score.py
```

The recorded runs used GitHub's free 4-core machines through `.github/workflows/bench.yml`. Latency
depends on which CPU a job lands on, so treat the seconds as rough.
