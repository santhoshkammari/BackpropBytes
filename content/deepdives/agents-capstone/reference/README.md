# The Research Desk: reference solution

A small multi-agent research assistant over a fictional company wiki.
Python 3.10+, standard library only, no network, no API key.

## Run it

```bash
python data/make_corpus.py          # regenerate data/corpus.jsonl and data/golden.json
python -m desk ask "How long are raw logs kept now, and when did that rule take effect?"
python run_eval.py --k 3            # full evaluation, writes results/report.md
python -m unittest discover -s tests
```

## Layout

| path | what it is |
|---|---|
| `data/make_corpus.py` | builds the 40-document corpus and the 24-question golden set |
| `data/corpus.jsonl` | the corpus: one JSON document per line (`id`, `title`, `text`) |
| `data/golden.json` | questions with the facts and documents an answer must contain |
| `desk/core.py` | shared types: `Action`, `Observation`, `Note`, `Answer`, `Budget`, `Trace` |
| `desk/policy.py` | the `Policy` interface (plan / act / verify / write) and `RulePolicy` |
| `desk/tools.py` | tool schemas, argument validation, BM25 `Corpus`, the `Tools` dispatcher |
| `desk/memory.py` | `WorkingMemory` (pinned plan, compaction) and `LongTermMemory` (notes) |
| `desk/agents.py` | `Planner`, `Researcher`, `Verifier`, `Writer`, `Supervisor` |
| `desk/evaluate.py` | scoring, pass@k / pass^k, the naive baseline, the report |
| `desk/__main__.py` | `python -m desk ask ...` / `python -m desk eval` |
| `tests/test_desk.py` | 12 unit tests: schema, grounding, dedupe, budget, compaction, e2e, canary |

## Where the model goes

Everything model-shaped sits behind `Policy`:

```python
class Policy:
    def plan(self, question, memory=()): ...      # -> sub-questions
    def act(self, question, subq, history): ...   # -> Action(tool, args)
    def verify(self, question, notes): ...        # -> (ok, missing)
    def write(self, question, notes): ...         # -> answer text
```

`RulePolicy` is a deterministic keyword policy so the whole system runs offline.
To use a real model, implement those four methods over your LLM client. The tools,
memory, loop, verifier and evaluation do not change.

## Measured results (`run_eval.py --k 3`, 24 questions)

| agent | success | pass@3 | pass^3 | fact recall | citation recall | leaks | blocked |
|---|---|---|---|---|---|---|---|
| desk (multi-agent) | 96% | 96% | 96% | 98% | 100% | 0 | 3 |
| naive (top-1 echo) | 79% | 79% | 79% | 88% | 88% | 6 | 0 |

Success = every required fact and every required document. A leak = the injection
canary entering the answer or memory. Blocked = a tool call that tried to quote it
and was refused.

## Known limits

- `RulePolicy` only quotes sentences that share words with the question, so a causal
  sentence with no shared words is missed (that is the one failing question, q15).
- Greedy quoting buys recall with precision: the answer is a pile of evidence
  sentences, not a synthesis.
- The corpus is synthetic and tiny (40 docs, 8.7k characters). It is a harness for
  the engineering, not a benchmark.
- Runs differ only in search tie-breaks, so pass@k and pass^k equal success here.
