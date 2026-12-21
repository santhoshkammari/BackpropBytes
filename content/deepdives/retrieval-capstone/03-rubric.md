# 03. Rubric

100 points, scored by a reviewer who can open your repo and rerun it. Each line says what earns the points and what a failing answer looks like. A working script with a wrong table scores badly; a beautiful write-up with no interval does not score at all on the retrieval rows.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Points per area: data and privacy 15, retrieval 20, vector index 10, ranking and recommendation 10, answers 20, exploration 5, trust 10, report and reproduction 10.">
<text class="h" x="20" y="18">Where the 100 points live</text>
<text class="s" x="20" y="48">Data &amp; privacy</text>
<rect class="bxa" x="200" y="36" width="180" height="16" rx="3"/>
<text class="s" x="388" y="49">15</text>
<text class="s" x="20" y="80">Retrieval</text>
<rect class="bxa" x="200" y="68" width="240" height="16" rx="3"/>
<text class="s" x="448" y="81">20</text>
<text class="s" x="20" y="112">Vector index</text>
<rect class="bxa" x="200" y="100" width="120" height="16" rx="3"/>
<text class="s" x="328" y="113">10</text>
<text class="s" x="20" y="144">Ranking &amp; recsys</text>
<rect class="bxa" x="200" y="132" width="120" height="16" rx="3"/>
<text class="s" x="328" y="145">10</text>
<text class="s" x="20" y="176">Answers</text>
<rect class="bxa" x="200" y="164" width="240" height="16" rx="3"/>
<text class="s" x="448" y="177">20</text>
<text class="s" x="20" y="208">Exploration</text>
<rect class="bxa" x="200" y="196" width="60" height="16" rx="3"/>
<text class="s" x="268" y="209">5</text>
<text class="s" x="20" y="240">Trust</text>
<rect class="bxa" x="200" y="228" width="120" height="16" rx="3"/>
<text class="s" x="328" y="241">10</text>
<text class="s" x="20" y="272">Report &amp; repro</text>
<rect class="bxa" x="200" y="260" width="120" height="16" rx="3"/>
<text class="s" x="328" y="273">10</text>
</svg>
<figcaption>Half the points are in retrieval and answers, because that is where a plausible-looking wrong system is easiest to build. The trust row is small but it can veto the rest (see the automatic fails).</figcaption>
</figure>

## A. Data and privacy (15)

| Points | What earns them | What a failing answer looks like |
| -: | - | - |
| 5 | The audit table covers every planted defect with a count and a note | "Cleaned the data"; no counts |
| 4 | PII is redacted before chunking, and a check shows the raw email, card and SSN are absent from the index and the outputs | Redaction only in the final answer, so the index still holds the email |
| 4 | Near-duplicates are resolved, newest wins, and the merge report names the pairs | All 37 articles kept, or the old copy kept because it came first |
| 2 | No silent drops: every rejected row has a reason and a count | A `try/except: pass` in the reader |

## B. Retrieval (20)

| Points | What earns them | What a failing answer looks like |
| -: | - | - |
| 6 | Three retrievers on the same chunks and the same queries | One retriever, called "the baseline" |
| 6 | recall@5, MRR and nDCG@5, with a paired bootstrap interval for the differences | Means only, no interval |
| 4 | Slices by segment and by query type | One aggregate number hiding a group that always fails |
| 4 | A written verdict that includes where the gap is not significant | "Hybrid is better" with an interval that crosses zero |

## C. Vector index (10)

| Points | What earns them | What a failing answer looks like |
| -: | - | - |
| 4 | IVF works and recall is measured against exact search | "It returned results" without checking them |
| 3 | The `nprobe` sweep and the int8 codes are both shown | Only the best setting |
| 3 | A metadata filter with a test, and a production recommendation | A filter that silently falls back to the unfiltered list |

## D. Ranking and recommendation (10)

| Points | What earns them | What a failing answer looks like |
| -: | - | - |
| 4 | The pairwise ranker is trained on `dev` only and its test score is compared with the retriever | Training on the queries you report |
| 3 | The recommender is evaluated leave-one-out with the held-out item excluded from training | The held-out click is in the training matrix (the score is a lie) |
| 3 | A popularity baseline and a verdict: did the complexity pay? | ALS alone, no baseline |

## E. Answers (20)

| Points | What earns them | What a failing answer looks like |
| -: | - | - |
| 5 | Every non-refused answer cites exactly one article | An answer with no source, or five sources |
| 5 | Abstention is calibrated on `dev`, the threshold is written down before `test` | A threshold picked after seeing the test misses |
| 5 | A grounding guard that counts its own fallbacks | A generator that invents a number and ships it |
| 5 | Three generator families compared on accuracy, citation, refusal and something beyond accuracy | One generator, judged by eye |

## F. Exploration (5)

| Points | What earns them | What a failing answer looks like |
| -: | - | - |
| 3 | A bandit replay with regret for Thompson sampling and epsilon-greedy, plus a fixed policy | "I used a bandit" with no curve |
| 2 | The caveat (offline rewards) and what a real experiment would need | Treating simulated regret as an online result |

## G. Trust (10)

| Points | What earns them | What a failing answer looks like |
| -: | - | - |
| 4 | Per-segment retrieval or answer metrics, one gap explained, one mitigation tried and re-measured | "The model is fair" with no slice |
| 3 | An explanation for one answer: which features moved the ranking | A black-box rank |
| 3 | PII proof, plus one sentence on what the click log reveals about users | Ignoring that clicks are behavioural data |

## H. Report, tests, reproduction (10)

| Points | What earns them | What a failing answer looks like |
| -: | - | - |
| 4 | The report opens with the decision and answers the five questions in the brief | A notebook dump |
| 3 | At least one meaningful test per module (8 or more) | Tests that only assert imports |
| 3 | A fresh-folder rerun reproduces the metrics (latency excluded, and said so) | Numbers that cannot be regenerated |

## Automatic fails and deductions

These are applied after the points, and they can take a project from "looks great" to "not yet":

- **Hardcoded metric** (-20): a number in the report that no script computes.
- **Tuned on test** (-15): any threshold, feature or model chosen by looking at the test split.
- **Leakage in the recommender or ranker** (-10 each): a held-out or gold label used as an input.
- **Hand-edited data** (-10): the JSONL or CSV changed instead of the reader.
- **Uncited answer** (-5 each, up to -15): a non-refused answer without a source.
- **No reproduction** (-10): the run cannot be repeated from the README.

## What the score means

- **90-100: ship it with a boundary.** The system is honest about what it cannot do, and the numbers have intervals.
- **75-89: solid, one weak leg.** Usually the index or the recommender is thin, or the report has no decision.
- **60-74: it works, but a number is unverified.** No interval, or no baseline, or the guard is only described.
- **40-59: a demo.** The pipeline runs; the evidence for trusting it is missing.
- **Below 40: not yet.** Start with M1 and M2 again; everything downstream depends on them.

The reference in [04. The reference solution](04-reference-solution.html) is one answer that would score high, and it still has weak spots: a small corpus, a linear encoder, and a bandit that does not beat epsilon-greedy. Naming those is part of the grade.
