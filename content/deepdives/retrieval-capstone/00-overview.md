# Capstone 11: The Evidence Desk

You are the ML engineer at a support-software company. The help center has a few dozen articles, half a year of tickets, and a click log from the old search box. Product wants an assistant that answers customer questions from those articles, and legal wants it to stop making things up.

Your job is the whole desk: retrieve the right article, rank it, answer with a citation or refuse, and prove each of those claims with a number. Then say where the system is still weak.

This is the Part 11 capstone: one project that uses most of the part, from lexical and dense retrieval through vector indexes, RAG, recommender systems, a bandit, generative evaluation and the trust questions that decide whether it can ship.

## The brief

Customers write in with a problem: a double charge, a sync that hangs, a login loop, an export with broken accents. The help center has an article for each, but the old search box is bad and the articles are messy: old copies, stale fixes, PII pasted into examples, and two titles for the same problem.

You build one command-line tool, `desk`, that does two things:

1. `desk ask "why was i billed twice after upgrading"` returns an answer with the article it came from, or refuses and says to escalate.
2. `desk report` writes every number below into `outputs/report.md`.

The report has to answer five questions:

1. **Which retriever?** Lexical, dense or hybrid: which finds the right article, on which queries, with what interval?
2. **When is approximate search good enough?** Recall versus latency as you probe more lists, with and without int8 codes.
3. **Does learning to rank beat the retriever, and does a recommender beat popularity?** Both with a held-out evaluation.
4. **Can the answer be trusted?** Is it grounded in the citation, does it refuse when the answer is not there, and how do three generator families compare?
5. **Who pays for the mistakes?** Per-segment retrieval and answering, one privacy check, one explanation.

The deliverable ends with a decision: `SHIP THE ANSWER DESK`, `SHIP RETRIEVAL ONLY`, or `KEEP SEARCHING`, and the evidence for it.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Five question boxes inside one dashed trust frame: retrieval quality, index cost, ranking and recommendation, answer grounding, and fairness plus privacy. The frame says measure first.">
<text class="h" x="20" y="18">Five questions, wrapped in one trust frame</text>
<rect class="bx dash" x="12" y="28" width="456" height="208" rx="8"/>
<text class="s m" x="24" y="48">check first: every number comes from a rerun, every drop is counted</text>
<rect class="bxa" x="30" y="60" width="204" height="66" rx="6"/>
<text class="h" x="42" y="84">1. Which retriever?</text>
<text class="s m" x="42" y="104">recall@5, MRR, nDCG</text>
<text class="s m" x="42" y="118">with a paired interval</text>
<rect class="bxa" x="246" y="60" width="204" height="66" rx="6"/>
<text class="h" x="258" y="84">2. When is ANN enough?</text>
<text class="s m" x="258" y="104">recall against latency,</text>
<text class="s m" x="258" y="118">nprobe and int8</text>
<rect class="bxa" x="30" y="140" width="204" height="66" rx="6"/>
<text class="h" x="42" y="164">3. Learned ranking?</text>
<text class="s m" x="42" y="184">reranker vs retriever,</text>
<text class="s m" x="42" y="198">ALS vs popularity</text>
<rect class="bxa" x="246" y="140" width="204" height="66" rx="6"/>
<text class="h" x="258" y="164">4. Trust the answer?</text>
<text class="s m" x="258" y="184">grounded, cites, refuses,</text>
<text class="s m" x="258" y="198">three generators compared</text>
<rect class="bxw" x="30" y="214" width="420" height="16" rx="4"/>
<text class="s" x="240" y="226" text-anchor="middle">5. Who pays? per-segment metrics · PII never indexed · one explanation</text>
</svg>
<figcaption>The questions are nested: a grounding score means nothing if the retriever never found the article, and a fairness gap means nothing if the pipeline silently drops one group's rows.</figcaption>
</figure>

## The shape of the work

<figure class="dg">
<svg viewBox="0 0 480 440" role="img" aria-label="Pipeline: messy articles and tickets are audited, redacted, deduplicated and chunked; chunks feed BM25, LSA and an IVF index; retrieval feeds a reranker and the answerer, which cites or refuses; clicks feed the recommender and the bandit; everything is scored in one report.">
<defs><marker id="c11a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="50" y="16" width="380" height="38" rx="6"/>
<text class="s mono" x="240" y="40" text-anchor="middle">articles.jsonl · tickets.jsonl · clicks.csv · eval_queries.jsonl</text>
<path class="ln" d="M240,54 V78" marker-end="url(#c11a)"/>
<rect class="bx" x="100" y="80" width="280" height="38" rx="6"/>
<text class="s" x="240" y="104" text-anchor="middle">audit · redact PII · dedupe · chunk</text>
<path class="ln" d="M240,118 V142" marker-end="url(#c11a)"/>
<rect class="bx" x="100" y="144" width="280" height="38" rx="6"/>
<text class="s" x="240" y="168" text-anchor="middle">index: BM25 · LSA vectors · IVF</text>
<path class="ln" d="M240,182 V206" marker-end="url(#c11a)"/>
<rect class="bx" x="100" y="208" width="280" height="38" rx="6"/>
<text class="s" x="240" y="232" text-anchor="middle">retrieve → fuse → rerank</text>
<path class="ln" d="M240,246 V270" marker-end="url(#c11a)"/>
<rect class="bxo" x="100" y="272" width="280" height="38" rx="6"/>
<text class="s" x="240" y="296" text-anchor="middle">answer with citation, or refuse</text>
<path class="ln" d="M240,310 V334" marker-end="url(#c11a)"/>
<rect class="bx" x="100" y="336" width="280" height="38" rx="6"/>
<text class="s" x="240" y="360" text-anchor="middle">score: recall · nDCG · faithfulness · slices</text>
<path class="ln" d="M240,374 V398" marker-end="url(#c11a)"/>
<rect class="bxa" x="100" y="400" width="280" height="34" rx="6"/>
<text class="s" x="240" y="422" text-anchor="middle">one report, one decision</text>
</svg>
<figcaption>One pipeline with three exits: the retrieval numbers, the answer numbers and the trust numbers all land in the same report, so a good answer cannot hide a bad retriever.</figcaption>
</figure>

Every stage is a place where Part 11 shows up:

| Part 11 section | Where it shows up in this project |
| - | - |
| Search & Retrieval: Lexical → Dense → Hybrid | BM25, LSA dense vectors, reciprocal-rank fusion, recall@k / MRR / nDCG |
| Vector Indexes & Databases | IVF with a probe dial, int8 scalar codes, metadata filters, recall-versus-latency |
| Question Answering & RAG | Chunking, sentence selection, citations, abstention, grounded generation |
| Ranking & Recommender Systems | Pairwise learning to rank; ALS on implicit clicks versus a popularity baseline |
| Reinforcement Learning, Simulation & Embodied AI | Thompson sampling and epsilon-greedy over retrievers in a replay simulation, with regret |
| Generative Model Families & Their Evaluation | Extractive, template and bigram generators; accuracy, distinct-n, guard fallbacks |
| Diffusion → Flow Matching & Generative Applications | Stretch track: a tiny denoiser over query embeddings, judged by precision and recall of the generated set |
| Trustworthy ML: Fairness, Privacy, Explainability | Per-segment slices, PII redaction with a proof the index is clean, feature attributions |
| Applied Domains | Entity resolution of duplicate articles, a document graph, anomaly triage of broken tickets |

## How to use this guide

1. **Get the data.** Run `starter/make_corpus.py` (see [01. The dataset and the starter](01-dataset-and-starter.html)). It is seeded: everyone gets the same files.
2. **Build it in milestones.** [02. Milestones](02-milestones.html) cuts the project into nine steps, each with a done-check. Do not move on with a wrong table.
3. **Grade yourself.** [03. Rubric](03-rubric.html) has 100 points, what a failing answer looks like, and where partial credit stops being honest.
4. **Compare only at the end.** [04. The reference solution](04-reference-solution.html) walks through one complete answer, including the places where its own numbers are unflattering.

## What you need

Python 3.10 or newer, and `numpy` (the solution uses only that; `pytest` for the tests). No GPU, no API key, no vector database server: the index is 60 lines of NumPy. A downloaded sentence-encoder is optional; the reference uses LSA so the project runs offline.

Expect about 14 to 16 hours, or four evenings.

## Ground rules

- Every number in your report comes from a script you can rerun. No hand-edited notebook cells.
- Every row you drop is counted with a reason. "I cleaned the data" is not a sentence; "7 near-duplicate articles merged, 32 PII spans redacted" is.
- The evaluation set is for grading, not for tuning. Tune the abstention threshold on `dev`, then look at `test` once.
- If you use a pretrained encoder, say which one and compare it against the offline baseline. A stronger model is not a better argument unless the numbers move.
