# 351 — Code generation

**Part:** 09 Large Language Models > Building With LLMs — Prompting, Structured Output, Context & RAG
**Status:** done
**Started:** 2026-12-20
**Method:** Primary papers + official model cards and docs → cross-check each number → notes → report

## What this covers

Code generation is a language-model task with an unusual property: the output can be *executed*. That gives training and evaluation a hard signal that prose does not have (does it compile? do the tests pass?) and it splits the product into three different jobs: completing a line at the cursor, generating a function from a description, and repairing code that failed. This note covers those three shapes, fill-in-the-middle (FIM) training, data quality and deduplication, the main model families, how the field evaluates code models, what a Copilot-style product actually does, and how whole-repository context and agent loops extend all of it.

---

## 1. Fundamentals: code is text with an execution oracle

- Code is a formal language: a small vocabulary, strict grammar, and long-range dependencies such as a variable defined 200 lines earlier. A model that writes fluent English can still produce code that does not compile.
- **Correctness is functional, not textual.** HumanEval scores a completion by running it against unit tests, not by comparing it to the reference solution (HumanEval harness: https://github.com/openai/human-eval). SWE-bench goes further: a patch is accepted only if the repository's own tests pass after applying it (SWE-bench paper: https://arxiv.org/abs/2310.06770).
- **pass@k** is the standard metric: with `n` samples per problem and `c` correct ones, the unbiased estimate of getting at least one correct in `k` tries is `1 - C(n-c, k) / C(n, k)` (Codex paper: https://arxiv.org/abs/2107.03374; implemented in the HumanEval harness). It rewards diversity, not just greedy accuracy.
- **Sampling changes the ranking.** Codex solves 28.8% of HumanEval with one sample and 70.2% with 100 samples per problem (Codex paper). AlphaCode leaned on the same effect for competitive programming: sample many candidates, then filter by running the programs (AlphaCode paper: https://arxiv.org/abs/2203.07814).
- **The oracle is also the risk.** Running untrusted generated code needs a sandbox; the HumanEval repo deliberately comments out the execution call and tells readers to enable it only in a robust sandbox (HumanEval harness).

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="A code model emits text, then a compiler or interpreter and the test suite judge it. The verdict, pass or fail plus the error, is fed back as training or repair signal. This loop is why code tasks have a hard reward that prose tasks lack.">
<defs><marker id="r351fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The execution oracle</text>
<rect class="bxa" x="20" y="42" width="120" height="40" rx="5"/>
<text x="80" y="67" text-anchor="middle">code model</text>
<path class="la" d="M140,62 H210" marker-end="url(#r351fa)"/>
<text class="s m" x="175" y="55" text-anchor="middle">samples</text>
<rect class="bx" x="212" y="42" width="120" height="40" rx="5"/>
<text x="272" y="67" text-anchor="middle">compiler / runtime</text>
<path class="la" d="M332,62 H402" marker-end="url(#r351fa)"/>
<rect class="bxo" x="404" y="42" width="56" height="40" rx="5"/>
<text x="432" y="67" text-anchor="middle">tests</text>
<path class="lo" d="M432,82 V122 H80 V82" marker-end="url(#r351fa)"/>
<text class="s ok" x="256" y="140" text-anchor="middle">pass: reward</text>
<text class="s wa" x="256" y="158" text-anchor="middle">fail: error message is the next prompt</text>
<rect class="bx dash" x="20" y="168" width="440" height="30" rx="5"/>
<text class="s m" x="240" y="188" text-anchor="middle">execution makes code trainable and self-correctable</text>
</svg>
<figcaption>Generated code is judged by running it; the verdict (pass, or the error) is the signal that trains and repairs.</figcaption>
</figure>

---

## 2. Completion vs generation vs repair

These are three different products with different inputs, outputs and latencies:

| Mode | Input | Output | Where it lives |
|---|---|---|---|
| **Completion** | prefix + suffix around the cursor, file/repo context | a few tokens to a few lines | IDE inline suggestions, FIM models |
| **Generation** | natural-language description, signature, examples | a whole function or program | chat, HumanEval/MBPP/APPS |
| **Repair** | buggy code + failing tests, traceback, review comment | a small diff or rewritten block | self-repair, CI fixers, SWE-bench agents |

- **Completion** is the low-latency mode. It needs the text on both sides of the cursor, which is exactly what a left-to-right model cannot see without FIM training (section 3). StarCoder2's model card says the models "are intended for code completion, they are not instruction models" (https://github.com/bigcode-project/starcoder2).
- **Generation** is the benchmark mode. HumanEval gives a docstring and asks for the function body (164 problems, confirmed by counting the official data file: https://github.com/openai/human-eval). MBPP has about 1,000 crowd-sourced entry-level problems with 3 tests each (https://github.com/google-research/google-research/tree/master/mbpp).
- **Repair** is the loop mode. The model sees a failure it did not see at generation time (test output, stack trace, diff) and must change as little as possible. Qwen2.5-Coder is evaluated on "code generation, completion, reasoning, and repair" as separate capabilities (https://arxiv.org/abs/2409.12186).
- The same base model can do all three, but they are not the same skill: a model can top a generation benchmark and still be poor at editing an existing file, which is why SWE-bench-style patches and repository-level completion are separate benchmarks.

---

## 3. Fill-in-the-middle (FIM)

A causal model sees only the left context. To complete code at a cursor, it must also see the code *after* the cursor: the closing brace, the imports used below, the rest of the expression.

**The reordering trick.** Take a document, split it into `prefix`, `middle`, `suffix`. Move the middle to the end and train on `prefix + suffix + middle`. The model still learns next-token prediction, but at inference it is given `prefix + suffix` and asked for the middle. OpenAI's FIM paper shows this augmentation does not harm ordinary left-to-right generation, measured by perplexity and sampling across scales, and recommends training future autoregressive models with FIM by default (https://arxiv.org/abs/2207.14255).

Two orders are common:

- **PSM** (prefix–suffix–middle): `[prefix] [suffix] [middle]`.
- **SPM** (suffix–prefix–middle): `[suffix] [prefix] [middle]`.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A document is cut into prefix, middle and suffix. In PSM the order is prefix, suffix, middle. In SPM the order is suffix, prefix, middle. Special tokens mark each boundary. The model always predicts the middle last, so it can see both sides.">
<defs><marker id="r351fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Cut one document into three spans</text>
<rect class="bxa" x="20" y="38" width="180" height="34" rx="4"/>
<text class="s" x="110" y="59" text-anchor="middle">prefix</text>
<rect class="bxw" x="200" y="38" width="90" height="34" rx="4"/>
<text class="s" x="245" y="59" text-anchor="middle">middle</text>
<rect class="bx" x="290" y="38" width="170" height="34" rx="4"/>
<text class="s" x="375" y="59" text-anchor="middle">suffix</text>
<text class="h" x="20" y="104">PSM order</text>
<rect class="bxa" x="20" y="116" width="150" height="30" rx="4"/>
<text class="s" x="95" y="136" text-anchor="middle">prefix</text>
<rect class="bx" x="170" y="116" width="150" height="30" rx="4"/>
<text class="s" x="245" y="136" text-anchor="middle">suffix</text>
<rect class="bxw" x="320" y="116" width="140" height="30" rx="4"/>
<text class="s" x="390" y="136" text-anchor="middle">middle</text>
<path class="la" d="M390,146 V170" marker-end="url(#r351fb)"/>
<text class="h" x="20" y="192">SPM order</text>
<rect class="bx" x="20" y="202" width="150" height="30" rx="4"/>
<text class="s" x="95" y="222" text-anchor="middle">suffix</text>
<rect class="bxa" x="170" y="202" width="150" height="30" rx="4"/>
<text class="s" x="245" y="222" text-anchor="middle">prefix</text>
<rect class="bxw" x="320" y="202" width="140" height="30" rx="4"/>
<text class="s" x="390" y="222" text-anchor="middle">middle</text>
</svg>
<figcaption>Both orders end with the middle; the difference is whether the suffix or the prefix comes first. Special tokens mark every boundary.</figcaption>
</figure>

- **Special tokens.** FIM models reserve tokens for the boundaries. Code Llama adds four: prefix, middle, suffix, and end of infill span (Code Llama paper: https://arxiv.org/abs/2308.12950). StarCoder, DeepSeek-Coder and Qwen use their own FIM token triples; Qwen3-Coder documents `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>` (https://github.com/QwenLM/Qwen2.5-Coder).
- **How often.** Code Llama applies FIM to 90% of eligible documents and splits them half PSM, half SPM (Code Llama paper). The original FIM paper recommends a substantial fraction and ablates the rate, span-selection method and ordering.
- **Cost.** Code Llama measured a small drop on ordinary left-to-right benchmarks: 0.6 points for 7B and 1.1 points for 13B averaged over HumanEval and MBPP pass@1/10/100. It judged that worth it for infilling capability (Code Llama paper).
- **Tokenization detail.** In PSM the middle can start mid-token, so the model sees split subtokens; in SPM Code Llama concatenates prefix and middle before encoding so it does not (Code Llama paper). The practical fix in products is token healing at the cursor.
- **Other approach: causal masking.** InCoder trained with a causal mask that lets the model attend to tokens on both sides of the masked span instead of physically reordering the document; Code Llama's paper describes its own objective as the reordering form of causal masking (Code Llama paper; FIM paper).
- FIM is now standard on code models: Code Llama 7B/13B/70B, StarCoder/StarCoder2, DeepSeek-Coder and Qwen-Coder all advertise infilling (model cards above).

---

## 4. Training data quality and deduplication

Code corpora are scraped from repositories, so they are full of generated files, vendored copies, minified bundles, test fixtures, forks and near-duplicates.

- **The Stack** is the open baseline: 3.1 TB of permissively licensed source code in 30 programming languages, with an opt-out process and a search tool so developers can find and remove their code. Its authors report that near-deduplicating the data significantly boosts performance in every experiment (https://arxiv.org/abs/2211.15533).
- **Why dedup matters.** Lee et al. find near-duplicate examples and long repeated substrings in standard datasets: over 1% of unprompted model output is copied verbatim from training data, one 61-word English sentence appears more than 60,000 times in C4, and over 4% of a standard validation set overlaps its training set. Deduplication cuts memorized output roughly tenfold and needs fewer steps for the same or better accuracy (https://arxiv.org/abs/2107.06499).
- **Scale of modern code training.** Code Llama: 500B code-heavy tokens for 7B/13B/34B and 1T for 70B, from a near-deduplicated dataset (85% code, 8% code-related natural language, 7% natural language). DeepSeek-Coder: 2T tokens (87% code, 10% code-related language, 3% Chinese), with repository-level MinHash dedup and files reordered by dependency. StarCoder: 1T tokens from The Stack plus a 35B-token Python fine-tune. StarCoder2: 3.3–4.3T tokens from The Stack v2, spanning 619 languages. Qwen2.5-Coder: 5.5T tokens.
- **Filtering beyond dedup.** DeepSeek-Coder explicitly filters out low-quality code such as files with syntax errors or poor readability (https://github.com/deepseek-ai/DeepSeek-Coder). AlphaCode built a clean competitive-programming dataset because raw web code is noisy (AlphaCode paper). Code Llama's self-instruct data was filtered by *running* generated unit tests and keeping solutions that pass (Code Llama paper) — execution as a data filter.
- **Licensing and provenance.** The Stack restricts itself to permissive licenses and records provenance; StarCoder2 releases Software Heritage persistent identifiers (SWHIDs) for its sources (StarCoder2 paper: https://arxiv.org/abs/2402.19173). Provenance is what makes opt-out and attribution possible.

---

## 5. Model families compared

| Family | Year | Sizes | Training signal | Context | Notes |
|---|---|---|---|---|---|
| Codex | 2021 | 12B-class | GPT fine-tune on GitHub code | 4k-ish | HumanEval 28.8% pass@1, 70.2% pass@100; powers Copilot (Codex paper) |
| AlphaCode | 2022 | 1B–41B | competitive programming corpus | long | massive sampling + execution filtering; top 54.3% on Codeforces |
| Code Llama | 2023 | 7B–70B | Llama 2 + 500B/1T code tokens | 16k trained, usable to 100k | FIM on 7/13/70B; HumanEval up to 67% pass@1 (Code Llama paper) |
| StarCoder / StarCoder2 | 2023 / 2024 | 15.5B / 3B, 7B, 15B | The Stack / Stack v2 | 8k / 16k | 619 languages in v2; 16k sliding window 4k (StarCoder2 paper) |
| DeepSeek-Coder | 2024 | 1.3B–33B | 2T tokens from scratch | 16k | project-level corpus, FIM, repo dedup (DeepSeek-Coder paper) |
| Qwen2.5-Coder | 2024 | 1.5B, 7B (report) | 5.5T tokens | long | generation, completion, reasoning, repair (Qwen2.5-Coder paper) |
| Qwen3-Coder | 2025–26 | 30B–480B MoE | agentic training | 256k, 1M with Yarn | 358 languages; FIM supported (Qwen3-Coder README) |

- **What changes across the families:** size and mixture-of-experts, context length (4k → 16k → 100k+ → 256k), FIM coverage, the data pipeline (dedup, dependency order, quality filters), and post-training (instruction tuning, synthetic data, execution-filtered data, RL for agents).
- **What does not change:** the pretraining objective is still next-token prediction; the gains come from data, scale, context and the execution-based post-training that turns a base model into a usable assistant.

---

## 6. Benchmarks and evaluation

- **HumanEval** (2021): 164 hand-written Python problems, each a docstring plus tests; pass@1/10/100. It is now considered small and partially saturated, and it can leak into training data.
- **MBPP** (2021): about 1,000 crowd-sourced entry-level Python problems with 3 tests; test split is IDs 11–510 (MBPP README).
- **EvalPlus** (HumanEval+/MBPP+): same prompts with many more generated tests, exposing solutions that pass the shallow original tests but are wrong.
- **APPS** and **MultiPL-E**: competition-style problems and HumanEval translated to many languages (Code Llama uses MultiPL-E for C++, Java, PHP, TypeScript, C#, Bash).
- **BigCodeBench**: 1,140 practical tasks with complex instructions and diverse library calls, split into complete and instruct (https://github.com/bigcode-project/bigcodebench).
- **Repository-level completion**: RepoBench masks a line in a real repo and scores exact match, edit similarity and CodeBLEU, with cross-file and in-file settings (https://github.com/Leolty/repobench); RepoCoder's RepoEval covers line, API and function-body completion (https://arxiv.org/abs/2303.12570).
- **SWE-bench**: 2,294 real GitHub issues from 12 Python repos, judged by the repo's tests. The original best model (Claude 2) resolved 1.96% (SWE-bench paper). SWE-bench Verified is a 500-problem subset confirmed solvable by engineers (https://github.com/SWE-bench/SWE-bench).
- **LiveCodeBench**: problems collected continuously from LeetCode, AtCoder and Codeforces so that a model can be scored only on problems released after its cutoff. It started with 400 problems (May 2023–March 2024) and has grown past 1,000; it also scores self-repair, code execution and test-output prediction. Its authors find models that do well on HumanEval do not necessarily do well on it, evidence of overfitting to the older benchmark (https://github.com/LiveCodeBench/LiveCodeBench).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="An evaluation ladder from small to real: HumanEval and MBPP for function writing, then BigCodeBench for practical library use, RepoBench for repository-level completion, SWE-bench for issue fixing in a real repo, and LiveCodeBench for contamination-free competition problems. As tasks get more realistic, the number of problems and the difficulty of grading grow.">
<defs><marker id="r351fc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The evaluation ladder</text>
<path class="la" d="M40,240 V54" marker-end="url(#r351fc)"/>
<text class="s m" x="50" y="250">more realistic, harder to grade</text>
<rect class="bx" x="70" y="216" width="380" height="30" rx="4"/>
<text class="s" x="84" y="236">HumanEval (164), MBPP (~1,000): write a function</text>
<rect class="bx" x="70" y="176" width="380" height="30" rx="4"/>
<text class="s" x="84" y="196">BigCodeBench (1,140): practical tasks, many libraries</text>
<rect class="bx" x="70" y="136" width="380" height="30" rx="4"/>
<text class="s" x="84" y="156">RepoBench / RepoEval: complete inside a repository</text>
<rect class="bx" x="70" y="96" width="380" height="30" rx="4"/>
<text class="s" x="84" y="116">SWE-bench (2,294 issues): fix a real repo, run its tests</text>
<rect class="bxo" x="70" y="56" width="380" height="30" rx="4"/>
<text class="s" x="84" y="76">LiveCodeBench: fresh problems, no contamination</text>
</svg>
<figcaption>Each rung adds realism (libraries, repositories, issues) or rigor (fresh problems), and each one costs more to grade.</figcaption>
</figure>

**What good evaluation looks like:**
- Execute the code, in a sandbox, against tests you did not write with the model.
- Report pass@1 *and* pass@k; a model can win pass@1 and lose pass@10.
- Watch contamination: public benchmark problems leak into pretraining data. LiveCodeBench exists for this reason; time-windowed scores are the mitigation.
- Test the tests. CodeT generates both solutions and test cases and picks the solution by *dual execution agreement* (does it pass the generated tests, and do other solutions agree), raising pass@1 on code-davinci-002 from 47.0% to 65.8% (+18.8 absolute) (https://github.com/microsoft/CodeT).
- Weak tests inflate scores. EvalPlus was built because passing the original HumanEval tests does not mean the function is correct.

---

## 7. Copilot-style systems

A Copilot is more than a model. The product loop is:

1. **Context assembly** at the cursor: prefix, suffix, current file, imports, recent edits, open files, diagnostics, retrieved repo snippets, maybe a symbol map.
2. **Prompt construction** in the FIM format the model was trained on (PSM or SPM, matching special tokens exactly).
3. **Low-latency inference**: short completion, streaming, caching, sometimes speculative decoding or a smaller fast model.
4. **Post-processing**: stop sequences, token healing, indentation fixes, filtering duplicates.
5. **Presentation and feedback**: inline ghost text, accept/reject, next-edit suggestions, chat for larger edits, agent mode for multi-file work.

- GitHub's own docs describe the range: inline code suggestions, chat, agent mode that can edit files and run commands, cloud agents, and multiple models (https://docs.github.com/en/copilot/concepts/completions/code-suggestions).
- **Public-code matching** is part of the product, not just the model: Copilot compares a suggestion plus about 150 characters of surrounding code against an index of public GitHub code, and can block or show references with license information. GitHub says matches occur in less than one percent of inline suggestions (same Copilot docs).
- **Productivity claim, measured:** in a controlled experiment where developers implemented an HTTP server in JavaScript, the group with Copilot finished 55.8% faster than the control group (https://arxiv.org/abs/2302.06590). That is one task, one small sample; treat it as a data point, not a law.
- **Latency is a feature.** A 30-second completion is useless. This is why completion models are often small or distilled, why context is truncated to a token budget, and why products stream and cache.
- **Trust and review.** The generated code can be wrong, insecure or copied. Products add matching filters, tests, review UI and now agents that run the test suite themselves (GitHub Copilot docs; SWE-agent).

---

## 8. Whole-repo context and loops

A single file is rarely enough: the model needs the definition of a function in another module, the schema, the test that describes the bug.

**Retrieval instead of a bigger prompt.**
- RepoCoder turns completion into an iterative retrieve → generate loop: retrieve similar code from the repo, generate, use the generation to retrieve again. It beats an in-file baseline by over 10% on all settings in RepoEval (https://arxiv.org/abs/2303.12570).
- RepoBench measures this directly with cross-file and in-file masked lines (https://github.com/Leolty/repobench).
- Aider's repo map is a compressed view of the whole repo: tree-sitter extracts classes, methods and signatures, a graph rank over file dependencies picks the most relevant pieces, and the default budget is 1k tokens, expanded when no files are in the chat (https://github.com/Aider-AI/aider).

**Long context instead of retrieval.**
- Code Llama was trained at 16k and stays usable to 100k tokens (Code Llama paper).
- DeepSeek-Coder trained at 16k for project-level completion (DeepSeek-Coder paper).
- Qwen3-Coder supports 256k natively and 1M with Yarn (Qwen3-Coder README).
- Long context and retrieval are complementary: context is expensive per token, retrieval is lossy. Products mix both.

**The agent loop.**
SWE-agent showed that the interface matters as much as the model: an agent-computer interface with commands to view, search, edit and run tests lets a model work on real repositories, and it was state of the art on SWE-bench among open projects when released (https://github.com/SWE-agent/SWE-agent). The loop is:

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The agent loop: localize from the issue and repo map, read the relevant files, edit a patch, run the tests, and either stop when green or feed the failure back into another edit. A retry budget bounds the loop.">
<defs><marker id="r351fd" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One turn of a coding agent</text>
<rect class="bxa" x="20" y="38" width="210" height="34" rx="4"/>
<text class="s" x="125" y="59" text-anchor="middle">localize: issue + search</text>
<path class="la" d="M125,72 V92" marker-end="url(#r351fd)"/>
<rect class="bxa" x="20" y="94" width="210" height="34" rx="4"/>
<text class="s" x="125" y="115" text-anchor="middle">read the relevant files</text>
<path class="la" d="M125,128 V148" marker-end="url(#r351fd)"/>
<rect class="bxa" x="20" y="150" width="210" height="34" rx="4"/>
<text class="s" x="125" y="171" text-anchor="middle">edit: write a patch</text>
<path class="la" d="M125,184 V204" marker-end="url(#r351fd)"/>
<rect class="bx" x="20" y="206" width="210" height="34" rx="4"/>
<text class="s" x="125" y="227" text-anchor="middle">run tests / reproducer</text>
<path class="la" d="M230,223 H300" marker-end="url(#r351fd)"/>
<rect class="bxo" x="302" y="206" width="158" height="34" rx="4"/>
<text class="s" x="381" y="227" text-anchor="middle">green: stop, open PR</text>
<path class="lw" d="M125,240 V278 H330 V242" marker-end="url(#r351fd)"/>
<text class="s wa" x="150" y="296">red: traceback is the next prompt</text>
<rect class="bxw dash" x="302" y="150" width="158" height="34" rx="4"/>
<text class="s" x="381" y="171" text-anchor="middle">failure log</text>
<path class="lw" d="M381,184 V204" marker-end="url(#r351fd)"/>
</svg>
<figcaption>The loop is localize, read, edit, run; a failure is not the end, it is the next input, bounded by a retry budget.</figcaption>
</figure>

- What makes the loop work: a real filesystem and shell, tests as reward, a bounded retry budget, and a diff-based edit format so the model changes little and the reviewer can read it.
- What goes wrong: the model fixes the symptom not the cause, edits tests instead of code, loops on the same error, or overfits to the visible failing case. Good harnesses show the full traceback, forbid test edits, and re-run the whole suite before declaring success.
- SWE-bench's jump from 1.96% (2023, single-shot) to agent systems that resolve a large share of Verified in 2025–26 is mostly this loop plus better models, not a single trick (SWE-bench paper; SWE-agent README).

---

## Sources

- Codex, *Evaluating Large Language Models Trained on Code*: https://arxiv.org/abs/2107.03374
- AlphaCode, *Competition-Level Code Generation with AlphaCode*: https://arxiv.org/abs/2203.07814
- FIM, *Efficient Training of Language Models to Fill in the Middle*: https://arxiv.org/abs/2207.14255
- Code Llama paper: https://arxiv.org/abs/2308.12950 and README: https://github.com/meta-llama/codellama
- StarCoder: https://arxiv.org/abs/2305.06161; StarCoder2: https://arxiv.org/abs/2402.19173 and https://github.com/bigcode-project/starcoder2
- DeepSeek-Coder: https://arxiv.org/abs/2401.14196 and https://github.com/deepseek-ai/DeepSeek-Coder
- Qwen2.5-Coder: https://arxiv.org/abs/2409.12186; Qwen3-Coder README: https://github.com/QwenLM/Qwen2.5-Coder
- The Stack: https://arxiv.org/abs/2211.15533
- Deduplication: https://arxiv.org/abs/2107.06499
- HumanEval: https://github.com/openai/human-eval (paper: https://arxiv.org/abs/2107.03374)
- MBPP: https://github.com/google-research/google-research/tree/master/mbpp
- SWE-bench: https://arxiv.org/abs/2310.06770 and https://github.com/SWE-bench/SWE-bench
- LiveCodeBench: https://github.com/LiveCodeBench/LiveCodeBench
- BigCodeBench: https://github.com/bigcode-project/bigcodebench
- RepoBench: https://github.com/Leolty/repobench
- RepoCoder: https://arxiv.org/abs/2303.12570
- CodeT: https://github.com/microsoft/CodeT
- SWE-agent: https://github.com/SWE-agent/SWE-agent
- Aider repo map: https://github.com/Aider-AI/aider
- GitHub Copilot docs: https://docs.github.com/en/copilot/concepts/completions/code-suggestions
- Copilot productivity study: https://arxiv.org/abs/2302.06590
