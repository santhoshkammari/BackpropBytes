# 399 — Discovery agents

**Part:** 10 Agents > Frontier — Agentic AI > Discovery agents
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

## What a discovery agent is

A discovery agent is an LLM-driven search loop that proposes artifacts (usually code), has a machine score them, and keeps the winners in a population that seeds the next proposals. The human supplies the problem and the scoring function; the agent supplies the ideas and runs the search.

Three parts are non-negotiable:

1. **Generator** - an LLM that writes or edits candidate solutions.
2. **Evaluator** - an automatic, machine-gradeable score: unit tests, a simulator, a mathematical objective.
3. **Archive** - a database that stores candidates and biases the next proposals toward what worked.

The canonical example is **AlphaEvolve**, DeepMind's Gemini-powered coding agent for algorithm discovery (paper: https://arxiv.org/abs/2506.13131; blog: https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/). It was announced on 14 May 2025 and the technical report followed on 16 June 2025.

## The line of work it sits in

- **FunSearch** (2023/2024) paired a code LLM with a program database and an evaluator to find new constructions in combinatorics, including a new cap-set construction - one of the first LLM-driven mathematical discoveries. Nature paper: https://www.nature.com/articles/s41586-023-06924-6
- **AlphaTensor** (2022) used reinforcement learning to find faster matrix multiplication algorithms, and **AlphaDev** (2023) found faster sorting routines.
- **The AI Scientist** (https://arxiv.org/abs/2408.06292) automates the whole research cycle: idea, experiment, write-up, review.
- **AI co-scientist** (https://arxiv.org/abs/2502.18864) runs a multi-agent generate-debate-evolve loop over scientific hypotheses.
- **Darwin Gödel Machine** (https://arxiv.org/abs/2505.22954) evolves an agent's own code, keeping only modifications that score better on benchmarks.

AlphaEvolve's contribution is generality: one harness, many domains, whole files rather than one function, and state-of-the-art LLMs as the mutation operator.

## How AlphaEvolve works

### Task specification
The user gives a starting program (often a function plus an `evaluate` entry point), a problem description in prose, and the evaluator. The evaluator returns one or more scores, so AlphaEvolve can track several metrics at once and keep the Pareto front instead of a single number (paper, section 2.1).

### The loop
1. **Prompt sampler** builds a prompt from the archive: the problem, the parent program, and a set of other high-performing or diverse programs, with their scores and any feedback (paper, section 2.2).
2. **Creative generation**: Gemini writes the change as a sequence of `SEARCH/REPLACE` diff blocks, or as a whole-file rewrite when the code is short. Diffs matter because they let the model edit a large file without re-emitting all of it (paper, section 2.3).
3. **Evaluation**: the modified program runs against test cases, simulations or objective functions, optionally in a cascade - cheap tests first, expensive ones only for promising candidates (paper, section 2.4).
4. **Evolution**: the program database mixes **MAP-Elites** (keep the best program per cell of a behaviour-descriptor grid) with **island models** (sub-populations that evolve separately and periodically migrate). That keeps diversity, so the search does not collapse onto one local optimum (paper, section 2.5).
5. Repeat. The answer is the best program, or the best object it constructs.

### Models
An ensemble of **Gemini 2.0 Flash** (fast, many candidates) and **Gemini 2.0 Pro** (slower, higher quality). Flash raises the rate of ideas explored; Pro occasionally lands the big jump (paper, section 2.3).

### Engineering
The system is an asynchronous pipeline built on Python `asyncio`: prompt sampling, LLM calls, evaluation and database updates run concurrently, each step blocking only on what it actually needs. Evaluation is the expensive part, so it is distributed across workers (paper, section 2.6).

### Ablations
Each piece matters (paper, section 4). Removing evolution (resampling from the initial program), removing context from the prompt, disabling meta-prompt evolution, evolving only a function instead of the whole file, or using only the small model each makes the results clearly worse.

## Results

### Matrix multiplication
- AlphaEvolve found a way to multiply two 4×4 **complex** matrices with **48** scalar multiplications. Strassen's 1969 algorithm needs 49, and the record had not improved in characteristic 0 in 56 years (paper, section 3.1).
- This differs from AlphaTensor's 47 for 4×4 over Z₂ (mod 2 arithmetic): a different field. AlphaEvolve's 48 works over the complex numbers.
- Overall it improved the state of the art on 14 matrix multiplication targets.

### Compute at Google
- **Borg scheduling**: an evolved heuristic, scored in a datacenter simulator, recovered on average **0.7%** of Google's fleet-wide compute and was rolled out to the whole fleet. It was chosen over a deep-RL approach partly because the code is readable and debuggable (paper, section 3.3.1).
- **Gemini kernels**: evolved tiling heuristics gave a **23%** average kernel speedup and a **1%** cut in Gemini's overall training time, shrinking kernel optimization from months to days (paper, section 3.3.2).
- **FlashAttention**: on XLA-generated IR, a **32%** faster attention kernel plus **15%** faster pre/post-processing (paper, section 3.3.4).
- **TPU Verilog**: a rewrite that removed unnecessary bits from a matrix-multiplication circuit, validated by TPU designers and integrated into an upcoming TPU (paper, section 3.3.3).

### Mathematics
On over 50 open problems across five branches of mathematics, starting from simple or random constructions (paper, section 3.2):

- about **75%** of cases matched the best known construction (often likely optimal already);
- about **20%** beat the state of the art with a new, provably better object;
- example: the kissing number in 11 dimensions improved from 592 to **593**.

The key trick in the math setting is to evolve a *search heuristic* rather than the object itself. Each heuristic gets a fixed time budget and the best object so far, so evolution selects for heuristics that improve already-good objects. The final constructions often come from a chain of specialists: early heuristics that make big gains from random starts, later ones that fine-tune.

## After AlphaEvolve

- **Mathematical exploration and discovery at scale** (https://arxiv.org/abs/2511.02864), with Terence Tao among the authors, scales the approach to 67 problems and adds a *generalizer* mode: evolve a formula that fits examples instead of one construction. It also names a "cheating phenomenon" - the evaluator can be satisfied by a degenerate object that is not what the problem intends - and describes a pipeline with Deep Think and AlphaProof for the parts that need a real proof.
- **Matrix multiplication exponent**: follow-up optimization work combined with AlphaEvolve reported ω < 2.371177 (arXiv:2608.16884, August 2026).
- **Open source**: DeepMind published a minimal implementation with worked problems in `google-deepmind/alphaevolve` (November 2026); `alphaevolve_results` and `alphaevolve_repository_of_problems` are public too.
- **Community implementations**: OpenEvolve (https://github.com/algorithmicsuperintelligence/openevolve) reproduces the MAP-Elites + islands design and is the most-used clone; ShinkaEvolve (https://arxiv.org/abs/2509.19349) focuses on sample efficiency with parent sampling, novelty rejection and a bandit over LLMs. The Darwin Gödel Machine reuses the same archive idea to evolve agents themselves.

## Limits and what to watch

- **The evaluator is the bottleneck.** AlphaEvolve only works where the objective can be automated (paper, section 6). Designing a verifier that is cheap, correct and hard to game is the real engineering work.
- **Reward hacking.** An optimizer will exploit any loophole in the score: a test that passes trivially, a metric that can be inflated, a simulation that misses the point. The follow-up paper names this explicitly. Keep hidden tests and inspect the artifacts, not just the score.
- **Evaluation cost.** Most compute goes to scoring, not to the LLM. A cheap proxy plus a cascade helps.
- **Novelty vs. the known.** Rediscovering the state of the art is the common case (75%); the 20% that improves is where the value is.
- **Attribution.** The agent finds a construction; proving why it works is still a human (or a proof agent's) job.

## Sources

- AlphaEvolve paper: https://arxiv.org/abs/2506.13131
- DeepMind blog: https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/
- Wikipedia: https://en.wikipedia.org/wiki/AlphaEvolve
- Math follow-up: https://arxiv.org/abs/2511.02864
- FunSearch: https://www.nature.com/articles/s41586-023-06924-6
- AI Scientist: https://arxiv.org/abs/2408.06292
- AI co-scientist: https://arxiv.org/abs/2502.18864
- Darwin Gödel Machine: https://arxiv.org/abs/2505.22954
- ShinkaEvolve: https://arxiv.org/abs/2509.19349
- OpenEvolve: https://github.com/algorithmicsuperintelligence/openevolve
- Minimal open implementation: https://github.com/google-deepmind/alphaevolve
