# 438 — Neurosymbolic AI

**Part:** 11 Retrieval, Search & Generative Models
**Section:** Applied Domains
**Status:** done
**Started:** 2026-12-21
**Method:** Primary papers → read the abstract and architecture → cross-check every number in a second source → point notes → grow report

## What we are looking at

Two research traditions have been fighting for the name "AI" since 1956. The **symbolic** one says intelligence is the manipulation of explicit symbols with rules: logic, proofs, search, knowledge bases. The **neural** one says intelligence is a big differentiable function fitted to data: perceptrons, backpropagation, transformers. Each is spectacular exactly where the other fails.

- Symbolic systems are exact, compositional and explainable, but brittle: they need an adult to write the rules, they cannot see, and they break on the first exception not in the rule book.
- Neural systems are robust, fast and learn from raw data, but they are opaque, data hungry, and they reason unreliably at depth.

**Neurosymbolic AI** is the deliberate combination of the two, in one of several architectures. It is not a single algorithm. It is a design space, and the most useful thing to learn first is the taxonomy of that space. The syllabus splits the topic into eight pieces:

1. **Neural vs symbolic systems** - what each one is good at, and why the split happened.
2. **Neural to symbolic pipeline** - neural perception produces symbols; a symbolic reasoner consumes them.
3. **Symbolic to neural learning** - a symbolic engine produces labels, proofs or losses that train a network.
4. **Program synthesis** - the shared factory: a specification goes in, a program comes out.
5. **Differentiable programming** - the glue that lets gradients flow through a program.
6. **LLMs as reasoners** - what transformers actually do when they "think step by step".
7. **Tool use and agents** - the LLM as controller of symbolic tools: solvers, interpreters, search engines.
8. **Neurosymbolic limitations** - where the combination still fails.

The short version: the field has moved from "put logic into a network" (the 1990s) to "put a network around a solver" (the 2020s). Modern systems are usually a loop, not a hybrid layer.

## Deep reads

### Source 1: Newell & Simon, the physical symbol system hypothesis
**URL:** https://doi.org/10.1145/360018.360022 (CACM 19(3), 1976) · summary: https://en.wikipedia.org/wiki/Physical_symbol_system

- The claim, in one sentence: **"A physical symbol system has the necessary and sufficient means for general intelligent action."**
- A physical symbol system is "a machine that produces through time an evolving collection of symbol structures" - symbols are physical patterns, expressions are structured groups of them, and processes create, modify and destroy them.
- This is the founding hypothesis of classical AI: intelligence is symbol manipulation, so search over symbol structures is the whole game.
- It set the agenda for 30 years: theorem provers, planners, expert systems, natural language as logic. It also set the fall: the hypothesis says nothing about *where the symbols come from*.
- [checked]

### Source 2: Harnad, the symbol grounding problem
**URL:** https://doi.org/10.1016/0167-2789(90)90087-6 (Physica D 42, 1990) · https://www.scholarpedia.org/article/Symbol_grounding_problem

- A dictionary defines every word with other words. That is fine until you ask what the words mean to someone with no experience of the world.
- Harnad's point: symbols defined only by other symbols are grounded in nothing. They need to connect, at the bottom, to non-symbolic representations - sensory and motor categories.
- This is the philosophical reason a purely symbolic system cannot handle perception, and the reason a purely neural system cannot handle abstraction: one has symbols without meaning, the other has meaning without symbols.
- It is also the cleanest argument for a hybrid: neural perception supplies the grounding, symbolic reasoning supplies the composition.
- [checked]

### Source 3: Fodor & Pylyshyn, connectionism and cognitive architecture
**URL:** https://doi.org/10.1016/0010-0277(88)90031-5 (Cognition 28, 1988)

- The classical critique of the first connectionist wave. The argument: cognition is *systematic* and *productive* - if you can think "John loves Mary", you can think "Mary loves John" - and this follows from the compositional structure of thought.
- They argue connectionist networks, as distributed vectors without combinatorial structure, cannot account for systematicity without implementing something like a symbol system anyway ("connectionism can only be a recipe for implementation, not an alternative architecture").
- Whether they were right is still contested, and it is why "compositional generalization" remains a benchmark for every neural model.
- The neurosymbolic response is pragmatic rather than philosophical: keep both, and let each do what it is good at.
- [checked]

### Source 4: Garcez & Lamb, Neurosymbolic AI: the 3rd wave
**URL:** https://arxiv.org/abs/2012.05876 (37 pages, 2020)

- Frames the field as the **third wave** of AI (the paper's own title): logic-based symbolic AI, then connectionist/deep AI, then the integration of the two.
- Key move: the useful distinction is not "neurons vs symbols" but **distributed vs localist representations**. Distributed = a concept is a pattern over many units (word embeddings). Localist = one unit or symbol per concept (logic atoms, tokens).
- It revisits 20 years of neural-symbolic computing - CILP (1999), KBANN (1994), connectionist modal logics - and argues trust, safety and interpretability are the reasons the integration is now urgent.
- Two long-standing bottlenecks it names: **variable grounding** (what does a variable in a logical formula refer to?) and **commonsense reasoning**.
- [checked]

### Source 5: Kautz, The Third AI Summer (AAAI 2022)
**URL:** https://doi.org/10.1002/aaai.12036 · taxonomy summary: https://en.wikipedia.org/wiki/Neuro-symbolic_AI

- Kautz's taxonomy is the standard map of the design space. Six patterns, named by the order of the components:
  - **Symbolic Neuro symbolic (S→N→S):** symbols in, neural model, symbols out. Everyday language modeling: tokens are the input and output, the transformer is in the middle (BERT, GPT).
  - **Symbolic[Neuro]:** a symbolic engine calls a neural module. Monte Carlo tree search with a learned value network: AlphaGo, AlphaZero.
  - **Neuro|Symbolic:** neural perception, then symbolic reasoning. Image → scene graph → solver. The Neural Concept Learner is the canonical example.
  - **Neuro:Symbolic→Neuro:** a symbolic system generates or labels data that a network learns from. A computer algebra system labeling examples, or a solver producing proofs used as training targets.
  - **NeuralSymbolic:** a network is generated from symbolic rules. Logic Tensor Networks, the Neural Theorem Prover.
  - **Neural[Symbolic]:** symbolic reasoning lives inside the network as differentiable operations, e.g. a logical constraint added to the loss.
- The taxonomy is useful because the patterns have different failure modes: a `Neuro|Symbolic` system fails at the interface (wrong symbols), a `Symbolic[Neuro]` system fails at the search budget, a `Neural[Symbolic]` system fails at the relaxation.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="Six neurosymbolic patterns: symbolic-neuro-symbolic, symbolic calling neural, neural then symbolic, symbolic labels training a neural model, network generated from rules, and logic inside the neural network. Each row gives the pattern, what it does and an example.">
<text class="h" x="20" y="22">Kautz's six patterns</text>
<rect class="bxa" x="20" y="40" width="96" height="28" rx="4"/>
<text class="s mono" x="68" y="59" text-anchor="middle">S→N→S</text>
<text class="s" x="130" y="59">tokens in, model, tokens out · BERT, GPT</text>
<rect class="bxa" x="20" y="80" width="96" height="28" rx="4"/>
<text class="s mono" x="68" y="99" text-anchor="middle">S[N]</text>
<text class="s" x="130" y="99">solver search calls a scorer · AlphaGo</text>
<rect class="bxa" x="20" y="120" width="96" height="28" rx="4"/>
<text class="s mono" x="68" y="139" text-anchor="middle">N | S</text>
<text class="s" x="130" y="139">perception feeds rules · Neural Concept Learner</text>
<rect class="bxa" x="20" y="160" width="96" height="28" rx="4"/>
<text class="s mono" x="68" y="179" text-anchor="middle">N:S→N</text>
<text class="s" x="130" y="179">solver labels a network · AlphaProof</text>
<rect class="bxa" x="20" y="200" width="96" height="28" rx="4"/>
<text class="s mono" x="68" y="219" text-anchor="middle">NS</text>
<text class="s" x="130" y="219">network built from rules · LTN, NTP</text>
<rect class="bxa" x="20" y="240" width="96" height="28" rx="4"/>
<text class="s mono" x="68" y="259" text-anchor="middle">N[S]</text>
<text class="s" x="130" y="259">logic inside the loss · semantic loss</text>
<text class="s m" x="20" y="286">read the names as the order of the parts</text>
</svg>
<figcaption>Kautz's taxonomy: each name is the order in which the symbolic (S) and neural (N) parts appear, and each pattern has its own failure mode.</figcaption>
</figure>


### Source 6: DeepProbLog - neural predicates in probabilistic logic
**URL:** https://arxiv.org/abs/1805.10872 (NeurIPS 2018)

- The design: take a logic program, and let some predicates be **neural predicates** - a network maps an input (an image) to a probability distribution over atoms. The logic program then composes those atoms with rules.
- Inference is exact probabilistic inference over the program, via knowledge compilation. Learning is end-to-end: the only labels are on the final query.
- Results confirmed from the paper: on program-induction tasks it reaches **100%** accuracy on Forth addition and sorting, and it generalizes to longer lengths where the earlier differentiable Forth (∂4) collapses (sorting at length 4: DeepProbLog 100% vs ∂4 49.22% at test length 8 and 20.65% at 64). On word-algebra problems it reaches **96-97%**, similar to ∂4's 96%.
- On the coin-ball probabilistic program it reaches 100% test accuracy after 5 epochs, and the learned probabilistic parameters recover the data distribution.
- The lesson: the neural part never has to learn the logic. The logic part never has to see pixels. Gradients cross the boundary.
- [checked]

### Source 7: Logic Tensor Networks - logic as a loss
**URL:** https://arxiv.org/abs/2012.13635 (Artificial Intelligence, 2022) · earlier: https://arxiv.org/abs/1606.04422

- LTN defines **Real Logic**: a first-order language whose predicates are neural networks and whose truth values are in [0, 1]. Quantifiers are interpreted as aggregated truth values (generalized AND/OR), so a formula is a differentiable scalar.
- Training minimizes the *satisfaction* loss: the network should make the knowledge-base formulas true on the data.
- It supports clustering, multi-label classification, relational learning, query answering, semi-supervised learning, regression and embedding learning with the same language.
- The weakness is inherent to the fuzzy semantics: a formula can be "mostly true" while being logically wrong, and the aggregation choices (product vs Łukasiewicz t-norm) change the gradient and the answer.
- [checked]

### Source 8: Scallop - differentiable Datalog
**URL:** https://arxiv.org/abs/2304.04812 (2023)

- Scallop is a neurosymbolic language built on **Datalog** with recursion, aggregation and negation, and a differentiable evaluator based on **provenance semirings**.
- A semiring chooses the meaning of a derivation: boolean (is it provable?), probabilistic (what is its probability?), max-plus (what is the best score?). The same program can be run under different semirings, and the differentiable version propagates gradients back to the neural facts.
- Evaluated on eight neurosymbolic applications from the literature; the claim is comparable or better accuracy, and better runtime, data efficiency, interpretability and generalizability.
- The lesson: logic programming gives you the *structure* (rules, recursion), and the semiring gives you the *semantics* (what a proof is worth). This is a much cleaner interface than fuzzy logic over arbitrary formulas.
- [checked]

### Source 9: NeurASP - answer set programming meets networks
**URL:** https://arxiv.org/abs/2307.07700 (IJCAI 2020)

- NeurASP extends answer set programs with neural networks: the network's output is treated as a probability distribution over atomic facts, and the ASP solver (clingo) reasons over them.
- The symbolic part is full ASP: defaults, choice rules, aggregates, non-monotonicity. The neural part is just a classifier producing atoms.
- Training goes through the solver: enumerate answer sets, compute the probability of the observed query, backpropagate.
- The lesson: you do not need a differentiable logic to train a neurosymbolic system. You need a solver that can enumerate the symbolic latent states, and then you differentiate the finite sum.
- [checked]

### Source 10: Semantic loss - constraints as a differentiable penalty
**URL:** https://arxiv.org/abs/1711.11157 (Xu et al., 2018)

- Given a logical constraint over output variables (e.g. "exactly one class per digit" or Sudoku rules), the semantic loss measures how far the network's output vector is from satisfying it.
- It is derived from first principles: the negative log of the probability mass the network puts on assignments satisfying the constraint.
- It is a *soft* constraint: it shapes the distribution without a symbolic solver in the forward pass.
- The weakness: a penalty is not a guarantee. The model can trade constraint satisfaction against the task loss, and the weight is a hyperparameter.
- [checked]

### Source 11: Chain-of-thought and self-consistency
**URL:** https://arxiv.org/abs/2201.11903 · https://arxiv.org/abs/2203.11171

- CoT: few-shot examples that include intermediate steps, and the model writes its own steps before the answer. On PaLM 540B, GSM8K goes from **17.9%** (standard prompting) to **56.9%** (CoT) - a +39.0 absolute jump. The paper's own table shows the gains are much smaller at smaller scales: it is an emergent ability.
- Self-consistency: sample many reasoning paths and take the majority answer. Confirmed gains over greedy CoT: GSM8K **+17.9%**, SVAMP +11.0%, AQuA +12.2%, StrategyQA +6.4%, ARC-challenge +3.9%.
- Why this matters for the topic: a chain of thought is a *symbolic-like* intermediate structure produced by a neural network. It is the cheapest neurosymbolic interface there is - the network writes a program in natural language, and the world checks the answer.
- [checked]

### Source 12: Tree of Thoughts
**URL:** https://arxiv.org/abs/2305.10601 (NeurIPS 2023)

- ToT makes the LLM generate several candidate "thoughts" per step, evaluates them, and searches (BFS/DFS) with backtracking. It is `Symbolic[Neuro]`: the search is symbolic, the generator and evaluator are neural.
- Game of 24: GPT-4 with CoT solves **4%**, ToT solves **74%**.
- The lesson: a lot of "reasoning" is really search, and search is a symbolic algorithm you can bolt onto any generator.
- [checked]

### Source 13: ReAct - reasoning and acting interleaved
**URL:** https://arxiv.org/abs/2210.03629 (ICLR 2023)

- The model alternates a thought, an action (a tool call), and an observation (the tool's result). The trace is the state.
- On HotpotQA and Fever, interacting with a Wikipedia API reduces hallucination and error propagation compared with CoT alone.
- On interactive decision-making: ALFWorld **+34%** absolute success over imitation/RL baselines, WebShop **+10%**, with one or two in-context examples.
- This is the template of the modern agent loop, and the simplest neurosymbolic architecture in daily use: the LLM proposes, the tool disposes, the observation is the ground truth.
- [checked]

### Source 14: Toolformer - learning when to call a tool
**URL:** https://arxiv.org/abs/2302.04761 (2023)

- Self-supervised: sample API calls, keep the ones that reduce the language-modeling loss on the following tokens, fine-tune on the filtered set.
- Tools: a calculator, a QA system, two search engines, a translation system, a calendar.
- The model learns *when* to call, *what arguments*, and *how to use the result* - without human labels for the calls.
- The lesson: tool use is a learnable policy, not only a prompt.
- [checked]

### Source 15: MRKL and WebGPT - modular and browsing agents
**URL:** https://arxiv.org/abs/2205.00445 · https://arxiv.org/abs/2112.09332

- MRKL: a modular architecture where the LLM is a *router* over expert modules - a calculator, a database, a symbolic reasoner - plus its own language ability. The name stands for Modular Reasoning, Knowledge and Language.
- WebGPT: fine-tune GPT-3 to answer long-form questions in a text-based browsing environment (search, click, quote), with human feedback. The citations are the grounding.
- Together they show both directions: the LLM as the *front end* of symbolic tools (MRKL) and the tool as the *grounding* of the LLM (WebGPT).
- [checked]

### Source 16: Voyager and Reflexion - agents that improve themselves
**URL:** https://arxiv.org/abs/2305.16291 · https://arxiv.org/abs/2303.11366

- Voyager, in Minecraft: an LLM writes code as actions, stores working skills in a library, and retrieves them later. The library is an explicit symbolic memory, grown by the neural model.
- Reflexion: after a failure, the agent writes a verbal self-critique and stores it; the next episode conditions on it. "Verbal reinforcement learning" - no gradient, a text buffer as the policy update.
- The lesson: the agent's memory and skill library are symbolic artifacts, and that is where the improvement lives. The network is the proposer; the library is the learner.

### Source 17: Program synthesis lineage
**URL:** https://doi.org/10.1145/1926385.1926423 (FlashFill) · https://arxiv.org/abs/1405.5590 (SyGuS) · https://arxiv.org/abs/2006.08381 (DreamCoder) · https://arxiv.org/abs/2203.07814 (AlphaCode) · https://doi.org/10.1038/s41586-023-06924-6 (FunSearch)

- **FlashFill** (Gulwani, POPL 2011): Excel learns a string transformation from two or three input-output examples. The search is over a DSL of string operations, pruned by version-space algebra and executed on the examples. It shipped in Excel, which makes it the program synthesizer with the widest reach.
- **SyGuS** (Alur et al., 2013): the standard formulation - a specification (logic + examples) plus a grammar, and the solver returns an expression in the grammar that satisfies the spec. The format paper is https://arxiv.org/abs/1405.5590.
- **DreamCoder** (Ellis et al., 2021): wake-sleep library learning. A neural recognition model guides search for programs; solved programs are refactored into new library primitives; the library makes the next search shorter. It learns the language and the programs at the same time.
- **AlphaCode** (Li et al., Science 2022): a transformer samples millions of programs for competitive programming problems, then filters and clusters them by execution on the sample tests. Search + execution + a neural prior.
- **FunSearch** (Romera-Paredes et al., Nature 2024): an LLM proposes *functions*, a systematic evaluator scores them, and an evolutionary loop keeps the best. It found new cap-set constructions and a better bin-packing heuristic. The key point: it searches for *programs*, not answers, so the result is interpretable and reusable.
- The common shape of all five: a spec, a language of programs, a search strategy, and an executor that scores. The neural part only ever improves the search prior.

### Source 18: Differentiable programming
**URL:** https://arxiv.org/abs/1806.07366 (Neural ODE) · https://arxiv.org/abs/1703.00443 (OptNet)

- Differentiable programming is the idea that a program (not just a network) is a composition of differentiable operations, and you can take its gradient. Automatic differentiation is the engine; PyTorch/JAX are the languages.
- Neural ODE: replace discrete layers with an ODE solver. The gradient is computed by solving an adjoint ODE backwards, with constant memory. The "depth" becomes adaptive and continuous.
- OptNet: a quadratic program as a layer. The forward pass solves the QP; the backward pass uses implicit differentiation of the KKT conditions. This is the general recipe for "differentiate through a solver": differentiate the optimality conditions, not the solver's iterations.
- This is how a symbolic step (a solve, a proof step, a rounding) gets into a gradient pipeline - either by relaxation (soft logic) or by implicit differentiation (exact solution, gradient through conditions).

### Source 19: LLM reasoners - what actually happens
**URL:** https://arxiv.org/abs/2305.18654 (Faith and Fate) · https://arxiv.org/abs/2410.05229 (GSM-Symbolic) · https://arxiv.org/abs/2305.04388 (unfaithful CoT) · https://arxiv.org/abs/2305.20050 (process supervision)

- **Faith and Fate** (Dziri et al., 2023): on multi-digit multiplication, logic grid puzzles and dynamic programming, transformers behave like linearized subgraph matching - they match pieces of the problem to pieces of the training distribution, not a systematic algorithm. Accuracy decays as the computation graph grows, and the paper gives theoretical arguments for why autoregressive generation degrades with task complexity.
- **GSM-Symbolic** (Mirzadeh et al., 2024): regenerate GSM8K questions from templates. Changing only the numbers already lowers accuracy; adding one clause that looks relevant but is not needed drops performance by **up to 65%** across state-of-the-art models. The authors conclude that current models replicate reasoning steps from training data rather than doing genuine logical reasoning.
- **Unfaithful CoT** (Turpin et al., 2023): add biasing features (e.g. reorder options so the answer is always "(A)"). The model's CoT rationalizes the biased answer without mentioning the bias. Accuracy drops as much as **36%** on 13 BIG-Bench Hard tasks. The written reasoning is not necessarily the causal reasoning.
- **Let's Verify Step by Step** (Lightman et al., 2023): process supervision (reward each step) beats outcome supervision for MATH. The process-supervised model solves **78%** of a representative MATH test subset; the paper released **PRM800K**, 800,000 step-level human labels.
- **DeepSeek-R1** (2025): pure RL with verifiable rewards on reasoning tasks, no human-labelled reasoning traces, produces self-reflection and verification behaviours. The abstract claims it surpasses supervised-on-demonstrations counterparts on math, coding and STEM. This is the `Symbolic→Neuro` pattern at scale: the verifier is the teacher.

### Source 20: Formal mathematics - AlphaGeometry and AlphaProof
**URL:** https://doi.org/10.1038/s41586-023-06747-5 · https://doi.org/10.1038/s41586-025-09833-y

- **AlphaGeometry** (Nature 2024): a neuro-symbolic prover for Euclidean geometry. A language model, trained from scratch on synthetic data (millions of theorems and proofs at different complexity levels), guides a symbolic deduction engine through the branching points. On 30 latest olympiad-level problems it solves **25**, versus the previous best method's **10**, approaching an average IMO gold medallist. It produces human-readable proofs.
- **AlphaProof** (Nature 2026): an AlphaZero-inspired agent for formal proofs in Lean, trained by RL on millions of auto-formalized problems, plus test-time RL that generates related problem variants at inference. At IMO 2024 it solved 3 of the 5 non-geometry problems, including the hardest; with AlphaGeometry 2 the system reached silver-medal level, using multi-day computation.
- Why this is the cleanest case: the symbolic verifier (Lean, the deduction engine) is exact and gives a reward. The neural model supplies the guesses. The search supplies the composition. Every ingredient of the topic is visible.

### Source 21: LeanDojo - proving in Lean with retrieval
**URL:** https://arxiv.org/abs/2306.15626 (NeurIPS 2023)

- Lean is a dependently typed proof assistant: a proof is a term that the kernel checks, so a wrong proof cannot pass. LeanDojo turned Lean theorem proving into a reproducible ML benchmark: extract proofs from mathlib, trace their dependencies, and train a model that proposes tactics.
- The model is retrieval-augmented: it retrieves relevant premises from the library before proposing the next tactic. The symbolic kernel checks every step.
- The lesson: a proof assistant is the perfect neurosymbolic environment - the neural model proposes, the kernel disposes, and the reward is exact. It is the same loop as AlphaProof, at a scale a normal lab can run.

## Notes by subtopic

### 1. Neural vs symbolic systems

| | Symbolic | Neural |
|---|---|---|
| Representation | localist: one symbol per concept | distributed: a pattern over many units |
| Knowledge | rules, axioms, knowledge base | weights fitted to data |
| Reasoning | search + deduction, exact | forward pass, approximate |
| Learning | from experts (slow, expensive) | from data (fast, cheap) |
| Strengths | compositionality, explanation, correctness | perception, robustness, generalization from raw input |
| Weaknesses | brittleness, perception, knowledge acquisition | opacity, systematicity, data hunger |

The history is a pendulum. Newell & Simon's physical symbol system hypothesis (1976) was the high point of the symbolic claim. Connectionism came back in the 1980s with backpropagation and Parallel Distributed Processing (1987). Symbolic expert systems (MYCIN, DENDRAL, XCON) delivered the first commercial success and then hit the knowledge acquisition bottleneck: every rule was hand-written, and the system knew only what it was told. Deep learning returned after 2012 and won perception. By 2020 both camps agreed on the same complaint from opposite directions: the neural model cannot reason reliably, and the symbolic system cannot see.

The philosophical fault line: Fodor & Pylyshyn (1988) argue cognition is compositional and connectionism cannot explain systematicity without implementing symbols anyway. Harnad (1990) argues symbols need grounding in non-symbolic experience. Both objections point at the same answer - you need both - which is the neurosymbolic bet.

### 2. Neural to symbolic pipeline (`Neuro | Symbolic`)

The shape: a network turns raw input into a discrete structure (objects, relations, atoms, a parse), and a symbolic engine reasons over it.

- **Neural Concept Learner** (Mao et al., 2019): a neural perception module extracts object properties and relations from a CLEVR scene into a symbolic program, executed by an interpreter. The symbolic executor answers questions; the neural part learns the concepts.
- **DeepProbLog / NeurASP / Scallop**: the network outputs probabilities over atoms, and a logic program (probabilistic, ASP, Datalog) composes them. The pipeline is differentiable, so the final query trains the perception.
- **Semantic parsing**: text → a logical form or SQL → execute on a database. The parser is neural, the executor is exact.

The two hard parts are the **interface** (what symbols? what granularity?) and the **credit assignment** (the reasoner is correct but the perception was wrong - who gets the blame?). DeepProbLog solves credit assignment by full probabilistic inference over the symbolic latent states; that is exact and expensive.

### 3. Symbolic to neural learning (`Neuro: Symbolic → Neuro`)

The shape: the symbolic engine is the teacher, the network is the student.

- **Knowledge distillation from a solver**: generate (input, solution) pairs with an exact algorithm and fit a network to imitate it. The student generalizes but is not guaranteed correct.
- **Semantic loss / LTN**: the symbolic constraint is the loss, so the network learns a distribution that satisfies the logic.
- **Rule extraction** (KBANN, TREPAN): fit a network, then extract readable rules. The direction is reversed, but the goal is the same - get the knowledge from one form into the other.
- **Expert iteration / AlphaZero**: the symbolic search (MCTS) produces improved targets, and the network learns them; then the search uses the better network. This loop is the engine behind AlphaGo, AlphaZero, AlphaProof and DreamCoder.
- **Reinforcement learning with verifiable rewards**: a checker (a unit test, a proof assistant, a math answer) gives the reward, and the model learns to reason. DeepSeek-R1 and AlphaProof are this pattern.

The catch: the student can learn the teacher's *shortcuts* instead of its reasoning - which is the reasoning-shortcut problem below.

### 4. Program synthesis

Program synthesis is the problem: given a specification, find a program satisfying it. It is where neurosymbolic ideas were born, because it forces a search over discrete structures guided by a continuous signal.

Four specs, roughly:
- **Examples**: input-output pairs (FlashFill, ARC).
- **A sketch**: the program's structure with holes (Solar-Lezama's sketching, 2008).
- **A grammar + logic**: SyGuS.
- **Natural language**: "write a function that sorts a list" (LLMs).

Four search strategies:
- **Enumerative** (bottom-up, observational equivalence to prune).
- **Version space / deductive** (all programs consistent with examples, pruned as examples arrive - FlashFill).
- **Constraint-based** (SMT over the program's semantics).
- **Neural-guided** (a model proposes the next program or token; the executor filters).

The modern stack usually combines all four: an LLM proposes, an executor tests, a search algorithm branches, and a library of discovered abstractions compresses. DreamCoder is the cleanest small-scale version; AlphaCode and FunSearch are the industrial ones.

### 5. Differentiable programming

Differentiable programming treats a program as a function that can be differentiated. The two mechanisms that matter here:

- **Relaxation**: replace a discrete object with a continuous one so a gradient exists. Fuzzy truth values (LTN), probabilities over atoms (DeepProbLog), provenance scores (Scallop), Gumbel-softmax, Sinkhorn for permutations.
- **Implicit differentiation**: solve an equation exactly (a QP, an ODE, a fixed point), then differentiate the optimality conditions. OptNet and Neural ODE do this; the solver stays exact and the gradient is approximate only through the conditions.

The relaxation gap is the fundamental problem: a gradient through a relaxation optimizes the relaxation, not the original discrete objective. That is why a model can have a low logical loss and still violate the rule at test time - the "almost true" formula is not true.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two ways to put a symbolic step in a gradient pipeline. Left, relaxation: a rule becomes a soft loss, gradients flow, but low loss does not mean the rule is true. Right, implicit differentiation: a solver returns the exact optimum and the gradient comes from the optimality conditions.">
<defs><marker id="r438ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Relax</text>
<text class="h" x="260" y="22">Differentiate</text>
<path class="gr" d="M240,32 V210"/>
<rect class="bx" x="20" y="38" width="200" height="32"/>
<text class="s mono" x="120" y="58" text-anchor="middle">rule: sum = 5</text>
<rect class="bx" x="20" y="92" width="200" height="32"/>
<text class="s mono" x="120" y="112" text-anchor="middle">soft loss (sum − 5)²</text>
<rect class="bxa" x="20" y="146" width="200" height="32"/>
<text class="s mono" x="120" y="166" text-anchor="middle">gradient flows</text>
<path class="ln" d="M120,70 V88" marker-end="url(#r438ba)"/>
<path class="ln" d="M120,124 V142" marker-end="url(#r438ba)"/>
<text class="s m" x="20" y="200">low loss ≠ rule true</text>
<rect class="bx" x="260" y="38" width="200" height="32"/>
<text class="s mono" x="360" y="58" text-anchor="middle">QP / ODE solver</text>
<rect class="bx" x="260" y="92" width="200" height="32"/>
<text class="s mono" x="360" y="112" text-anchor="middle">exact optimum x*</text>
<rect class="bxo" x="260" y="146" width="200" height="32"/>
<text class="s mono" x="360" y="166" text-anchor="middle">implicit gradient</text>
<path class="ln" d="M360,70 V88" marker-end="url(#r438ba)"/>
<path class="ln" d="M360,124 V142" marker-end="url(#r438ba)"/>
<text class="s m" x="260" y="200">exact forward, approximate backward</text>
<text class="s m" x="20" y="234">both put a symbolic step inside a gradient pipeline</text>
</svg>
<figcaption>Relaxation makes the logic soft so gradients flow; implicit differentiation solves exactly and differentiates the optimality conditions. Neither is free.</figcaption>
</figure>


### 6. LLMs as reasoners

A transformer is a neural sequence model. When it writes a chain of thought, it is doing two things at once: computing more steps (each token is another step of computation) and exposing intermediate state to itself. The evidence:

- CoT and self-consistency give large, reproducible gains on math and commonsense benchmarks at scale (GSM8K 17.9 → 56.9 with CoT on PaLM 540B).
- Search over thoughts (ToT) turns generation into deliberate search: 4% → 74% on Game of 24.
- Process supervision improves step-level correctness (78% on the MATH subset).
- But the reasoning is fragile and not necessarily the stated reasoning: GSM-Symbolic drops by up to 65% with a single irrelevant clause; CoT explanations hide the true cause of a prediction (up to 36% drop under bias); Faith and Fate shows a subgraph-matching mechanism rather than a systematic algorithm.
- RL with verifiable rewards (DeepSeek-R1, AlphaProof) shows the model can be trained to reason better *when a checker exists*.

The honest synthesis: LLMs are very good *soft* reasoners and very bad *guaranteed* reasoners. The neurosymbolic fix is to make the checker part of the loop - a solver, an interpreter, a proof assistant - rather than assuming the tokens are a proof.

### 7. Tool use and agents

The architecture is the ReAct loop: thought → action → observation. The LLM is the policy and the tool is the symbolic primitive.

- **Tools as symbols**: a calculator is exact arithmetic; an SMT solver is exact satisfiability; a Python interpreter is exact semantics; a database is exact retrieval. Each tool is a symbol system with a clean interface, and the LLM is a natural-language front end.
- **Toolformer** learns the call policy self-supervised; **MRKL** routes to experts; **WebGPT** grounds answers in browsed pages with citations.
- **Code as Policies** (Liang et al., 2022): the LLM writes robot policy code that calls perception and control primitives. The code is the plan, and it is executable.
- **Voyager** stores skills as code in a library; **Reflexion** stores critiques as text. Both are symbolic memory on top of a neural policy.
- **Benchmarks**: SWE-bench (real GitHub issues), WebArena (a realistic web), GAIA (general assistants with tools). They exist because tool use is where the failures are.
- **Protocols**: function calling and the Model Context Protocol (Anthropic, 2024) standardize how a model discovers and calls tools. MCP is the plumbing that makes the loop portable across tools and vendors.

The agent is a neurosymbolic system whether or not anyone calls it that: the model is the heuristic, and the tools are the trusted kernel.

### 8. Neurosymbolic limitations

- **Symbol grounding.** Symbols from a network are only as meaningful as the network's perception, and a classifier's concept can be right for the wrong reason.
- **Reasoning shortcuts / concept collapse.** A model can satisfy the logical constraints while learning the wrong concepts (e.g. it can predict the sum of two MNIST digits without recognizing the digits). The constraint does not uniquely determine the concepts; the paper on constraint-based analysis formalizes this as a CSP and proves conditions under which the mapping is unique. This is the central failure of differentiable logic.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Two digits, 7 and 3, reach the same sum label 10 in two ways: the true concepts 7 plus 3, or learned concepts 5 plus 5. The label is satisfied in both cases, but the second has the wrong concepts.">
<defs><marker id="r438ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Concept collapse</text>
<rect class="bx" x="20" y="44" width="40" height="40"/>
<text class="mono" x="40" y="69" text-anchor="middle">7</text>
<rect class="bx" x="66" y="44" width="40" height="40"/>
<text class="mono" x="86" y="69" text-anchor="middle">3</text>
<text class="s m" x="63" y="102" text-anchor="middle">images</text>
<path class="ln" d="M110,64 H150" marker-end="url(#r438ca)"/>
<rect class="bxo" x="154" y="44" width="140" height="36"/>
<text class="s mono" x="224" y="66" text-anchor="middle">true: 7 + 3</text>
<path class="ln" d="M294,62 H320" marker-end="url(#r438ca)"/>
<rect class="bxo" x="324" y="44" width="136" height="36"/>
<text class="s mono" x="392" y="66" text-anchor="middle">sum = 10 ✓</text>
<path class="ln" d="M63,84 V126 H150" marker-end="url(#r438ca)"/>
<rect class="bxw" x="154" y="130" width="140" height="36"/>
<text class="s mono" x="224" y="152" text-anchor="middle">learned: 5 + 5</text>
<path class="ln" d="M294,148 H320" marker-end="url(#r438ca)"/>
<rect class="bxw" x="324" y="130" width="136" height="36"/>
<text class="s mono" x="392" y="152" text-anchor="middle">sum = 10 ✓</text>
<text class="s wa" x="20" y="200">same label, wrong concepts</text>
<text class="s m" x="20" y="222">the constraint does not pin the symbols</text>
</svg>
<figcaption>The sum constraint is satisfied by both concept sets, so a model can learn 5 + 5 instead of 7 + 3 - the logic alone does not force the right symbols.</figcaption>
</figure>

- **The relaxation gap.** Soft logic is not logic. Low loss does not imply satisfaction.
- **Inference complexity.** Exact inference in probabilistic logic is weighted model counting, #P-hard in general. DeepProbLog relies on knowledge compilation; ASP enumeration is exponential in the worst case. Scalability is a fundamental limit, not an engineering detail.
- **Brittleness (the symbolic half).** Hand-written rules miss exceptions; knowledge bases age; expert systems were the first warning.
- **The knowledge acquisition bottleneck.** Cyc is the measured version: started in 1984, about 1M axioms in 1994, about 24.5M axioms and 1.5M terms by 2017, after $60M and 600 person-years by 2002. Hand-coding common sense does not scale on its own.
- **Unfaithful or shallow LLM reasoning.** The chain of thought is not proof, and may not be why the answer came out (GSM-Symbolic, Turpin, Faith and Fate).
- **Evaluation.** Benchmarks leak into training data; a model can pass GSM8K by pattern matching. Symbolic verification is the only benchmark that cannot be gamed by memorization, which is exactly why Lean/Isabelle are used.
- **Two failure modes, one system.** The interface between the components adds its own bugs: the perception can be wrong, the reasoner can be right, and the pipeline can blame the wrong one.

## Numbers worth remembering

| Number | What it is | Source |
|---|---|---|
| 1976 | Physical symbol system hypothesis | Newell & Simon |
| 1984 | Cyc started | Lenat / Cycorp |
| ~24.5M | Cyc axioms by 2017 (1M in 1994) | Cyc project reports |
| 17.9 → 56.9 | GSM8K %, PaLM 540B, standard → CoT | Wei et al. 2022 |
| +17.9 | GSM8K gain from self-consistency over CoT | Wang et al. 2022 |
| 4% → 74% | Game of 24, CoT → Tree of Thoughts (GPT-4) | Yao et al. 2023 |
| up to 65% | GSM-Symbolic accuracy drop from one irrelevant clause | Mirzadeh et al. 2024 |
| up to 36% | Accuracy drop under hidden bias in CoT | Turpin et al. 2023 |
| 78% | MATH subset, process-supervised model | Lightman et al. 2023 |
| 100% | DeepProbLog on Forth addition and sorting | Manhaeve et al. 2018 |
| 96-97% | DeepProbLog on word-algebra problems | Manhaeve et al. 2018 |
| 25/30 | AlphaGeometry olympiad geometry problems (previous best 10) | Trinh et al. 2024 |
| 3/5 | IMO 2024 non-geometry problems solved by AlphaProof | Nature 2025 |

## What is still open

- **Can a network learn systematic reasoning from data alone?** Faith and Fate and GSM-Symbolic say not reliably; RL with verifiable rewards says partly, with a checker.
- **What is the right interface between the two halves?** Atoms and probabilities (DeepProbLog), a semiring (Scallop), a loss (LTN), a program (DreamCoder), or a tool call (agents). There is no consensus.
- **How do you evaluate the combination?** Accuracy on a benchmark can hide a reasoning shortcut. You need out-of-distribution variants, proof checking, and concept-level evaluation.
- **Does the LLM make the symbolic part obsolete?** No: the LLM is the heuristic and the solver is the guarantee. The evidence (unfaithful CoT, GSM-Symbolic, AlphaProof) says the checker is what makes reasoning reliable.
- **Where is the next win?** The pattern that works is `LLM proposes, verifier disposes`. That is program synthesis with a natural-language prior, and it is the shape of every reliable agent.

## Sources

- Newell & Simon, *Computer Science as Empirical Inquiry: Symbols and Search*, CACM 19(3), 1976. https://doi.org/10.1145/360018.360022
- Harnad, *The Symbol Grounding Problem*, Physica D 42, 1990. https://doi.org/10.1016/0167-2789(90)90087-6 · https://www.scholarpedia.org/article/Symbol_grounding_problem
- Fodor & Pylyshyn, *Connectionism and cognitive architecture: A critical analysis*, Cognition 28, 1988. https://doi.org/10.1016/0010-0277(88)90031-5
- Garcez & Lamb, *Neurosymbolic AI: The 3rd Wave*, 2020. https://arxiv.org/abs/2012.05876
- Kautz, *The Third AI Summer*, AI Magazine 43(1), 2022. https://doi.org/10.1002/aaai.12036
- Lenat, *CYC: A large-scale investment in knowledge infrastructure*, CACM 1995. https://doi.org/10.1145/219717.219745
- Manhaeve et al., *DeepProbLog: Neural Probabilistic Logic Programming*, NeurIPS 2018. https://arxiv.org/abs/1805.10872
- Badreddine et al., *Logic Tensor Networks*, 2022. https://arxiv.org/abs/2012.13635
- Li, Huang & Naik, *Scallop: A Language for Neurosymbolic Programming*, 2023. https://arxiv.org/abs/2304.04812
- Yang, Ishay & Lee, *NeurASP: Embracing Neural Networks into Answer Set Programming*, IJCAI 2020. https://arxiv.org/abs/2307.07700
- Xu et al., *A Semantic Loss Function for Deep Learning with Symbolic Knowledge*, 2018. https://arxiv.org/abs/1711.11157
- Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, 2022. https://arxiv.org/abs/2201.11903
- Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*, ICLR 2023. https://arxiv.org/abs/2203.11171
- Yao et al., *Tree of Thoughts*, NeurIPS 2023. https://arxiv.org/abs/2305.10601
- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*, ICLR 2023. https://arxiv.org/abs/2210.03629
- Schick et al., *Toolformer*, 2023. https://arxiv.org/abs/2302.04761
- Karpas et al., *MRKL Systems*, 2022. https://arxiv.org/abs/2205.00445
- Nakano et al., *WebGPT*, 2021. https://arxiv.org/abs/2112.09332
- Liang et al., *Code as Policies*, 2022. https://arxiv.org/abs/2209.07753
- Wang et al., *Voyager*, 2023. https://arxiv.org/abs/2305.16291
- Shinn et al., *Reflexion*, 2023. https://arxiv.org/abs/2303.11366
- Jimenez et al., *SWE-bench*, ICLR 2024. https://arxiv.org/abs/2310.06770
- Zhou et al., *WebArena*, 2023. https://arxiv.org/abs/2307.13854
- Mialon et al., *GAIA*, 2023. https://arxiv.org/abs/2311.12983
- Gulwani, *Automating string processing in spreadsheets using input-output examples*, POPL 2011. https://doi.org/10.1145/1926385.1926423
- Alur et al., *Syntax-guided synthesis*, 2013. https://arxiv.org/abs/1405.5590
- Ellis et al., *DreamCoder*, 2021. https://arxiv.org/abs/2006.08381
- Li et al., *AlphaCode*, Science 2022. https://arxiv.org/abs/2203.07814
- Romera-Paredes et al., *Mathematical discoveries from program search with large language models*, Nature 2024. https://doi.org/10.1038/s41586-023-06924-6
- Chen et al., *Neural Ordinary Differential Equations*, NeurIPS 2018. https://arxiv.org/abs/1806.07366
- Amos & Kolter, *OptNet*, ICML 2017. https://arxiv.org/abs/1703.00443
- Cuturi, *Sinkhorn Distances: Lightspeed Computation of Optimal Transport*, NeurIPS 2013. https://arxiv.org/abs/1306.0895
- Trinh et al., *Solving olympiad geometry without human demonstrations*, Nature 2024. https://doi.org/10.1038/s41586-023-06747-5
- *Olympiad-level formal mathematical reasoning with reinforcement learning* (AlphaProof), Nature 2025/2026. https://doi.org/10.1038/s41586-025-09833-y
- Dziri et al., *Faith and Fate*, 2023. https://arxiv.org/abs/2305.18654
- Mirzadeh et al., *GSM-Symbolic*, 2024. https://arxiv.org/abs/2410.05229
- Turpin et al., *Language Models Don't Always Say What They Think*, NeurIPS 2023. https://arxiv.org/abs/2305.04388
- Lightman et al., *Let's Verify Step by Step*, 2023. https://arxiv.org/abs/2305.20050
- Guo et al., *DeepSeek-R1*, 2025. https://arxiv.org/abs/2501.12948
- Yang et al., *LeanDojo*, NeurIPS 2023. https://arxiv.org/abs/2306.15626
