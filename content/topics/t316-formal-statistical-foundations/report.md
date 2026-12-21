# 316 — Formal and statistical foundations

**Part:** 08 NLP & Applications > Classical Linguistics: Formal Language, Syntax, Semantics, Discourse > Formal and statistical foundations
**Status:** done
**Started:** 2026-12-22
**Method:** primary sources → notes → report. This section has no long read of its own, so the notes come from the sources listed at the end.

## What we are looking at

Three pre-neural tools that still run inside almost every NLP system:

1. **Finite-state automata and transducers (FSA/FST)** — the machinery behind regular expressions, tokenizers, morphological analyzers, spell checkers and the decoding graph of a speech recognizer.
2. **Edit distance (Levenshtein)** — the smallest number of insertions, deletions and substitutions that turn one string into another. It scores spelling corrections, fuzzy matches, OCR output, speech hypotheses and biological alignments.
3. **N-gram language models with smoothing** — a Markov model over the last n−1 words, with Kneser-Ney smoothing as its best-known estimator.

They belong together because they are the same kind of object. A regular expression is a **weighted acceptor**; edit distance is a **weighted transducer**; an n-gram model is a **weighted acceptor** again. Composition glues them: a spelling corrector is an edit-distance transducer composed with a dictionary acceptor and a language model. A speech recognizer is the composition H ∘ C ∘ L ∘ G, where G is exactly an n-gram model. This is the "formal and statistical foundations" of classical NLP in one sentence.

## 1. Formal language theory

### 1.1 Languages, grammars and the Chomsky hierarchy

An **alphabet** Σ is a finite set of symbols. Σ* is the set of all finite strings over it (including the empty string ε). A **language** L is any subset of Σ*. A **grammar** G = (V, Σ, R, S) has nonterminals V, terminals Σ, rewrite rules R and a start symbol S; it generates L(G) = {w ∈ Σ* : S ⇒* w}. The same language can be described by a **generator** (a grammar) or by a **recognizer** (an automaton that accepts exactly its strings).

Chomsky (1956, "Three models for the description of language"; 1959, "On certain formal properties of grammars") arranged grammars into four classes. The modern form is:

| Type | Language | Grammar rule shape | Recognizing machine |
|---|---|---|---|
| 3 | Regular | A → a, A → aB (right-linear) | Finite-state automaton |
| 2 | Context-free | A → α | Pushdown automaton (stack) |
| 1 | Context-sensitive | αAβ → αγβ | Linear-bounded Turing machine |
| 0 | Recursively enumerable | γ → α | Turing machine |

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The Chomsky hierarchy as four stacked levels: regular, context-free, context-sensitive, recursively enumerable, with more memory at each step down.">
<text class="h" x="16" y="20">Chomsky hierarchy</text>
<text class="s m" x="464" y="20" text-anchor="end">more memory downwards</text>
<rect class="bxa" x="16" y="34" width="448" height="48" rx="6"/>
<text class="h" x="28" y="55">Type 3 · Regular</text>
<text class="s m" x="452" y="55" text-anchor="end">memory: none</text>
<text class="s" x="28" y="72">regex, finite automaton, lexicon, tokenizer</text>
<text class="s m" x="240" y="97" text-anchor="middle">⊂</text>
<rect class="bx" x="16" y="102" width="448" height="48" rx="6"/>
<text class="h" x="28" y="123">Type 2 · Context-free</text>
<text class="s m" x="452" y="123" text-anchor="end">memory: stack</text>
<text class="s" x="28" y="140">CFG, parser, balanced brackets</text>
<text class="s m" x="240" y="165" text-anchor="middle">⊂</text>
<rect class="bx" x="16" y="170" width="448" height="48" rx="6"/>
<text class="h" x="28" y="191">Type 1 · Context-sensitive</text>
<text class="s m" x="452" y="191" text-anchor="end">memory: bounded tape</text>
<text class="s" x="28" y="208">linear-bounded Turing machine</text>
<text class="s m" x="240" y="233" text-anchor="middle">⊂</text>
<rect class="bx" x="16" y="238" width="448" height="48" rx="6"/>
<text class="h" x="28" y="259">Type 0 · Recursively enumerable</text>
<text class="s m" x="452" y="259" text-anchor="end">memory: tape</text>
<text class="s" x="28" y="276">Turing machine</text>
</svg>
<figcaption>Each level contains the one above it; each step down adds a kind of unbounded memory: none, a stack, an input-bounded tape, a full tape.</figcaption>
</figure>

Each class properly contains the one above it: regular ⊂ context-free ⊂ context-sensitive ⊂ recursively enumerable. The canonical examples are aⁿ (regular), aⁿbⁿ (context-free), aⁿbⁿcⁿ (context-sensitive), and the set of terminating Turing machines (recursively enumerable).

Why an NLP person should care:

- **Regular** languages are exactly what finite-state machines, regular expressions and transducers can do. Tokenization, lexicons, normalization and morphology live here.
- **Context-free** grammars are the backbone of constituency parsing (CKY, Earley). A CFG can match balanced parentheses, which a finite automaton cannot.
- **Natural language is not regular.** English allows center embedding ("the rat the cat chased ran"), which nests without bound; a pumping-lemma argument shows that a language like aⁿbⁿ is not regular, and English contains a copy of it (Chomsky 1957, *Syntactic Structures*).
- **Natural language is probably not context-free either.** Shieber (1985, "Evidence against the context-freeness of natural language") showed that cross-serial dependencies in Swiss German require a copy language aⁿbᵐcⁿdᵐ, which is not context-free. Mildly context-sensitive formalisms (TAG, CCG) are the usual response.

The hierarchy is a map of *memory*, not of intelligence: each step up adds a kind of unbounded memory (none → stack → input-bounded tape → tape).

### 1.2 Finite-state automata

A deterministic finite automaton (DFA) is a 5-tuple (Q, Σ, δ, q₀, F): states, alphabet, transition function δ: Q×Σ → Q, start state, accepting states. It accepts w if the unique path labeled w ends in F. A nondeterministic finite automaton (NFA) replaces δ with a relation into sets of states (or allows ε-transitions); it accepts if *some* path ends in F.

The central theorem is **Kleene's theorem**: the languages defined by regular expressions, accepted by NFAs and accepted by DFAs are the same class (Kleene 1956, "Representation of events in nerve nets and finite automata"). The constructive proofs are the ones every NLP engineer uses daily:

- **Regex → NFA:** Thompson's construction (Thompson 1968, "Programming techniques: Regular expression search algorithm"), the idea behind `grep`.
- **NFA → DFA:** subset construction, where each DFA state is a *set* of NFA states. In the worst case this is 2ⁿ states, which is why regex engines keep the NFA around and simulate it when needed.
- **DFA → minimal DFA:** Hopcroft's algorithm runs in O(n log n) (Hopcroft 1971).

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="One regular language seen as four equivalent objects: regular expression, NFA, DFA and minimal DFA, with the conversion between each.">
<defs><marker id="r316sta" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="30" width="150" height="44" rx="6"/>
<text class="h" x="95" y="57" text-anchor="middle">Regular expression</text>
<rect class="bx" x="310" y="30" width="150" height="44" rx="6"/>
<text class="h" x="385" y="57" text-anchor="middle">NFA</text>
<rect class="bx" x="310" y="130" width="150" height="44" rx="6"/>
<text class="h" x="385" y="157" text-anchor="middle">DFA</text>
<rect class="bx" x="20" y="130" width="150" height="44" rx="6"/>
<text class="h" x="95" y="157" text-anchor="middle">minimal DFA</text>
<path class="ln" d="M170,52 H310" marker-end="url(#r316sta)"/>
<text class="s m" x="240" y="44" text-anchor="middle">Thompson</text>
<path class="ln" d="M385,74 V130" marker-end="url(#r316sta)"/>
<text class="s m" x="396" y="98">subset</text>
<text class="s m" x="396" y="114">≤ 2ⁿ states</text>
<path class="ln" d="M310,152 H170" marker-end="url(#r316sta)"/>
<text class="s m" x="240" y="144" text-anchor="middle">Hopcroft</text>
<text class="s m" x="240" y="170" text-anchor="middle">O(n log n)</text>
<path class="ln" d="M95,130 V74" marker-end="url(#r316sta)"/>
<text class="s m" x="106" y="98">state</text>
<text class="s m" x="106" y="114">elimination</text>
</svg>
<figcaption>Kleene's theorem: one regular language, four equivalent descriptions, and the constructions that convert between them.</figcaption>
</figure>

Regular languages are closed under union, intersection, complement, concatenation, star and reversal. Intersection and complement are the product construction: run two automata side by side, or flip accepting states. This closure is why you can express "tokens that match this pattern but not that one" as one automaton.

**Limits.** The pumping lemma for regular languages: if L is regular, there is a p such that every w ∈ L with |w| ≥ p can be split w = xyz with |xy| ≤ p, |y| ≥ 1, and xyⁱz ∈ L for every i ≥ 0. For L = {aⁿbⁿ}, take w = aᵖbᵖ; pumping y in the a-run gives more a's than b's → contradiction. A finite automaton has finite memory, so it cannot count unboundedly.

**In NLP:** lexical analyzers and regex tokenizers, finite lexicons stored as tries, text normalization rules, valid-word acceptors in spell checkers, and the "regular" layer of every grammar.

### 1.3 Finite-state transducers

An FST is a finite automaton with two tapes. Formally, a transducer is a 6-tuple (Q, Σ, Γ, I, F, δ) with transitions carrying an input label a ∈ Σ ∪ {ε} and an output label b ∈ Γ ∪ {ε}. It defines a **relation** between strings, not just a set: x [T] y means some path from an initial to a final state reads x and writes y. Relations realized this way are **rational relations**; when the relation is a partial function it is a **rational function** (one output per input).

A **weighted FST** adds a weight to every transition from a semiring. With the tropical semiring (min, +) weights are costs and the FST finds the cheapest path; with the log semiring they are negative log-probabilities and the FST is a probabilistic model. The theory is in Mohri (1997, "Finite-State Transducers in Language and Speech Processing", *Computational Linguistics* 23(2)).

The operations that matter:

- **union, concatenation, Kleene star** (same as for automata, on the path languages);
- **composition** T₁ ∘ T₂: feed the output of T₁ into the input of T₂. This is the workhorse: a cascade of small rule transducers collapses into one big transducer with no intermediate strings;
- **projection** π₁/π₂ to the input or output side, which turns an FST into an FSA;
- **determinization**: possible for acceptors and for some transducers (the *twins property* decides), but not all; some transducers have no equivalent deterministic form (Mohri 1997; Allauzen & Mohri 2003);
- **minimization, epsilon removal, weight pushing**: the optimizations that make the composed graph small enough to run.

**Why this is the classical NLP toolkit.** Context-dependent rewrite rules of the form a → b / c _ d are exactly the kind of thing phonology needs. Kaplan & Kay (1994, "Regular models of phonological rule systems", *Computational Linguistics* 20(3)) showed that such rules compile to finite-state transducers when the rule is applied non-recursively. Koskenniemi's two-level morphology (1983) uses transducers to map surface forms to lexical forms ("cats" ↔ "cat +N +Pl") and back; HFST and Foma are the open-source toolkits that still do this for hundreds of languages.

The speech-recognition decoding graph is the other big one. In the standard recipe (Mohri, Pereira & Riley 2002; Kaldi's docs), the search graph is

H ∘ C ∘ L ∘ G

where H maps HMM transition-ids to context-dependent phones, C handles phonetic context, L is the lexicon (phones → words), and G is the language model (words → probability). Composition turns four understandable pieces into one optimized weighted transducer, and shortest-path search over it is decoding. G is a weighted acceptor, which is exactly the n-gram model of section 3.

<figure class="dg">
<svg viewBox="0 0 500 220" role="img" aria-label="The four pieces of a speech decoding graph, H, C, L and G, composed into one weighted FST whose shortest path is the transcript.">
<defs><marker id="r316hca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="20">Speech decoding graph</text>
<rect class="bxa" x="10" y="32" width="102" height="42" rx="6"/>
<text class="h" x="61" y="58" text-anchor="middle">H</text>
<text class="l" x="127" y="59" text-anchor="middle">∘</text>
<rect class="bxa" x="132" y="32" width="102" height="42" rx="6"/>
<text class="h" x="183" y="58" text-anchor="middle">C</text>
<text class="l" x="249" y="59" text-anchor="middle">∘</text>
<rect class="bxa" x="254" y="32" width="102" height="42" rx="6"/>
<text class="h" x="305" y="58" text-anchor="middle">L</text>
<text class="l" x="371" y="59" text-anchor="middle">∘</text>
<rect class="bxa" x="376" y="32" width="102" height="42" rx="6"/>
<text class="h" x="427" y="58" text-anchor="middle">G</text>
<text class="s m" x="61" y="92" text-anchor="middle">HMM → triphone</text>
<text class="s m" x="183" y="92" text-anchor="middle">triphone → phone</text>
<text class="s m" x="305" y="92" text-anchor="middle">phone → word</text>
<text class="s m" x="427" y="92" text-anchor="middle">word → P</text>
<path class="ln" d="M250,100 V126" marker-end="url(#r316hca)"/>
<text class="s m" x="260" y="118">compose</text>
<rect class="bx" x="10" y="128" width="468" height="50" rx="6"/>
<text class="h" x="244" y="149" text-anchor="middle">one weighted FST</text>
<text class="s m" x="244" y="167" text-anchor="middle">determinize · minimize · push weights</text>
<text class="s m" x="244" y="203" text-anchor="middle">shortest path through it = most likely transcript</text>
</svg>
<figcaption>Composition turns four small, understandable transducers into one optimized graph; decoding is a shortest-path search over it.</figcaption>
</figure>

### 1.4 Where the finite-state view stops

Finite-state models cannot count unboundedly, cannot enforce unbounded agreement, and cannot do general recursion. Pushdown automata (CFG) add a stack; linear-bounded automata add an input-bounded tape. For NLP, the practical lesson is: push as much as possible into the finite-state layer (it is fast, composable and optimizable), and use a parser or a neural model only for what genuinely needs more than a stack of memory.

## 2. Edit distance and Levenshtein

### 2.1 Definition

The **Levenshtein distance** between strings a and b is the minimum number of single-symbol insertions, deletions and substitutions that turn a into b (Levenshtein 1965, "Binary codes capable of correcting deletions, insertions, and reversals", *Doklady Akademii Nauk SSSR* 163(4); English translation *Soviet Physics Doklady* 10(8), 1966). Example: kitten → sitting is 3 (k→s, e→i, insert g).

With unit costs it is a **metric**: d(a,b) ≥ 0, d(a,b) = 0 iff a = b, d(a,b) = d(b,a), and the triangle inequality. Bounds: |m − n| ≤ d(a,b) ≤ max(m,n); Hamming distance bounds it from above when the lengths are equal.

### 2.2 The dynamic program

Let D[i][j] be the distance between the first i symbols of a and the first j of b. Then

```
D[0][j] = j,  D[i][0] = i
D[i][j] = min(D[i-1][j]   + 1,                 # delete a_i
             D[i][j-1]   + 1,                 # insert b_j
             D[i-1][j-1] + (a_i != b_j))      # match or substitute
```

and the answer is D[m][n]. The optimal substructure argument: an optimal edit script for the prefixes ends with one of the three last operations, so one of the three cases is optimal. Wagner & Fischer (1974, "The string-to-string correction problem", *J. ACM* 21(1)) gave this quadratic formulation.

<figure class="dg">
<svg viewBox="0 0 400 270" role="img" aria-label="Levenshtein table for kitten to sitting: seven rows and eight columns of numbers, the main diagonal highlighted, ending at 3.">
<text class="s mono m" x="64" y="22" text-anchor="middle">s</text>
<text class="s mono m" x="104" y="22" text-anchor="middle">i</text>
<text class="s mono m" x="144" y="22" text-anchor="middle">t</text>
<text class="s mono m" x="184" y="22" text-anchor="middle">t</text>
<text class="s mono m" x="224" y="22" text-anchor="middle">i</text>
<text class="s mono m" x="264" y="22" text-anchor="middle">n</text>
<text class="s mono m" x="304" y="22" text-anchor="middle">g</text>
<text class="s mono m" x="38" y="79" text-anchor="end">k</text>
<text class="s mono m" x="38" y="109" text-anchor="end">i</text>
<text class="s mono m" x="38" y="139" text-anchor="end">t</text>
<text class="s mono m" x="38" y="169" text-anchor="end">t</text>
<text class="s mono m" x="38" y="199" text-anchor="end">e</text>
<text class="s mono m" x="38" y="229" text-anchor="end">n</text>
<rect class="gr" x="44" y="30" width="40" height="30"/><rect class="bxa" x="45" y="31" width="38" height="28" rx="3"/><text class="s mono" x="64" y="49" text-anchor="middle">0</text>
<rect class="gr" x="84" y="30" width="40" height="30"/><text class="s mono" x="104" y="49" text-anchor="middle">1</text>
<rect class="gr" x="124" y="30" width="40" height="30"/><text class="s mono" x="144" y="49" text-anchor="middle">2</text>
<rect class="gr" x="164" y="30" width="40" height="30"/><text class="s mono" x="184" y="49" text-anchor="middle">3</text>
<rect class="gr" x="204" y="30" width="40" height="30"/><text class="s mono" x="224" y="49" text-anchor="middle">4</text>
<rect class="gr" x="244" y="30" width="40" height="30"/><text class="s mono" x="264" y="49" text-anchor="middle">5</text>
<rect class="gr" x="284" y="30" width="40" height="30"/><text class="s mono" x="304" y="49" text-anchor="middle">6</text>
<rect class="gr" x="324" y="30" width="40" height="30"/><text class="s mono" x="344" y="49" text-anchor="middle">7</text>
<rect class="gr" x="44" y="60" width="40" height="30"/><text class="s mono" x="64" y="79" text-anchor="middle">1</text>
<rect class="gr" x="84" y="60" width="40" height="30"/><rect class="bxa" x="85" y="61" width="38" height="28" rx="3"/><text class="s mono" x="104" y="79" text-anchor="middle">1</text>
<rect class="gr" x="124" y="60" width="40" height="30"/><text class="s mono" x="144" y="79" text-anchor="middle">2</text>
<rect class="gr" x="164" y="60" width="40" height="30"/><text class="s mono" x="184" y="79" text-anchor="middle">3</text>
<rect class="gr" x="204" y="60" width="40" height="30"/><text class="s mono" x="224" y="79" text-anchor="middle">4</text>
<rect class="gr" x="244" y="60" width="40" height="30"/><text class="s mono" x="264" y="79" text-anchor="middle">5</text>
<rect class="gr" x="284" y="60" width="40" height="30"/><text class="s mono" x="304" y="79" text-anchor="middle">6</text>
<rect class="gr" x="324" y="60" width="40" height="30"/><text class="s mono" x="344" y="79" text-anchor="middle">7</text>
<rect class="gr" x="44" y="90" width="40" height="30"/><text class="s mono" x="64" y="109" text-anchor="middle">2</text>
<rect class="gr" x="84" y="90" width="40" height="30"/><text class="s mono" x="104" y="109" text-anchor="middle">2</text>
<rect class="gr" x="124" y="90" width="40" height="30"/><rect class="bxa" x="125" y="91" width="38" height="28" rx="3"/><text class="s mono" x="144" y="109" text-anchor="middle">1</text>
<rect class="gr" x="164" y="90" width="40" height="30"/><text class="s mono" x="184" y="109" text-anchor="middle">2</text>
<rect class="gr" x="204" y="90" width="40" height="30"/><text class="s mono" x="224" y="109" text-anchor="middle">3</text>
<rect class="gr" x="244" y="90" width="40" height="30"/><text class="s mono" x="264" y="109" text-anchor="middle">4</text>
<rect class="gr" x="284" y="90" width="40" height="30"/><text class="s mono" x="304" y="109" text-anchor="middle">5</text>
<rect class="gr" x="324" y="90" width="40" height="30"/><text class="s mono" x="344" y="109" text-anchor="middle">6</text>
<rect class="gr" x="44" y="120" width="40" height="30"/><text class="s mono" x="64" y="139" text-anchor="middle">3</text>
<rect class="gr" x="84" y="120" width="40" height="30"/><text class="s mono" x="104" y="139" text-anchor="middle">3</text>
<rect class="gr" x="124" y="120" width="40" height="30"/><text class="s mono" x="144" y="139" text-anchor="middle">2</text>
<rect class="gr" x="164" y="120" width="40" height="30"/><rect class="bxa" x="165" y="121" width="38" height="28" rx="3"/><text class="s mono" x="184" y="139" text-anchor="middle">1</text>
<rect class="gr" x="204" y="120" width="40" height="30"/><text class="s mono" x="224" y="139" text-anchor="middle">2</text>
<rect class="gr" x="244" y="120" width="40" height="30"/><text class="s mono" x="264" y="139" text-anchor="middle">3</text>
<rect class="gr" x="284" y="120" width="40" height="30"/><text class="s mono" x="304" y="139" text-anchor="middle">4</text>
<rect class="gr" x="324" y="120" width="40" height="30"/><text class="s mono" x="344" y="139" text-anchor="middle">5</text>
<rect class="gr" x="44" y="150" width="40" height="30"/><text class="s mono" x="64" y="169" text-anchor="middle">4</text>
<rect class="gr" x="84" y="150" width="40" height="30"/><text class="s mono" x="104" y="169" text-anchor="middle">4</text>
<rect class="gr" x="124" y="150" width="40" height="30"/><text class="s mono" x="144" y="169" text-anchor="middle">3</text>
<rect class="gr" x="164" y="150" width="40" height="30"/><text class="s mono" x="184" y="169" text-anchor="middle">2</text>
<rect class="gr" x="204" y="150" width="40" height="30"/><rect class="bxa" x="205" y="151" width="38" height="28" rx="3"/><text class="s mono" x="224" y="169" text-anchor="middle">1</text>
<rect class="gr" x="244" y="150" width="40" height="30"/><text class="s mono" x="264" y="169" text-anchor="middle">2</text>
<rect class="gr" x="284" y="150" width="40" height="30"/><text class="s mono" x="304" y="169" text-anchor="middle">3</text>
<rect class="gr" x="324" y="150" width="40" height="30"/><text class="s mono" x="344" y="169" text-anchor="middle">4</text>
<rect class="gr" x="44" y="180" width="40" height="30"/><text class="s mono" x="64" y="199" text-anchor="middle">5</text>
<rect class="gr" x="84" y="180" width="40" height="30"/><text class="s mono" x="104" y="199" text-anchor="middle">5</text>
<rect class="gr" x="124" y="180" width="40" height="30"/><text class="s mono" x="144" y="199" text-anchor="middle">4</text>
<rect class="gr" x="164" y="180" width="40" height="30"/><text class="s mono" x="184" y="199" text-anchor="middle">3</text>
<rect class="gr" x="204" y="180" width="40" height="30"/><text class="s mono" x="224" y="199" text-anchor="middle">2</text>
<rect class="gr" x="244" y="180" width="40" height="30"/><rect class="bxa" x="245" y="181" width="38" height="28" rx="3"/><text class="s mono" x="264" y="199" text-anchor="middle">2</text>
<rect class="gr" x="284" y="180" width="40" height="30"/><text class="s mono" x="304" y="199" text-anchor="middle">3</text>
<rect class="gr" x="324" y="180" width="40" height="30"/><text class="s mono" x="344" y="199" text-anchor="middle">4</text>
<rect class="gr" x="44" y="210" width="40" height="30"/><text class="s mono" x="64" y="229" text-anchor="middle">6</text>
<rect class="gr" x="84" y="210" width="40" height="30"/><text class="s mono" x="104" y="229" text-anchor="middle">6</text>
<rect class="gr" x="124" y="210" width="40" height="30"/><text class="s mono" x="144" y="229" text-anchor="middle">5</text>
<rect class="gr" x="164" y="210" width="40" height="30"/><text class="s mono" x="184" y="229" text-anchor="middle">4</text>
<rect class="gr" x="204" y="210" width="40" height="30"/><text class="s mono" x="224" y="229" text-anchor="middle">3</text>
<rect class="gr" x="244" y="210" width="40" height="30"/><text class="s mono" x="264" y="229" text-anchor="middle">3</text>
<rect class="gr" x="284" y="210" width="40" height="30"/><rect class="bxa" x="285" y="211" width="38" height="28" rx="3"/><text class="s mono" x="304" y="229" text-anchor="middle">2</text>
<rect class="gr" x="324" y="210" width="40" height="30"/><rect class="bxo" x="325" y="211" width="38" height="28" rx="3"/><text class="s mono" x="344" y="229" text-anchor="middle">3</text>
</svg>
<figcaption>The table for kitten → sitting: rows are prefixes of kitten, columns of sitting, each cell is the cheapest of up + 1, left + 1 and diagonal + mismatch, and the bottom-right cell is 3.</figcaption>
</figure>

Complexity: O(mn) time. Space is O(mn) for the full table, but only two rows are needed for the distance, so O(min(m,n)) memory; recovering the edit script needs the full table or Hirschberg's divide-and-conquer trick (Hirschberg 1975, *CACM* 18(6)), which gets both in O(mn) time and O(min(m,n)) space.

### 2.3 The family of variants

- **Weighted edit distance**: different costs for insertion, deletion, substitution, possibly a full substitution matrix and affine gap penalties. Needleman–Wunsch (1970) is global alignment with scores; Smith–Waterman (1981) is local alignment (reset negative cells to zero, trace back from the maximum).
- **Damerau–Levenshtein**: add adjacent transposition (Damerau 1964, *CACM* 7(3)). The simple "optimal string alignment" version forbids editing a substring twice and is not a metric; the true Damerau–Levenshtein distance needs a more careful algorithm (Lowrance & Wagner 1975).
- **LCS distance**: only insertions and deletions; equals m + n − 2·LCS.
- **Hamming distance**: substitutions only, equal lengths.
- **Jaro / Jaro–Winkler**: a matching-window score, not a metric (no triangle inequality), popular for short names and record linkage.
- **Normalized edit distance**: divide the cost by the length of the alignment path, in [0,1], used by WER-like metrics.

### 2.4 Faster and smarter

- **Banded / distance-sensitive DP**: if the distance is at most s, only the diagonal band of width 2s+1 can matter. Ukkonen (1985, "Algorithms for approximate string matching", *Information and Control* 64) gives O(s·min(m,n)) algorithms, exact and much faster for near matches.
- **Bit-parallel**: Myers (1999, "A fast bit-vector algorithm for approximate string matching based on dynamic programming", *J. ACM* 46(3)) packs one DP row into machine-word bits, giving O(⌈m/w⌉·n) with w-bit words. This is the algorithm behind `agrep`-style tools and many fuzzy matchers.
- **Levenshtein automata**: for a fixed pattern w and threshold k, build a DFA that accepts exactly the strings within distance k of w. Schulz & Mihov (2002, *IJDAR* 5(1)) gave the construction (O(|w|) for fixed k), and Lucene uses it for `FuzzyQuery`: intersect the automaton with the term dictionary instead of scoring every term. This is the Levenshtein transducer view of edit distance, and it is why fuzzy search in a search engine is fast.
- **Four Russians**: O(nm / log n) for the table (Masek & Paterson 1980).
- **Lower bound**: Backurs & Indyk (2015) showed that an O(n^(2−ε)) exact algorithm would falsify the Strong Exponential Time Hypothesis. Quadratic is essentially the price of exactness in the general case.

### 2.5 Uses in NLP

- **Spelling correction**: the noisy-channel model P(c|w) ∝ P(c)·P(w|c), where the error model is an edit-distance distribution and the language model is an n-gram (Norvig 2007; Brill & Moore 2000). Real systems use a Levenshtein automaton or a SymSpell-style index to avoid enumerating candidates.
- **Fuzzy search and record linkage**: names, addresses, vendor records; Jaro–Winkler or normalized Levenshtein as a feature.
- **Speech recognition**: word error rate WER = (S + D + I) / N, the word-level edit distance divided by the number of reference words. It can exceed 1 when there are many insertions.
- **MT evaluation**: TER (translation edit rate) is edit distance with shifts; chrF uses character n-gram overlap.
- **OCR post-correction**, **diff** (Myers' O(ND) algorithm, 1986), **bioinformatics** (alignment), **dialectometry** (phonetic transcriptions).

**Gotcha:** "character" is not defined for Unicode. Edit distance over bytes, UTF-16 code units, code points and grapheme clusters gives different numbers. Normalize (NFC/NFD) and pick a unit before comparing.

## 3. N-gram language models and smoothing

### 3.1 The model

A language model assigns a probability to a string. By the chain rule

P(w₁ … wₘ) = ∏ᵢ P(wᵢ | w₁ … wᵢ₋₁)

and the n-gram assumption truncates the history to the last n−1 words:

P(wᵢ | w₁ … wᵢ₋₁) ≈ P(wᵢ | wᵢ₋ₙ₊₁ … wᵢ₋₁).

The maximum-likelihood estimate is the count ratio

P(wᵢ | h) = c(h, wᵢ) / c(h).

Practical details: add ⟨s⟩/⟨/s⟩ boundary tokens (and pad with n−1 start tokens for a trigram), map rare words to ⟨unk⟩, and work in log space (sum of logs instead of a product underflowing). Shannon (1948, 1951) used n-gram approximations of English in the founding information-theory papers; the model is a Markov chain of order n−1.

### 3.2 Perplexity

Perplexity is the standard intrinsic metric:

PP = b^(−(1/N) Σᵢ log_b q(wᵢ)) = (∏ᵢ q(wᵢ))^(−1/N)

i.e. the exponentiated average negative log-likelihood (cross-entropy) per token. Lower is better. A uniform model over V words has PP = V, so "perplexity 100" means the model is as uncertain as a uniform choice among 100 words. Two models are comparable only on the same test set with the same tokenization and vocabulary; otherwise the number is meaningless. Perplexity is also a poor predictor of downstream WER, which is why extrinsic evaluation (the task) still matters.

### 3.3 Why smoothing is needed

Natural language is Zipfian: a few words dominate, and most n-grams never occur. With MLE, any unseen n-gram gets probability zero, which zeroes a whole sentence's probability and makes perplexity infinite. Smoothing moves a little probability mass from seen events to unseen ones. Every method below is a different answer to "how much mass, and where".

- **Add-one (Laplace)**: P = (c+1)/(N+V). Simple, but it steals too much mass from common events. Lidstone's add-δ with δ < 1 is better; δ is tuned on held-out data.
- **Good–Turing** (Good 1953): the count of counts N_r (how many n-grams occurred exactly r times) estimates the adjusted count r* = (r+1)·N_{r+1}/N_r. The total mass of unseen events is N₁/N. For large r the N_r are noisy, so Gale & Sampson (1995, "Good-Turing frequency estimation without tears") fit a log–log line to the smoothed counts-of-counts.
- **Katz backoff** (Katz 1987): for a seen n-gram use a discounted MLE; for an unseen one back off to the shorter context, multiplied by α(h) chosen so each context's probabilities sum to 1. Katz uses Good–Turing discounts.
- **Linear interpolation** (Jelinek–Mercer 1980): mix all orders, P = Σₖ λₖ Pₖ, with the λ tuned on held-out data (EM or a grid).
- **Absolute discounting** (Ney, Essen & Kneser 1994): subtract a fixed D from each nonzero count and give the leftover mass to the lower order: P = max(c − D, 0)/N + λ(h)·P_lower. Only one discount to estimate, and it works well.

### 3.4 Kneser-Ney

Kneser & Ney (1995, "Improved backing-off for m-gram language modeling", ICASSP) made one crucial change to absolute discounting: the lower-order model does not use raw counts, it uses **continuation counts**:

N₁₊(• w) = |{v : c(v, w) > 0}|

i.e. the number of distinct words that precede w. Why: "Francisco" has a huge raw unigram count, but it only ever follows "San". If a context like "reading ___" needs a backoff word, raw unigram counts would prefer Francisco over glasses, which is absurd. Continuation counts say Francisco is a word that appears in exactly one context, while glasses appears after many words, so glasses is the better backoff candidate.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Two candidate words compared: Francisco has a long raw-count bar but almost no continuation count; glasses has a shorter raw bar but many contexts.">
<text class="h" x="16" y="22">Which word gets the backoff mass?</text>
<text class="s m" x="16" y="46">candidate</text>
<text class="s m" x="148" y="46">raw count</text>
<text class="s m" x="330" y="46">continuation count</text>
<rect class="bx" x="16" y="56" width="112" height="34" rx="4"/>
<text class="mono" x="72" y="78" text-anchor="middle">Francisco</text>
<rect class="fa" x="148" y="63" width="210" height="22" rx="3"/>
<rect class="fo" x="330" y="63" width="16" height="22" rx="3"/>
<text class="s m" x="330" y="100">one context: San</text>
<rect class="bx" x="16" y="108" width="112" height="34" rx="4"/>
<text class="mono" x="72" y="130" text-anchor="middle">glasses</text>
<rect class="fa" x="148" y="115" width="90" height="22" rx="3"/>
<rect class="fo" x="330" y="115" width="130" height="22" rx="3"/>
<text class="s m" x="330" y="152">many: reading, my, …</text>
<text class="s" x="16" y="190">Unseen context → back off to glasses, not Francisco.</text>
</svg>
<figcaption>Raw counts reward frequency, so Francisco looks probable; continuation counts reward appearing after many different words, so glasses is the better backoff.</figcaption>
</figure>

The interpolated bigram formula:

```
P_KN(w | v) = max(c(v,w) − D, 0) / c(v)
              + λ(v) · P_cont(w)

λ(v) = D · N₁₊(v •) / c(v)
P_cont(w) = N₁₊(• w) / Σ_w' N₁₊(• w')
```

The same recursion applies at every order: the highest order uses raw counts, all lower orders use continuation counts. **Modified Kneser-Ney** (Chen & Goodman 1999, "An empirical study of smoothing techniques for language modeling", *Computer Speech & Language* 13(4)) uses three discounts D₁, D₂, D₃₊ depending on whether the count is 1, 2 or ≥3, and was the best method in their comparison. Chen & Goodman also showed that KN's gains come mostly from the continuation counts and the absolute discounting, not from the backoff vs interpolation choice.

### 3.5 Practice

- **Tools**: SRILM (Stolcke 2002), KenLM (Heafield 2011, "KenLM: Faster and smaller language model queries"), NLTK's simple models. KenLM's `lmplz` estimates modified KN with a disk-based pipeline and builds enormous models (a 5-gram with 500 billion unique n-grams on one machine, per its docs).
- **Format**: the ARPA file lists log-probabilities and backoff weights per order; a binary trie is the usual runtime form.
- **Discounts**: estimated from counts of counts; when a corpus has no singletons (class-based models), KenLM falls back to 0.5 / 1.0 / 1.5 for counts 1 / 2 / 3+.
- **Limits**: a fixed context window, no sharing between similar contexts, and exponential sparsity as n grows. Neural LMs (Bengio et al. 2003) and then transformers replaced them for most generation tasks, but n-grams remain the baseline, the `G` in WFST decoding, the error model in spell checkers, and the cheapest thing to run on a CPU.

## 4. How the pieces fit

- **FSA = regex = regular grammar** (Kleene). Use it for patterns, lexicons, tokenizers.
- **FST = two-tape FSA = weighted relation.** Use it for morphology, normalization, and composition of rule cascades.
- **Edit distance = shortest path in a weighted transducer** (the Levenshtein transducer). Use it for matching and correction.
- **N-gram LM = weighted acceptor.** Use it to score word sequences, and as G in H ∘ C ∘ L ∘ G.
- **Everything composes**: spell correction = edit transducer ∘ dictionary acceptor ∘ n-gram LM; ASR = H ∘ C ∘ L ∘ G; a morphological analyzer is a cascade of rewrite transducers.

That is the payoff of this topic: the three "classical" tools are one algebra (weighted finite-state machines) plus one dynamic program (edit distance) plus one estimator (n-gram counts with smoothing).

## Sources

Primary and near-primary sources read for these notes:

- Chomsky, N. (1956). *Three models for the description of language.* IRE Transactions on Information Theory 2(3), 113–124. https://chomsky.info/wp-content/uploads/195609-.pdf
- Chomsky, N. (1959). *On certain formal properties of grammars.* Information and Control 2(2), 137–167. https://doi.org/10.1016/S0019-9958(59)90362-6
- Kleene, S. C. (1956). *Representation of events in nerve nets and finite automata.* In Automata Studies, Princeton University Press. (RAND RM-704, 1951: https://www.rand.org/content/dam/rand/pubs/research_memoranda/2008/RM704.pdf)
- Thompson, K. (1968). *Programming techniques: Regular expression search algorithm.* Communications of the ACM 11(6), 419–422.
- Hopcroft, J. (1971). *An n log n algorithm for minimizing states in a finite automaton.* In Theory of Machines and Computations, Academic Press.
- Shieber, S. M. (1985). *Evidence against the context-freeness of natural language.* Linguistics and Philosophy 8, 333–343. https://doi.org/10.1007/BF00630917
- Koskenniemi, K. (1983). *Two-level morphology: A general computational model for word-form recognition and production.* University of Helsinki.
- Kaplan, R. M. & Kay, M. (1994). *Regular models of phonological rule systems.* Computational Linguistics 20(3), 331–378. https://aclanthology.org/J94-3001/
- Mohri, M. (1997). *Finite-state transducers in language and speech processing.* Computational Linguistics 23(2), 269–311. https://aclanthology.org/J97-2003/
- Mohri, M., Pereira, F. & Riley, M. (2002). *Weighted finite-state transducers in speech recognition.* Computer Speech & Language 16(1), 69–88. https://doi.org/10.1006/csla.2001.0184
- Allauzen, C. et al. (2007). *OpenFst: A general and efficient weighted finite-state transducer library.* https://www.openfst.org/
- Hulden, M. (2009). *Foma: a finite-state compiler and library.* EACL 2009. https://fomafst.github.io/
- Levenshtein, V. I. (1965/1966). *Binary codes capable of correcting deletions, insertions, and reversals.* Doklady Akademii Nauk SSSR 163(4), 845–848; Soviet Physics Doklady 10(8), 707–710. https://www.mathnet.ru/eng/dan31411
- Wagner, R. A. & Fischer, M. J. (1974). *The string-to-string correction problem.* Journal of the ACM 21(1), 168–173. https://doi.org/10.1145/321796.321811
- Hirschberg, D. S. (1975). *A linear space algorithm for computing maximal common subsequences.* Communications of the ACM 18(6), 341–343.
- Ukkonen, E. (1985). *Algorithms for approximate string matching.* Information and Control 64(1–3), 100–118. https://doi.org/10.1016/S0019-9958(85)80046-2
- Myers, G. (1999). *A fast bit-vector algorithm for approximate string matching based on dynamic programming.* Journal of the ACM 46(3), 395–415. https://doi.org/10.1145/316542.316550
- Schulz, K. U. & Mihov, S. (2002). *Fast string correction with Levenshtein-automata.* International Journal on Document Analysis and Recognition 5(1), 67–85. https://doi.org/10.1007/s10032-002-0082-8
- Damerau, F. J. (1964). *A technique for computer detection and correction of spelling errors.* Communications of the ACM 7(3), 171–176. https://doi.org/10.1145/363958.363994
- Needleman, S. B. & Wunsch, C. D. (1970). *A general method applicable to the search for similarities in the amino acid sequence of two proteins.* Journal of Molecular Biology 48(3), 443–453.
- Smith, T. F. & Waterman, M. S. (1981). *Identification of common molecular subsequences.* Journal of Molecular Biology 147(1), 195–197.
- Navarro, G. (2001). *A guided tour to approximate string matching.* ACM Computing Surveys 33(1), 31–88. https://doi.org/10.1145/375360.375365
- Kneser, R. & Ney, H. (1995). *Improved backing-off for m-gram language modeling.* ICASSP.
- Ney, H., Essen, U. & Kneser, R. (1994). *On structuring probabilistic dependences in stochastic language modelling.* Computer Speech & Language 8(1), 1–38. https://doi.org/10.1006/csla.1994.1001
- Chen, S. F. & Goodman, J. (1999). *An empirical study of smoothing techniques for language modeling.* Computer Speech & Language 13(4), 359–394.
- Katz, S. M. (1987). *Estimation of probabilities from sparse data for the language model component of a speech recognizer.* IEEE Transactions on Acoustics, Speech, and Signal Processing 35(3), 400–401.
- Jelinek, F. & Mercer, R. L. (1980). *Interpolated estimation of Markov source parameters from sparse data.* In Pattern Recognition in Practice, North-Holland.
- Good, I. J. (1953). *The population frequencies of species and the estimation of population parameters.* Biometrika 40(3–4), 237–264.
- Gale, W. A. & Sampson, G. (1995). *Good-Turing frequency estimation without tears.* Journal of Quantitative Linguistics 2(3), 217–237.
- Stolcke, A. (2002). *SRILM — an extensible language modeling toolkit.* ICSLP. https://www.speech.sri.com/projects/srilm/
- Heafield, K. (2011). *KenLM: Faster and smaller language model queries.* WMT 2011. https://aclanthology.org/W11-2123/
- Brants, T. et al. (2007). *Large language models in machine translation.* EMNLP-CoNLL 2007. https://aclanthology.org/D07-1090/
- Kaldi documentation. *Decoding graph construction in Kaldi.* https://kaldi-asr.org/doc/graph.html
