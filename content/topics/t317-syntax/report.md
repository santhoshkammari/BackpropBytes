# 317 — Syntax

**Part:** 08 NLP & Applications
**Section:** Classical Linguistics: Formal Language, Syntax, Semantics, Discourse
**Status:** done
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Syntax is how words group into phrases and phrases into sentences. Three
machines cover the classical toolkit:

1. **Part-of-speech tagging** gives every word a category. It is the
   grammar skeleton: the categories are the preterminals a parser expands.
2. **Dependency parsing** links each word to its head and names the relation
   (`nsubj`, `obj`, `det`, ...). One arc per word, no phrase nodes.
3. **Constituency parsing** builds nested phrases from a context-free
   grammar. The standard algorithm is CKY, and its probabilistic version is
   the old workhorse of statistical parsing.

The same sentence can carry all three views, and each view answers a
different question:

| View | Question it answers | Output |
| --- | --- | --- |
| POS | What kind of word is this, here? | one tag per token |
| Dependency | Who modifies whom, and how? | one head + label per word |
| Constituency | Which runs of words act as a unit? | nested phrase tree |

---

## Deep reads

### Source 1: Jurafsky & Martin, *Speech and Language Processing* (3rd ed. draft), ch. 18
**URL:** https://web.stanford.edu/~jurafsky/slp3/ (read: `18.pdf`, sequence labeling for POS and NER)

- POS tagging maps a word sequence `x1..xn` to a tag sequence `y1..yn`, one
  tag per token.
- Most word **types** are unambiguous (86% on WSJ, 85% on Brown), but most
  word **tokens** are ambiguous (55% on WSJ, 67% on Brown): the ambiguous
  words are the frequent ones.
- The most-frequent-tag baseline is about **92%**; state of the art and
  human agreement are both about **97%** on English (Manning 2011 for the
  human number; Wu & Dredze 2019 report 97%+ across 15 UD languages).
- `back` can be JJ, NN, VBP, VB, RP or RB, depending on context.
- The HMM has states `Q`, transition matrix `A`, emission likelihoods `B`,
  and an initial distribution `π`, with two assumptions: the tag depends
  only on the previous tag, and the word depends only on its own tag.
- Decoding is Viterbi; training is counting (supervised) or forward-backward
  (unsupervised).
- The CRF is the discriminative successor: it models `P(Y|X)` directly with
  features over the whole sequence, and still decodes with Viterbi.

### Source 2: SLP3 ch. 19, context-free grammars and constituency parsing
**URL:** https://web.stanford.edu/~jurafsky/slp3/ (read: `19.pdf`)

- A CFG is a 4-tuple `(N, Σ, R, S)`: nonterminals, terminals, rules
  `A → β`, and a start symbol. The language is every terminal string
  derivable from `S`.
- The formalism goes back to Chomsky (1956) and, independently, Backus
  (1959); it is equivalent to BNF. Wundt (1900) had the constituency idea
  earlier.
- Structural ambiguity is the central problem: PP attachment and
  coordination are the two common kinds. "I shot an elephant in my pajamas"
  has two parses.
- Chomsky normal form (CNF) restricts rules to `A → B C` or `A → a`
  (plus `S → ε` when needed). Any CFG has a weakly equivalent CNF grammar.
- CKY fills an `(n+1) × (n+1)` upper-triangular table over the fenceposts
  between words. Cell `[i, j]` holds every nonterminal spanning words
  `i..j`; each entry is split at some `k` with `i < k < j` into `[i, k]`
  and `[k, j]`.
- The basic algorithm is a recognizer. Adding backpointers (and allowing
  several entries per cell) turns it into a parser that returns the shared
  forest of all parses.
- PARSEVAL evaluation: labeled precision, labeled recall, F1, and crossing
  brackets against a treebank reference; `evalb` is the standard tool.

### Source 3: SLP3 ch. 20, dependency parsing
**URL:** https://web.stanford.edu/~jurafsky/slp3/ (read: `20.pdf`)

- A dependency structure is a directed graph of head → dependent arcs with
  grammatical-function labels. A dependency **tree** has one root, one
  incoming arc per non-root word, and a unique path from the root to every
  word.
- Universal Dependencies has **37 relations**, covers **100+ languages**,
  and has **almost 200 treebanks**.
- A tree is **projective** if every arc can be drawn without crossing. Free
  word order produces non-projective trees, which transition-based parsers
  cannot output.
- Arc-standard uses `SHIFT`, `LEFT-ARC`, `RIGHT-ARC` on the top two stack
  items; it is greedy and linear in the sentence length.
- Arc-eager adds `REDUCE` and lets a word take its head before all of its
  dependents arrive.
- Graph-based parsing scores every arc and finds a maximum spanning tree
  with Chu-Liu/Edmonds: `O(n^3)` on the dense graph, `O(m + n log n)` with
  the Gabow et al. implementation.
- Evaluation: **UAS** (head correct), **LAS** (head and label correct),
  and **LS** (label correct, ignoring the head).

### Source 4: SLP3 appendix E, statistical constituency parsing
**URL:** https://web.stanford.edu/~jurafsky/slp3/ (read: `E.pdf`)

- A PCFG attaches a conditional probability `P(β|A)` to every rule
  `A → β`; the expansions of each nonterminal sum to 1.
- The probability of a tree is the product of its rule probabilities.
  A PCFG is consistent when the probabilities of all sentences sum to 1
  (Booth 1969; Booth & Thompson 1973).
- Probabilistic CKY (Ney 1991) is Viterbi over the CKY chart: maximize
  `P(A → BC) × table[i,k,B] × table[k,j,C]` over `k`, and keep a backpointer.
- Two classic PCFG weaknesses: the independence assumption (rule choice
  ignores its position in the tree) and the lack of lexical conditioning
  (rules do not know which words they dominate).
- The subject/object example: in Switchboard, subject NPs are pronouns
  91% of the time, object NPs only 34%. A PCFG cannot condition on that.
- PP attachment: the two parses differ only in whether the PP hangs off
  the NP or the VP, so a PCFG must pick one preference globally.
- Fixes: parent annotation, lexicalized rules, latent nonterminal splits,
  and neural span scores.

### Source 5: Universal Dependencies documentation
**URL:** https://universaldependencies.org/u/dep/ and https://universaldependencies.org/u/pos/

- UD is cross-linguistic: the same 37 relations and a fixed set of
  universal POS tags are used for every language, with language-specific
  subtypes after a colon (`obl:tmod`, `nmod:poss`).
- The universal POS inventory has 17 tags: `ADJ ADP ADV AUX CCONJ DET
  INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X`.
- Relations split into clausal/core argument relations (`nsubj`, `obj`,
  `iobj`, `ccomp`), nominal modifiers (`nmod`, `amod`, `appos`, `det`,
  `case`), and other (`conj`, `cc`, `punct`, `root`).

### Source 6: cross-checks on the algorithms
**URLs:** https://en.wikipedia.org/wiki/CYK_algorithm, https://en.wikipedia.org/wiki/Earley_parser, https://en.wikipedia.org/wiki/Chomsky_normal_form

- CYK worst case is `O(n^3 · |G|)` time for a CNF grammar `G` (Hopcroft &
  Ullman 1979). Valiant (1975) reduced it to subcubic time via Boolean
  matrix multiplication (about `n^2.38` with Coppersmith-Winograd, with a
  huge constant).
- The algorithm is named after Cocke, Younger, Kasami and Schwartz;
  Sakai published a version in 1961-62, Kasami in 1965, Younger in 1967.
- Earley (1968 dissertation, 1970 CACM) is the top-down dynamic-programming
  alternative: `O(n^3)` time in general, `O(n^2)` for unambiguous grammars,
  `O(n)` for LR(k)-style deterministic grammars, with `O(n^2)` space.
- CNF conversion is a sequence of transformations (START, TERM, BIN, DEL,
  UNIT). The order matters, and grammar size can grow quadratically
  (Lange & Leiß 2009).

---

## Synthesis

### 1. The grammar skeleton: POS as the first layer

A word's part of speech is its distributional category: where it can sit and
what it can combine with. Tagsets differ in granularity:

- **Penn Treebank:** 45 tags, morphologically detailed (`NN` singular noun,
  `NNS` plural, `NNP` proper, `VBD` past tense verb, `VBG` gerund, ...).
- **Universal Dependencies (UPOS):** 17 tags, coarse and cross-linguistic
  (`NOUN`, `VERB`, `ADJ`, `DET`, ...).

Tagging is a sequence-labeling problem, not a per-word classification,
because the decision for one token depends on its neighbors. The two
classical models:

**Hidden Markov Model.** With tags `q` hidden and words `o` observed:

```
P(q1..qn, o1..on) = Π_i P(o_i | q_i) · P(q_i | q_i-1)
```

and the best tag sequence is

```
q̂ = argmax_q Π_i P(o_i | q_i) · P(q_i | q_i-1)
```

The Viterbi recursion computes this in `O(n · T^2)` time for `n` tokens and
`T` tags, keeping one backpointer per cell:

```
v_t(j) = max_i [ v_t-1(i) · a_ij · b_j(o_t) ]
```

The same recursion appears everywhere in this curriculum: decoding a CTC
sequence, scoring a CRF, finding the best CKY parse.

**Conditional Random Field.** A CRF models the conditional directly:

```
P(y | x) = (1 / Z(x)) · exp( Σ_k λ_k f_k(y, x) )
```

with features that can look at spelling, neighbors, and the whole sequence.
It is discriminative (no model of `P(x)`), handles overlapping features,
and still decodes with Viterbi. In practice CRFs and HMMs land within a
point of each other for POS; the features matter more than the family.

Why care about tags at all? They are the terminals' categories in every CFG
rule (`NP → Det N`), they feed chunking and NER, and they are the cheapest
interpretable summary of a sentence's grammar.

### 2. Dependency parsing: one arc per word

A dependency parse is a labeled tree over the words. In UD, the labels name
grammatical functions rather than phrase types, which makes the scheme
portable across languages with very different word orders.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Dependency tree for Book the flight through Houston. Book is the root. Arcs: Book to flight is obj, flight to the is det, flight to Houston is nmod, Houston to through is case. Tags below the words: V, Det, N, P, N.">
<defs><marker id="p317da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Book the flight through Houston</text>
<rect class="bxa" x="13" y="34" width="84" height="30" rx="4"/>
<text class="mono" x="55" y="54" text-anchor="middle">Book</text>
<rect class="bx" x="103" y="34" width="84" height="30" rx="4"/>
<text class="mono" x="145" y="54" text-anchor="middle">the</text>
<rect class="bx" x="193" y="34" width="84" height="30" rx="4"/>
<text class="mono" x="235" y="54" text-anchor="middle">flight</text>
<rect class="bx" x="283" y="34" width="84" height="30" rx="4"/>
<text class="mono" x="325" y="54" text-anchor="middle">through</text>
<rect class="bx" x="373" y="34" width="84" height="30" rx="4"/>
<text class="mono" x="415" y="54" text-anchor="middle">Houston</text>
<text class="s m" x="55" y="80" text-anchor="middle">V · root</text>
<text class="s m" x="145" y="80" text-anchor="middle">Det</text>
<text class="s m" x="235" y="80" text-anchor="middle">N</text>
<text class="s m" x="325" y="80" text-anchor="middle">P</text>
<text class="s m" x="415" y="80" text-anchor="middle">N</text>
<path class="ln" d="M235,92 Q190,122 145,92" marker-end="url(#p317da)"/>
<text class="s ac" x="190" y="140" text-anchor="middle">det</text>
<path class="ln" d="M55,92 Q145,170 235,92" marker-end="url(#p317da)"/>
<text class="s ac" x="145" y="188" text-anchor="middle">obj</text>
<path class="ln" d="M235,92 Q325,122 415,92" marker-end="url(#p317da)"/>
<text class="s ac" x="325" y="140" text-anchor="middle">nmod</text>
<path class="ln" d="M415,92 Q370,122 325,92" marker-end="url(#p317da)"/>
<text class="s ac" x="370" y="140" text-anchor="middle">case</text>
</svg>
<figcaption>Each arrow points from a head to its dependent: Book heads flight (obj), flight heads the (det) and Houston (nmod), Houston heads through (case).</figcaption>
</figure>

Two algorithm families:

**Transition-based (arc-standard / arc-eager).** A configuration is a
stack, a buffer, and a set of arcs. Arc-standard has three actions:

- `SHIFT`: move the first buffer word to the stack.
- `LEFT-ARC`: make the stack top the head of the second word; pop the
  second.
- `RIGHT-ARC`: make the second word the head of the stack top; pop the top.

Each word is shifted once and popped once, so a parse takes at most `2n`
transitions: linear time, greedy, no backtracking. An oracle (a classifier
trained on treebank configurations) chooses each action.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Arc-standard trace for Book the flight. Stack and buffer after each action: shift Book, shift the, shift flight, left arc making flight the head of the, right arc making book the head of flight, right arc making root the head of book, done. The arcs added are det flight to the, obj book to flight, root root to book.">
<text class="h" x="20" y="22">Arc-standard: Book the flight</text>
<text class="s m" x="20" y="52">stack</text>
<text class="s m" x="200" y="52">buffer</text>
<text class="s m" x="350" y="52">action</text>
<path class="gr" d="M20,60 H460"/>
<text class="s mono" x="20" y="82">[root]</text>
<text class="s mono" x="200" y="82">book the flight</text>
<text class="s mono ac" x="350" y="82">SHIFT</text>
<text class="s mono" x="20" y="112">[root book]</text>
<text class="s mono" x="200" y="112">the flight</text>
<text class="s mono ac" x="350" y="112">SHIFT</text>
<text class="s mono" x="20" y="142">[root book the]</text>
<text class="s mono" x="200" y="142">flight</text>
<text class="s mono ac" x="350" y="142">SHIFT</text>
<text class="s mono" x="20" y="172">[root book the flight]</text>
<text class="s mono" x="200" y="172">–</text>
<text class="s mono ac" x="350" y="172">LEFT-ARC</text>
<text class="s mono" x="20" y="202">[root book flight]</text>
<text class="s mono" x="200" y="202">–</text>
<text class="s mono ac" x="350" y="202">RIGHT-ARC</text>
<text class="s mono" x="20" y="232">[root book]</text>
<text class="s mono" x="200" y="232">–</text>
<text class="s mono ac" x="350" y="232">RIGHT-ARC</text>
<text class="s mono" x="20" y="262">[root]</text>
<text class="s mono" x="200" y="262">–</text>
<text class="s mono ok" x="350" y="262">done</text>
<text class="s m" x="20" y="300">arcs added: flight→the (det) · book→flight (obj)</text>
<text class="s m" x="20" y="320">· root→book (root)</text>
</svg>
<figcaption>Arc-standard only ever looks at the top two stack items; a word leaves the stack once it has a head. Six transitions for three words.</figcaption>
</figure>

**Arc-eager** delays less: it attaches a word to its head as soon as possible
and adds a `REDUCE` action to pop a word that already has a head. The
trade-off is the same: both systems are projective, so a crossing arc is
impossible.

**Graph-based.** Score every possible head → dependent arc, then choose the
maximum spanning tree. Chu-Liu/Edmonds solves it exactly: greedily take the
best incoming edge per node, contract any cycle, recurse, expand. On a dense
graph that is `O(n^3)`; Eisner's dynamic program handles the projective case
in `O(n^3)` too. McDonald et al. (2005) made this accurate with discriminative
arc scores, and neural versions replaced the features with embeddings.

**Why both survive.** Transition-based parsers are fast (one pass, linear)
and easy to make greedy; graph-based parsers are globally optimal for their
arc scores and handle non-projective trees. Neural shift-reduce parsers with
rich encoders (Chen & Manning 2014; Dozat & Manning 2017) and graph-based
parsers with biaffine scores are both still standard.

### 3. Constituency parsing: phrases, CFG, CKY

Constituency says a contiguous run of words behaves as one unit. Evidence:
it can be substituted by a pronoun, coordinated with a like phrase, moved
as a question answer, and it sits in the same syntactic slots as other units
of the same type. "Three parties from Brooklyn" can precede "arrive"; its
individual words cannot.

A context-free grammar expresses this:

```
S        → NP VP
NP       → Det Nominal | ProperNoun | Pronoun
Nominal  → Nominal Noun | Noun
VP       → Verb NP | Verb PP | VP PP
PP       → Preposition NP
```

with a lexicon `Det → the | a`, `Noun → flight | morning`, ...

**Ambiguity is the whole story.** Different parses of the same string are
usually both grammatical; only meaning (and statistics) separates them.
The count of binary tree shapes for `n` words is the Catalan number
`C(n-1) = (1/n) · binom(2n-2, n-1)`: 14 shapes for 5 words, 4862 for 10
words. Lexical ambiguity multiplies on top of that.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two homes for one prepositional phrase. In A the PP with binoculars sits inside the VP but outside the NP, so it modifies saw. In B the PP sits inside the NP, so it modifies the man.">
<text class="h" x="20" y="22">One PP, two homes</text>
<text class="s m" x="20" y="50">A: PP under the VP</text>
<rect class="bxa" x="20" y="60" width="440" height="56" rx="6"/>
<text class="s mono" x="32" y="94">saw</text>
<rect class="bx" x="80" y="72" width="110" height="32" rx="4"/>
<text class="s mono" x="135" y="93" text-anchor="middle">the man</text>
<rect class="bxo" x="205" y="72" width="150" height="32" rx="4"/>
<text class="s mono" x="280" y="93" text-anchor="middle">with binoculars</text>
<text class="s m" x="20" y="136">= the seeing was done with binoculars</text>
<text class="s m" x="20" y="170">B: PP under the NP</text>
<rect class="bxa" x="20" y="180" width="440" height="56" rx="6"/>
<text class="s mono" x="32" y="214">saw</text>
<rect class="bx" x="80" y="192" width="370" height="32" rx="4"/>
<text class="s mono" x="92" y="213">the man</text>
<rect class="bxo" x="190" y="196" width="150" height="24" rx="4"/>
<text class="s mono" x="265" y="213" text-anchor="middle">with binoculars</text>
<text class="s m" x="20" y="256">= the man had the binoculars</text>
</svg>
<figcaption>The two parses use almost the same rules; only the attachment of the PP differs. That is why a parser needs probabilities or meaning, not just a grammar.</figcaption>
</figure>

**CKY** is the dynamic program for CFG in CNF. With fenceposts
`0 w1 1 w2 2 ... n`, cell `[i, j]` holds `{A : A ⇒* wi+1..wj}`. The
recurrence is

```
[i, j] = { A : A → B C, i < k < j, B ∈ [i, k], C ∈ [k, j] }
```

filled by increasing span length (or by column, as SLP3 does). There are
`O(n^2)` cells, `O(n)` splits each, and a rule lookup per split, so
`O(n^3 · |G|)` time and `O(n^2)` space. Recognition asks whether `S ∈ [0,n]`;
parsing stores backpointers and returns the shared parse forest.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="CKY chart for book the flight with grammar V to book, Det to the, N to flight, NP to Det N, VP to V NP, S to V NP. Bottom row: 0-1 V, 1-2 Det, 2-3 N. Middle row: 0-2 empty, 1-3 NP with split k=2. Top row: 0-3 S and VP with split k=1.">
<text class="h" x="20" y="22">CKY chart: book the flight</text>
<text class="s m" x="20" y="44">cell [i,j] = nonterminals spanning words i..j</text>
<rect class="bxa" x="70" y="80" width="90" height="40" rx="4"/>
<text class="s mono" x="115" y="98" text-anchor="middle">S, VP</text>
<text class="s ac" x="115" y="113" text-anchor="middle">k = 1</text>
<rect class="bx dash" x="70" y="140" width="90" height="40" rx="4"/>
<text class="s mono m" x="115" y="164" text-anchor="middle">∅</text>
<rect class="bxa" x="170" y="140" width="90" height="40" rx="4"/>
<text class="s mono" x="215" y="158" text-anchor="middle">NP</text>
<text class="s ac" x="215" y="173" text-anchor="middle">k = 2</text>
<rect class="bx" x="70" y="200" width="90" height="40" rx="4"/>
<text class="s mono" x="115" y="224" text-anchor="middle">V</text>
<rect class="bx" x="170" y="200" width="90" height="40" rx="4"/>
<text class="s mono" x="215" y="224" text-anchor="middle">Det</text>
<rect class="bx" x="270" y="200" width="90" height="40" rx="4"/>
<text class="s mono" x="315" y="224" text-anchor="middle">N</text>
<path class="gr" d="M70,250 H360"/>
<text class="s mono" x="115" y="272" text-anchor="middle">book</text>
<text class="s mono" x="215" y="272" text-anchor="middle">the</text>
<text class="s mono" x="315" y="272" text-anchor="middle">flight</text>
<text class="s m" x="20" y="298">S and VP both come from V · NP at k = 1</text>
</svg>
<figcaption>Span length grows upward: words first, then two-word spans, then the whole sentence. A cell is filled only from cells strictly to its left and below it.</figcaption>
</figure>

**PCFG and probabilistic CKY.** Attach a probability to each rule. The
tree probability is the product over rules, and the best parse is
`argmax_T P(T)`. The CKY cell becomes a max instead of a set union:

```
P[i,j,A] = max_k P(A → B C) · P[i,k,B] · P[k,j,C]
```

with a backpointer for the argmax. This is Viterbi on a hypergraph. It adds
the grammar's rule count to the time: `O(n^3 · |R|)` in the naive form.

A PCFG is a bad language model of English for two reasons:

1. **Independence.** The expansion of `NP` cannot see whether it is a
   subject or an object, though subjects are pronouns 91% of the time and
   objects only 34%.
2. **No lexical conditioning.** `VP → V NP PP` versus `VP → V NP` + `NP → NP
   PP` is a choice about which words go together, and the rule probabilities
   do not know the words.

The fixes form the history of statistical parsing: parent annotation
(condition on the node above), lexicalized rules (Collins 1999; Charniak
2000), latent nonterminal splits learned by split-and-merge (Petrov et al.
2006), and finally neural span scoring, where a network scores every span
and CKY picks the best consistent tree (Stern et al. 2017; Kitaev & Klein
2018; Gaddy et al. 2018).

### 4. How the three views connect

- **Heads bridge the formalisms.** Every constituency node can be assigned
  a lexical head (Collins' head rules, from Magerman 1995). Stripping the
  phrase nodes and keeping head → word arcs turns a constituency tree into
  a dependency tree.
- **English dependency treebanks were derived this way.** The most widely
  used English dependency data came from phrase-structure treebanks via
  head-finding, which is why they are projective by construction.
- **Pipelines versus joint models.** The classical pipeline is tag → parse.
  Joint taggers/parsers avoid error propagation, and neural parsers often
  share one encoder for both.
- **Same dynamic program.** HMM Viterbi, CRF decoding, CKY, and
  probabilistic CKY are all max-product over a lattice or hypergraph. Learn
  one, recognize the rest.

### 5. The formal language context

CFGs sit between regular languages and context-sensitive languages. Natural
language is probably not context-free: Swiss German has cross-serial
dependencies that no CFG can generate (Shieber 1985), which motivated
mildly context-sensitive formalisms such as TAG, CCG, and LFG. The practical
lesson is not that CFGs are useless, but that they are a good approximation
for local structure and that the closure properties (parsing, normal forms)
are what make the algorithms work.

### 6. Why this still matters in the LLM era

- **Evaluation and interpretability.** A tree is a checkable target; an LLM's
  implicit syntax can be compared with a parser's explicit analysis.
- **Structured outputs and grammar checking.** Constrained decoding, error
  detection, and term extraction still lean on tags and parses.
- **Low-resource languages and long inputs.** A linear parser is cheap; a
  treebank is reusable.
- **The algorithms transfer.** CKY/Viterbi is the same shape as beam
  search over sequences, CTC decoding, and chart-based constrained
  generation.
- **Tokenization is not syntax.** Subword models cut words; tagging and
  parsing put them back together.

---

## Key numbers

| Thing | Number |
| --- | --- |
| Penn Treebank tagset | 45 tags |
| UD universal POS tags | 17 |
| UD relations | 37 |
| UD coverage | 100+ languages, ~200 treebanks |
| Most-frequent-tag baseline | ~92% |
| POS accuracy, SOTA and human | ~97% |
| Word types unambiguous (WSJ/Brown) | 86% / 85% |
| Word tokens ambiguous (WSJ/Brown) | 55% / 67% |
| Arc-standard transitions | at most 2n, O(n) |
| Graph-based CLE, dense | O(n^3) |
| CKY time / space | O(n^3 · \|G\|) / O(n^2) |
| Earley time | O(n^3) general, O(n^2) unambiguous, O(n) deterministic |
| Binary tree shapes for n words | Catalan C(n-1): 14 at n=5, 4862 at n=10 |
| Subject NP is a pronoun | 91% (object NP: 34%) |

## Open questions

- How much of a modern LLM's apparent syntax is structural versus a
  surface heuristic? Probing results are mixed and task-dependent.
- Do dependency and constituency representations matter once a model is
  trained on enough text, or are they mostly useful as annotations and
  evaluation targets?
- Non-projective parsing without crossing constraints (eager systems with
  swaps, graph-based parsers) is still a design trade-off, not a solved
  problem.

## Sources

- Jurafsky & Martin, *Speech and Language Processing*, 3rd ed. draft
  (August 2026): https://web.stanford.edu/~jurafsky/slp3/ (ch. 18, 19, 20, E)
- Universal Dependencies: https://universaldependencies.org/u/dep/ and
  https://universaldependencies.org/u/pos/
- Chomsky, N. (1956). Three models for the description of language.
  *IRE Transactions on Information Theory* 2(3).
- Chomsky, N. (1957). *Syntactic Structures*. Mouton.
- Chomsky, N. (1959). On certain formal properties of grammars.
  *Information and Control* 2(2).
- Backus, J. (1959). The syntax and semantics of the proposed international
  algebraic language.
- Kasami, T. (1965). An efficient recognition and syntax-analysis algorithm
  for context-free languages. AFCRL report 65-758.
- Younger, D. H. (1967). Recognition and parsing of context-free languages
  in time n^3. *Information and Control* 10(2).
- Sakai, I. (1962). Syntax in universal translation. Proc. 1961 International
  Conference on Machine Translation.
- Earley, J. (1970). An efficient context-free parsing algorithm.
  *Communications of the ACM* 13(2).
- Valiant, L. G. (1975). General context-free recognition in less than cubic
  time. *Journal of Computer and System Sciences* 10(2).
- Ney, H. (1991). Dynamic programming parsing for context-free grammars in
  continuous speech recognition. *IEEE Transactions on Signal Processing*.
- Booth, T. L. (1969). Probabilistic representation of formal languages.
- Black, E., et al. (1991). A procedure for quantitatively comparing the
  syntactic coverage of English grammars. DARPA Workshop.
- Sekine, S. & Collins, M. (1997). evalb software.
- Collins, M. (1999). Head-driven statistical models for natural language
  parsing. *Computational Linguistics* 29(4).
- Charniak, E. (2000). A maximum-entropy-inspired parser. NAACL.
- Klein, D. & Manning, C. D. (2003). Accurate unlexicalized parsing. ACL.
- Petrov, S., et al. (2006). Learning accurate, compact, and interpretable
  tree annotation. ACL.
- Stern, M., Andreas, J., & Klein, D. (2017). A minimal span-based neural
  constituency parser. ACL.
- Kitaev, N. & Klein, D. (2018). Constituency parsing with a self-attentive
  encoder. ACL.
- Tesnière, L. (1959). *Éléments de syntaxe structurale*. Klincksieck.
- Covington, M. (2001). A fundamental algorithm for dependency parsing.
- Nivre, J. (2003). An efficient algorithm for projective dependency
  parsing. IWPT.
- Yamada, H. & Matsumoto, Y. (2003). Statistical dependency analysis with
  support vector machines. IWPT.
- Eisner, J. (1996). Three new probabilistic models for dependency parsing.
  COLING.
- McDonald, R., Crammer, K., & Pereira, F. (2005). Online large-margin
  training of dependency parsers. ACL.
- Chu, Y. J. & Liu, T. H. (1965). On the shortest arborescence of a directed
  graph. *Scientia Sinica*; Edmonds, J. (1967). Optimum branchings.
- de Marneffe, M.-C., et al. (2021). Universal Dependencies. *Computational
  Linguistics* 47(2).
- Chen, D. & Manning, C. D. (2014). A fast and accurate dependency parser
  using neural networks. EMNLP.
- Dozat, T. & Manning, C. D. (2017). Deep biaffine attention for neural
  dependency parsing. ICLR.
- Lafferty, J., McCallum, A., & Pereira, F. (2001). Conditional random
  fields: probabilistic models for segmenting and labeling sequence data.
  ICML.
- Brill, E. (1992). A simple rule-based part of speech tagger. ANLP.
- Toutanova, K., et al. (2003). Feature-rich part-of-speech tagging with a
  cyclic dependency network. NAACL.
- Shieber, S. (1985). Evidence against the context-freeness of natural
  language. *Linguistics and Philosophy* 8(3).
- Wikipedia (cross-check only): CYK algorithm, Earley parser, Chomsky
  normal form.
