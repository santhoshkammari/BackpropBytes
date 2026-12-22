# 318 — Semantics and discourse

**Part:** 08 NLP & Applications
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Three layers of meaning sit above the single word:

- **Predicate-argument semantics** asks *who did what to whom* inside one clause. A predicate (usually a verb) opens slots, and its arguments fill them. The slots are named by a role inventory (thematic roles, FrameNet frame elements, PropBank numbered roles), and the whole clause can be compressed into a graph (AMR).
- **Discourse** asks how clauses and sentences connect: which span supports which, which entity stays in focus, and which relation (cause, contrast, elaboration) links two spans.
- **Dialogue** asks what a turn means in context: the act it performs, the state it updates, and the action the system should take next.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Nested scopes of meaning: predicate-argument roles inside a clause, discourse relations and centering across spans, and dialogue acts and state across turns.">
<rect class="bx" x="20" y="40" width="440" height="240" rx="10"/>
<text class="h" x="34" y="62">dialogue</text>
<text class="s m" x="466" y="62" text-anchor="end">turns, state, acts</text>
<rect class="bxa" x="40" y="80" width="400" height="180" rx="10"/>
<text class="h" x="54" y="102">discourse</text>
<text class="s m" x="426" y="102" text-anchor="end">relations, centering</text>
<rect class="bxo" x="60" y="120" width="360" height="120" rx="10"/>
<text class="h" x="74" y="142">predicate-argument</text>
<text class="s m" x="406" y="142" text-anchor="end">roles, frames</text>
<text class="mono s" x="80" y="170">want-01  :arg0 boy  :arg1 go-01</text>
<text class="mono s" x="80" y="192">go-01    :arg0 boy</text>
<text class="s m" x="80" y="216">one boy node, two parents → re-entrancy</text>
<text class="s m" x="240" y="292" text-anchor="middle">each level adds structure the level below cannot express</text>
</svg>
<figcaption>Meaning widens from one predicate and its roles, to relations between spans, to acts and state across turns.</figcaption>
</figure>

## The map

| Layer | Unit | Question | Main formalisms | Benchmark |
|---|---|---|---|---|
| Predicate-argument | clause / predicate | who did what to whom | thematic roles, FrameNet, PropBank, AMR | CoNLL-2005 SRL, Smatch |
| Discourse | text span | how do spans relate; what stays salient | RST, Centering, PDTB, entity grid | RST-DT, PDTB |
| Dialogue | turn | what did the user mean; what next | dialogue acts, state tracking, POMDP | Switchboard-DAMSL, MultiWOZ |

---

## Deep reads

### Source 1: The Proposition Bank (PropBank)

**URL:** https://aclanthology.org/J05-1004/ · Palmer, Gildea, Kingsbury (2005), *Computational Linguistics* 31(1):71–106 · doi:10.1162/0891201053630264

- PropBank adds a layer of predicate-argument information to the Penn Treebank: semantic role labels on top of the existing syntax. It is deliberately *shallow* (no coreference, quantification and other higher-order phenomena) and *broad* (every instance of every verb in the corpus).
- Roles are defined **verb by verb**, not as one universal inventory. `Arg0` is generally the proto-agent, `Arg1` the proto-patient/theme, and higher numbered roles have no consistent cross-verb meaning. `ArgM-*` covers modifiers (TMP, LOC, DIR, NEG, MOD, DIS, …).
- Example from the guidelines: `accept.01` has Arg0 = Acceptor, Arg1 = Thing accepted, Arg2 = Accepted-from, Arg3 = Attribute. `kick.01` has Arg0 = Kicker, Arg1 = Thing kicked, Arg2 = Instrument (defaults to foot).
- Scale in the WSJ text: frames for **over 3,300 verbs**, **just over 4,500 framesets**, average polysemy **1.36**. Only **21.6% (721/3342)** of verbs have more than one frameset; fewer than 100 have four or more. Frameset assignment has **94%** inter-annotator agreement.
- The Treebank has **3,185 unique verb lemmas**; `say` alone has over 10,000 instances. Most verbs occur two times or fewer, while `go` has 20 framesets: a Zipfian shape at both the token and the frameset level.
- A roleset plus its syntactic frames is a **frameset**. The numbered labels are designed to map onto any theory of argument structure (theta roles, lexical-conceptual structure, tectogrammatics), which is why the inventory never claims to be a theory of meaning.

### Source 2: FrameNet and the thematic-role tradition

**URL:** https://aclanthology.org/C98-1013/ · Baker, Fillmore, Lowe (1998) · doi:10.3115/980845.980860

- Frame semantics: a word evokes a **frame** (a schematic scene), and the participants are **frame elements** (roles), e.g. a commercial transaction frame has Buyer, Seller, Goods, Money.
- FrameNet is a lexicon plus annotated corpus: each frame lists its elements and the words that evoke it. It is the role inventory Gildea and Jurafsky used for the first statistical SRL experiments.
- The older tradition is **thematic roles** (Agent, Patient, Instrument, Theme, Experiencer …). They are intuitive and verb-independent, but there is no agreed finite list, and the same argument can be classified differently depending on the theory.
- The trade-off: thematic roles generalize across verbs but are vague; frame-specific roles are precise but multiply with the lexicon; PropBank's numbered roles sit in the middle, with `Arg0`/`Arg1` acting as near-universal defaults and the rest defined per frameset.

### Source 3: Automatic labeling of semantic roles

**URL:** https://aclanthology.org/J02-3001/ · Gildea, Jurafsky (2002), *Computational Linguistics* 28(3) · doi:10.1162/089120102760275983

- Cast SRL as classification: given a sentence, a target predicate and a frame, decide the role of each constituent.
- Trained on roughly **50,000** FrameNet-annotated sentences. Features include phrase type, grammatical function, position, the predicate itself, and prior probabilities of role combinations; lexical clustering generalizes over fillers.
- Results: **82% accuracy** on the role of presegmented constituents. On the harder joint task (segment and label at once): **65% precision, 61% recall**.

### Source 4: CoNLL-2005 shared task on SRL

**URL:** https://aclanthology.org/W05-0620/ · Carreras, Màrquez (2005)

- Standardized the task: for each target verb, recognize and label all argument spans. Evaluation is precision, recall and F1 on the argument spans.
- **19 systems** participated. The best individual system (Surdeanu and Turmo) reached **F1 = 75.04** on the combined test set; the best combined system (Punyakanok et al.) reached **F1 = 79.44** on WSJ.
- Cross-domain drop: the same system loses about **10 F1 points** on Brown sentences from a different genre. The paper calls this a major drawback of pipelined architectures.
- Combining several systems over different syntactic structures was the common trait of the top systems; richer syntax and much larger training sets gave about **10 points** over CoNLL-2004.
- Later neural SRL: Roth and Lapata (2016, PathLSTM, https://aclanthology.org/P16-1113/) reach **87.7 F1** single and **87.9** ensemble in-domain on CoNLL-2009 dependency data (which includes nominal predicates). He et al. (2017, https://aclanthology.org/P17-1044/) use an 8-layer highway BiLSTM with constrained decoding: **83.2 F1** on CoNLL-2005 and **83.4 F1** on CoNLL-2012, roughly a **10% relative error reduction**.

### Source 5: Abstract Meaning Representation (AMR)

**URL:** https://aclanthology.org/W13-2322/ · Banarescu et al. (2013)

- AMRs are **rooted, directed, edge-labeled, leaf-labeled graphs**: variables (nodes) stand for entities, events, properties and states; leaves carry concepts; edges carry relations.
- Concepts are English words (`boy`), **PropBank framesets** (`want-01`), or special keywords (`and`, `date-entity`, `monetary-quantity`). Relations number **about 100**: PropBank frame arguments (`:arg0` … `:arg5`), general relations (`:location`, `:time`, `:manner`, `:polarity`, …), quantity/date/list relations, and inverse forms of all of them (`:arg0-of`).
- Example: *The boy wants to go* → `(w / want-01 :arg0 (b / boy) :arg1 (g / go-01 :arg0 b))`. The same `b` node is the boy of both `want` and `go`: **re-entrancy**.
- AMR abstracts away from syntax on purpose: *he described her as a genius*, *his description of her: genius* and *she was a genius, according to his description* get the same AMR. Negation is `:polarity -`; modals are concepts (`possible`, `obligate`, …).
- It is explicitly **not an Interlingua**: it is heavily biased toward English and does not try to be language-neutral.
- Smatch evaluation: https://aclanthology.org/P13-2131/ · Cai, Knight (2013).

### Source 6: Smatch, the AMR metric

**URL:** https://aclanthology.org/P13-2131/ · Cai, Knight (2013)

- An AMR is a conjunction of triples: `instance(x, concept)`, `relation(x, y)`, `attribute(x, value)`.
- Variable names are arbitrary, so comparing two AMRs requires a **one-to-one alignment of variables**. Score = maximum F1 over matched triples across all alignments.
- Finding the optimal alignment is **NP-complete**. Practical solvers: ILP for exact answers, or hill-climbing from a random / smart initial mapping by moving or swapping mappings. Smatch is the hill-climbed approximation, not the exact optimum.
- Same idea applies to any labeled graph: align nodes, then count matching edges.

### Source 7: Rhetorical Structure Theory and the RST Discourse Treebank

**URLs:** https://doi.org/10.1515/text.1.1988.8.3.243 (Mann, Thompson 1988) · https://aclanthology.org/W01-1605/ (Carlson, Marcu, Okurowski 2001)

- RST models a text as a tree of spans linked by **rhetorical relations** (Elaboration, Contrast, Cause, Evidence, Background …). Relations may be **mononuclear** (a nucleus plus a satellite: the nucleus is the more essential span, the satellite supports it) or **multinuclear** (spans of equal weight).
- RST-DT: **385** Wall Street Journal articles, **over 176,000 words**, **21,789** elementary discourse units (EDUs), average **458.14 words** per document and **8.1 words** per EDU. **53** documents (13.8%) were double-tagged.
- The final inventory is **78 relations** (53 mononuclear + 25 multinuclear) grouped into **16 classes**. Examples of classes: Attribution, Background, Cause, Comparison, Condition, Contrast, Elaboration, Enablement, Evaluation, Explanation, Joint, Manner-Means, Topic-Comment, Summary, Temporal, Topic-Change.
- Inter-annotator agreement improved from about **0.60 to 0.79** at the relation level, **0.70 to 0.88** at nuclearity, **0.77 to 0.92** at spans over the course of the project.

### Source 8: Centering Theory

**URL:** https://aclanthology.org/J95-2003/ · Grosz, Joshi, Weinstein (1995), *Computational Linguistics* 21(2)

- Centering models **local coherence**: how an utterance connects to the one before it and how that shapes the choice of referring expression.
- Each utterance U has an ordered set of **forward-looking centers Cf(U)** and (except the first) exactly one **backward-looking center Cb(U)**. The Cb of U(n+1) is the most highly ranked element of Cf(Un) that is realized in U(n+1).
- Three transition types across a pair of utterances:
  - **CONTINUE:** Cb stays the same and is the most highly ranked element of Cf.
  - **RETAIN:** Cb stays the same but is not the most highly ranked.
  - **SHIFT:** Cb changes.
- **Rule 1** (realization): if any element of Cf(Un) is realized by a pronoun in U(n+1), then the Cb must be realized by a pronoun too.
- **Rule 2** (preference): sequences of continuation are preferred over retention, and retention over shifting.
- The intuition: fewer center transitions = less inference work for the hearer = more coherent text. A shift is not automatically a segment boundary; centers can shift inside one segment.

### Source 9: The Penn Discourse Treebank 2.0

**URL:** https://aclanthology.org/L08-1093/ · Prasad et al. (2008)

- PDTB annotates **discourse relations and their two arguments** over the **1 million word** Wall Street Journal corpus. Arguments are `Arg1` and `Arg2`; for an explicit connective, `Arg2` is the argument the connective binds, and `Arg1` is the other one. Linear order can be Arg1–Arg2, Arg2–Arg1, or Arg2 embedded in Arg1.
- **40,600 relation tokens** in PDTB-2.0: Explicit **18,459**, Implicit **16,224**, AltLex **624**, EntRel **5,210**, NoRel **254**. There are 100 types of explicit connectives and 102 types of implicit ones.
- Explicit: a connective is present. Implicit: no connective, annotators insert the best one (`because`, `then`, …). AltLex: the relation is lexicalized by a non-connective expression. EntRel: only an entity-based relation is perceived. NoRel: no relation.
- Senses are hierarchical. Four top classes: **TEMPORAL, CONTINGENCY, COMPARISON, EXPANSION**, each with types and subtypes (e.g. CONTINGENCY → Cause → reason / result).
- PDTB also annotates **attribution** (who asserts each argument / the relation) and **scopal polarity** (a negated attribution verb can reverse the polarity of the embedded content). Of 35,136 Explicit + Implicit + AltLex tokens, 34,544 are plain assertions, 254 beliefs, 86 factives and 252 eventualities.

### Source 10: Entity-grid coherence

**URL:** https://aclanthology.org/J08-1001/ · Barzilay, Lapata (2008), *Computational Linguistics* 34(1)

- Represent a text as an **entity grid**: rows = sentences, columns = entities, each cell = the entity's grammatical role in that sentence (subject, object, other, or absent).
- Coherence becomes a distribution over entity transition patterns, learned from coherent texts. The model records distributional, syntactic and referential information about entities.
- Coherence is reframed as a **learning task**: the same representation supports text ordering, summary coherence evaluation and readability assessment.
- This is the bridge between symbolic centering (which entity is central?) and statistical discourse modeling (how do entity patterns distribute?).

### Source 11: Dialogue acts and the Switchboard-DAMSL corpus

**URL:** https://aclanthology.org/J00-3003/ · Stolcke et al. (2000), *Computational Linguistics* 26(3)

- A dialogue act is the speech-act-like function of an utterance: STATEMENT, QUESTION, BACKCHANNEL, AGREEMENT, DISAGREEMENT, APOLOGY …
- SWBD-DAMSL has about **50 basic tags** that combine with diacritics into roughly **220** used combinations; the modeling experiments use a reduced set of **42 mutually exclusive** utterance types.
- Data: **1,155** Switchboard conversations, **205,000 utterances**, **1.4 million words** (training: 1,115 conversations, 198K utterances).
- Model: an HMM whose hidden states are dialogue acts, with a dialogue-act n-gram (the discourse grammar) plus lexical, collocational and prosodic cues for each act. The bigram discourse model is near-optimal, which matches the adjacency-pair structure of conversation: 30% of yes-no questions are followed by yes answers, 14% by no answers; statements elicit backchannels 26% of the time.
- Accuracy: **71%** on word transcripts, **65%** on automatically recognized words and prosody, vs **35%** chance and **84%** human agreement.

### Source 12: MultiWOZ

**URL:** https://aclanthology.org/D18-1547/ · Budzianowski et al. (2018), EMNLP

- A large-scale **multi-domain** Wizard-of-Oz corpus of human-human written conversations: about **10k dialogues** in total, **8,438** in the training split, **115,424 turns**, **1.5M tokens**.
- **7 domains:** Attraction, Hospital, Police, Hotel, Restaurant, Taxi, Train. Dialogues are annotated with dialogue states and system dialogue acts, so the same corpus supports NLU, state tracking, NLG and end-to-end training.
- It was at least an order of magnitude larger than earlier structured dialogue corpora, and became a standard benchmark for belief tracking and dialogue policy.

### Source 13: POMDP dialogue systems

**URL:** https://doi.org/10.1109/jproc.2012.2225812 · Young, Gašić, Thomson, Williams (2013), *Proceedings of the IEEE*

- Treat a spoken dialogue system as a **POMDP**: the true user goal is hidden, ASR gives noisy observations, and the system maintains a **belief distribution** over states instead of committing to one transcript.
- The belief state is updated after every turn; the policy maps belief states to actions, and can be optimized by reinforcement learning against a reward (task success, dialogue length, user satisfaction).
- Why it matters: a pipeline that commits to one ASR hypothesis propagates errors; keeping uncertainty lets the policy ask a clarification question when the belief is spread out.

### Source 14: ELIZA and the first chatbot

**URL:** https://doi.org/10.1145/365153.365168 · Weizenbaum (1966), *Communications of the ACM* 9(1)

- ELIZA matches input patterns against a script and substitutes words (e.g. the DOCTOR script turns "I am unhappy" into "How long have you been unhappy?"). There is no model of meaning, no state beyond the conversation text, and no learning.
- It is still the reference point for the difference between *surface conversation* and *understanding*: fluent turn-taking is not the same as semantic interpretation.

### Source 15: Dialogue state tracking survey

**URL:** https://aclanthology.org/2021.sigdial-1.25/ · SIGDIAL 2021

- Surveys neural DST for task-oriented dialogue: the state is a set of (domain, slot, value) pairs, updated every turn.
- Evaluation is commonly **joint goal accuracy** (all slots correct for a turn) and slot-level accuracy/F1. Joint accuracy is strict: one wrong slot marks the whole turn wrong.
- Neural approaches range from classification over candidate values, to copying / generation of values, to end-to-end state tracking. The survey groups them by how they handle unseen values and ontology.

---

## Predicate-argument semantics: what the role labels buy

The role inventory question has no single answer:

| Inventory | Unit | Roles | Strength | Weakness |
|---|---|---|---|---|
| Thematic roles | verb-general | Agent, Patient, Instrument … | small, intuitive | vague, no agreed list |
| FrameNet | frame | frame elements (Buyer, Goods, Money) | precise, tied to meaning | many frames, lexical gaps |
| PropBank | verb frameset | Arg0, Arg1, …, ArgM | broad coverage, good agreement | numbered roles are not meanings |
| AMR | whole sentence | graph nodes + ~100 relations | captures full sentence meaning | parser/eval harder; English-biased |

SRL is the task of assigning the roles. The classical pipeline is: parse → extract candidate constituents → classify each as a role or not → label → enforce constraints (e.g. no overlapping arguments). The features are mostly syntactic (phrase type, path to predicate, voice, head word, position) plus lexical statistics.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="PropBank roles for describe-01 on the left: Arg0 the man, Arg1 the mission, Arg2 a disaster. On the right the same content as an AMR graph with describe-01 at the top and three edges to man, mission and disaster.">
<defs><marker id="r318b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">describe-01: roles are verb-specific</text>
<text class="h" x="20" y="52">PropBank</text>
<rect class="bx" x="20" y="62" width="180" height="28"/>
<text class="mono s" x="110" y="81" text-anchor="middle">describe-01</text>
<text class="s" x="30" y="114">Arg0  the man</text>
<text class="s" x="30" y="138">Arg1  the mission</text>
<text class="s" x="30" y="162">Arg2  a disaster</text>
<text class="s m" x="30" y="192">Arg2 is not a recipient;</text>
<text class="s m" x="30" y="210">it is what the mission is</text>
<text class="s m" x="30" y="228">described as.</text>
<text class="h" x="250" y="52">AMR graph</text>
<rect class="bxa" x="320" y="62" width="110" height="32"/>
<text class="mono s" x="375" y="83" text-anchor="middle">describe-01</text>
<rect class="bx" x="250" y="140" width="90" height="30"/>
<text class="mono s" x="295" y="160" text-anchor="middle">man</text>
<rect class="bx" x="370" y="140" width="90" height="30"/>
<text class="mono s" x="415" y="160" text-anchor="middle">mission</text>
<rect class="bxw" x="370" y="230" width="90" height="30"/>
<text class="mono s" x="415" y="250" text-anchor="middle">disaster</text>
<path class="ln" d="M330,94 C315,110 305,122 297,140" marker-end="url(#r318b)"/>
<text class="s m" x="292" y="118">:arg0</text>
<path class="ln" d="M390,94 C400,110 408,122 412,140" marker-end="url(#r318b)"/>
<text class="s m" x="408" y="118">:arg1</text>
<path class="ln" d="M370,94 C360,140 370,190 400,230" marker-end="url(#r318b)"/>
<text class="s m" x="342" y="190">:arg2</text>
<text class="s m" x="240" y="288" text-anchor="middle">nodes = variables, edges = relations</text>
</svg>
<figcaption>The same analysis in two notations: numbered PropBank roles on the left, a labeled graph on the right. The AMR reuses the PropBank frameset, but makes the relations explicit edges.</figcaption>
</figure>

### SRL: what actually improved

- 2002: statistical classifiers over syntactic constituents, trained on FrameNet (82% role accuracy on presegmented constituents).
- 2005: shared task with 19 systems, best combined F1 79.44 (WSJ), best single 75.04, and a 10-point cross-domain drop.
- 2016: path-based LSTMs over dependency trees (PathLSTM) reach 87.7 F1 in-domain on CoNLL-2009.
- 2017: deep BiLSTM ensembles with constrained decoding reach 83.2 F1 on CoNLL-2005.
- The recurring lesson: syntax matters, ensembling over parses helps, and domain shift hurts more than model choice.

## Discourse coherence: three theories, one problem

Coherence is not cohesion. Cohesion is the surface glue (pronouns, connectives, repeated nouns); coherence is the semantic and intentional structure the reader reconstructs. Hobbs (1979) argued that pronoun interpretation and coherence are solved together: a pronoun is resolved by finding the interpretation that makes the discourse coherent.

The three theories here answer different questions:

- **RST** answers: what is the hierarchical structure of the text? It gives a tree over spans with labeled relations. It is the most complete structural account, and the hardest to annotate (78 relations, κ ≈ 0.79).
- **Centering** answers: which entity is the local focus, and how does that constrain pronouns? It gives Cf/Cb and a transition type per utterance pair. It is small, predictive, and testable.
- **PDTB** answers: which relation holds between two spans, and what are the arguments? It gives a flat, lexicalized annotation with explicit/implicit connectives and rich senses. It is easier to agree on than a full RST tree.

They are complementary: RST gives the tree, PDTB gives the relation labels and arguments, centering gives the entity-level salience that RST and PDTB both ignore.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: an RST tree for We moved to AWS because the old servers were slow, with Explanation as nucleus over span 1 and satellite over span 2. Right: the PDTB annotation of the same sentence, with Arg1 We moved to AWS, Arg2 the old servers were slow, the connective because, and the sense Contingency Cause reason.">
<defs><marker id="r318c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">RST: a tree</text>
<rect class="bx" x="20" y="45" width="190" height="34"/>
<text class="s" x="115" y="67" text-anchor="middle">We moved to AWS</text>
<rect class="bxa" x="65" y="105" width="100" height="28"/>
<text class="s" x="115" y="124" text-anchor="middle">Explanation</text>
<rect class="bx" x="20" y="165" width="190" height="34"/>
<text class="s" x="115" y="187" text-anchor="middle">the servers were slow</text>
<path class="ln" d="M115,105 V79" marker-end="url(#r318c)"/>
<path class="ln" d="M115,133 V165" marker-end="url(#r318c)"/>
<text class="s m" x="125" y="96">N</text>
<text class="s m" x="125" y="155">S</text>
<text class="s m" x="20" y="225">N = nucleus, S = satellite</text>
<text class="h" x="260" y="22">PDTB: a relation</text>
<rect class="bx" x="260" y="45" width="200" height="34"/>
<text class="s" x="360" y="67" text-anchor="middle">Arg1: We moved to AWS</text>
<rect class="bxo" x="330" y="105" width="60" height="28"/>
<text class="mono s" x="360" y="124" text-anchor="middle">because</text>
<rect class="bx" x="260" y="165" width="200" height="34"/>
<text class="s" x="360" y="187" text-anchor="middle">Arg2: the servers were slow</text>
<path class="la" d="M360,105 V79" marker-end="url(#r318c)"/>
<path class="la" d="M360,133 V165" marker-end="url(#r318c)"/>
<text class="s ac" x="260" y="225">CONTINGENCY › Cause › reason</text>
<text class="s m" x="260" y="245">Arg2 is what 'because' binds</text>
</svg>
<figcaption>RST and PDTB annotate the same two spans, but RST records a tree with nucleus/satellite, while PDTB records a relation with two arguments and a sense.</figcaption>
</figure>

### Centering in one example

For *Susan gave Betsy a pet hamster. She reminded her that such hamsters were quite shy.*:

- Cf of the first utterance is an ordered set of the entities: roughly ⟨Susan, Betsy, hamster⟩.
- Cb of the second utterance is the highest-ranked Cf element realized there: Susan.
- If Susan is also the most highly ranked Cf of the second utterance, the transition is CONTINUE; if some other entity outranks her, RETAIN; if the Cb changes, SHIFT.

Rule 1 explains why *She reminded her …* is fine but *Susan reminded her …* (with a pronoun for Betsy) is not: once a pronoun is used, the Cb must be pronominalized too.

### Discourse parsing today

- RST parsing: predict the tree (spans + nuclearity + relation), usually with chart parsing or transition-based parsers.
- PDTB parsing: classify explicit connectives, then insert and classify implicit relations. Implicit relations need world knowledge and are the hard part.
- Neural discourse parsers exist, but evaluation is still dominated by the treebank's annotation conventions rather than by downstream usefulness.

## Dialogue systems: meaning across turns

### Dialogue acts

A dialogue act is the function of an utterance, not its form. "It's cold in here" can be a statement, a request to close the window, or an indirect offer. SwDA shows the modeling recipe: hidden act sequence + n-gram discourse grammar + lexical/prosodic observations. The bigram being near-optimal is a fact about conversation (adjacency pairs), not a limitation of the model.

### The classical pipeline

ASR → NLU (intent + slots) → dialogue state tracking (belief over (domain, slot, value)) → policy (next action) → NLG (text) → TTS.

Each stage has its own metric: word error rate, intent accuracy, slot F1, joint goal accuracy, task success, BLEU / inform rate for NLG. Errors compound: the POMDP view exists precisely because a hard decision at ASR or NLU destroys information that a policy could use.

### MultiWOZ and the benchmark era

MultiWOZ made multi-domain, multi-turn state tracking a standard task. A dialogue state is a set of slot-value pairs (e.g. `hotel-area = east`), and joint goal accuracy requires every slot in a turn to be right. The corpus also supports end-to-end response generation and system-act prediction.

### What LLMs changed

- NLU, DST and NLG collapse into one prompt or one model; the "state" can be a JSON object the model updates.
- Tool calls replace the policy's action set in many systems.
- Evaluation moves to task success and human judgment; joint goal accuracy is still used where the state is explicit.
- What does not collapse: the need for a state, for grounding to a database, and for a notion of task success.

## What the numbers say

| Fact | Number | Source |
|---|---|---|
| PropBank verbs / framesets | 3,300+ / 4,500+ | Palmer et al. 2005 |
| PropBank frameset agreement | 94% | Palmer et al. 2005 |
| CoNLL-2005 best combined F1 (WSJ) | 79.44 | Carreras & Màrquez 2005 |
| CoNLL-2005 best single F1 | 75.04 | Carreras & Màrquez 2005 |
| Cross-domain drop (Brown) | ≈ 10 F1 | Carreras & Màrquez 2005 |
| Deep SRL F1 (CoNLL-2005) | 83.2 | He et al. 2017 |
| AMR relations | ≈ 100 | Banarescu et al. 2013 |
| RST-DT documents / words / EDUs | 385 / 176K / 21,789 | Carlson et al. 2001 |
| RST-DT relations / classes | 78 / 16 | Carlson et al. 2001 |
| PDTB-2.0 relation tokens | 40,600 | Prasad et al. 2008 |
| PDTB explicit / implicit | 18,459 / 16,224 | Prasad et al. 2008 |
| SwDA conversations / utterances | 1,155 / 205K | Stolcke et al. 2000 |
| SwDA accuracy (transcript) | 71% | Stolcke et al. 2000 |
| MultiWOZ dialogues / domains | ≈ 10K / 7 | Budzianowski et al. 2018 |

## What survives the LLM era

- **Role labels survive as data.** PropBank/FrameNet-style annotations are how you evaluate whether a model knows who did what to whom; LLMs can prompt-label roles but still need the gold inventory.
- **AMR survives as a semantic testbed.** It is one of the few whole-sentence meaning representations with a standard metric (Smatch) and a long parsing history.
- **Discourse relations survive as an evaluation gap.** LLMs produce coherent text, but implicit relation classification and full RST parsing are still hard, and coherence is still mostly judged by humans.
- **Dialogue acts survive as schema.** The names change (tool call, intent, slot), the distinction between what was said and what was meant does not.
- **State survives.** Every assistant that books, buys or edits something needs to know the current state; the POMDP view is the honest version of that.

## Open questions

- Can LLMs replace the full SRL pipeline, or do they just move the errors from spans to roles?
- Is Smatch the right objective for AMR, given that it ignores variable alignment quality and graph structure beyond triples?
- Do RST trees and PDTB relations help downstream tasks, or are they mainly descriptive?
- What is the dialogue analogue of a parse tree: a belief state, a plan, or the transcript itself?
- How do you evaluate coherence and dialogue success without a human in the loop?

## Sources

- PropBank: https://aclanthology.org/J05-1004/ (doi:10.1162/0891201053630264)
- FrameNet: https://aclanthology.org/C98-1013/ (doi:10.3115/980845.980860)
- Gildea & Jurafsky 2002: https://aclanthology.org/J02-3001/ (doi:10.1162/089120102760275983)
- CoNLL-2005 SRL: https://aclanthology.org/W05-0620/
- AMR: https://aclanthology.org/W13-2322/
- Smatch: https://aclanthology.org/P13-2131/
- RST: https://doi.org/10.1515/text.1.1988.8.3.243
- RST-DT: https://aclanthology.org/W01-1605/
- Centering: https://aclanthology.org/J95-2003/
- PDTB-2.0: https://aclanthology.org/L08-1093/
- Entity grid: https://aclanthology.org/J08-1001/ (doi:10.1162/coli.2008.34.1.1)
- Switchboard-DAMSL: https://aclanthology.org/J00-3003/
- MultiWOZ: https://aclanthology.org/D18-1547/
- POMDP review: https://doi.org/10.1109/jproc.2012.2225812
- ELIZA: https://doi.org/10.1145/365153.365168
- Grosz & Sidner 1986: https://aclanthology.org/J86-3001/
- Hobbs 1979: https://doi.org/10.1207/s15516709cog0301_4
- PathLSTM: https://aclanthology.org/P16-1113/
- Deep SRL: https://aclanthology.org/P17-1044/
- Deep RL dialogue: https://aclanthology.org/D16-1127/
- DST survey: https://aclanthology.org/2021.sigdial-1.25/

---

<!-- Continue appending research findings as we go -->
