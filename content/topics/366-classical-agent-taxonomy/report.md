# 366 — Classical agent taxonomy

**Part:** 10 Agents › What an Agent Is — the LLM Core
**Status:** done
**Started:** 2026-12-20
**Method:** Read the primary survey (Müller 1998) and the TouringMachines report (Ferguson 1992) first, cross-check with Russell & Norvig's agent classes and the BDI line, then map the classical families onto today's LLM agents.

## What we are looking at

An **agent** is something that perceives its environment and acts on it. The taxonomy that grew out of the 1980s–90s AI and robotics literature sorts agents by **where the decision comes from**:

- **Reactive** agents decide from the current percept, through fixed situation→action rules, with no (or a very thin) world model.
- **Deliberative** agents keep a symbolic model of the world and decide by inference or planning over it.
- **Hybrid** agents run both, in layers, and arbitrate between them.

This is a taxonomy of *control architecture*, not of task or embodiment. Müller (1998) puts it plainly: "The architecture of an agent describes its modules and capabilities, and how these operate together." The same robot, chatbot or trading bot can be built in any of the three styles.

The taxonomy matters because each family buys a different guarantee. Reactive buys speed and robustness; deliberative buys goal-directedness; hybrid tries to buy both and pays in complexity.

<figure class="dg">
<svg viewBox="0 0 520 238" role="img" aria-label="Comparison table of reactive, deliberative and hybrid agents across world model, decision, speed, strength and example.">
<text class="h" x="14" y="24">Three families of control</text>
<rect class="bxa" x="122" y="40" width="122" height="30" rx="4"/>
<text class="s ac" x="183" y="60" text-anchor="middle">Reactive</text>
<rect class="bxa" x="252" y="40" width="122" height="30" rx="4"/>
<text class="s ac" x="313" y="60" text-anchor="middle">Deliberative</text>
<rect class="bxa" x="382" y="40" width="122" height="30" rx="4"/>
<text class="s ac" x="443" y="60" text-anchor="middle">Hybrid</text>
<text class="s m" x="14" y="98">World model</text>
<text class="s" x="183" y="98" text-anchor="middle">none / thin</text>
<text class="s" x="313" y="98" text-anchor="middle">symbolic</text>
<text class="s" x="443" y="98" text-anchor="middle">one per layer</text>
<text class="s m" x="14" y="126">Decision</text>
<text class="s" x="183" y="126" text-anchor="middle">reflex rules</text>
<text class="s" x="313" y="126" text-anchor="middle">inference, plan</text>
<text class="s" x="443" y="126" text-anchor="middle">layer arbitrates</text>
<text class="s m" x="14" y="154">Speed</text>
<text class="s ok" x="183" y="154" text-anchor="middle">fast</text>
<text class="s wa" x="313" y="154" text-anchor="middle">slow</text>
<text class="s" x="443" y="154" text-anchor="middle">mixed</text>
<text class="s m" x="14" y="182">Strength</text>
<text class="s" x="183" y="182" text-anchor="middle">robust</text>
<text class="s" x="313" y="182" text-anchor="middle">goal-directed</text>
<text class="s" x="443" y="182" text-anchor="middle">both</text>
<text class="s m" x="14" y="210">Example</text>
<text class="s mono" x="183" y="210" text-anchor="middle">Subsumption</text>
<text class="s mono" x="313" y="210" text-anchor="middle">BDI, STRIPS</text>
<text class="s mono" x="443" y="210" text-anchor="middle">3T, TouringMachines</text>
</svg>
<figcaption>The three families differ mainly in how much world model they carry and how they turn that model into action.</figcaption>
</figure>

## Reactive agents: decide now, from what you see

Müller (1998) defines this thread as agents "built according to the behaviour-based paradigm, [with] no — or at most a very simple — internal representation of the world, and [a] tight coupling of perception and action." The design assumption is Simon's: the complexity of the behaviour can reflect the complexity of the *environment* instead of a complex internal design.

The canonical example is Brooks' **subsumption architecture** (Brooks 1986, "A robust layered control system for a mobile robot"). Müller's description: "an activity-oriented decomposition of the system into independent activity producers which are working in parallel." Each layer is a behaviour (avoid obstacles, wander, explore) wired directly from sensors to actuators. There is no central world model and no place where all the percepts are fused; layers exchange almost no representational information.

Layers are combined by two mechanisms:

- **Inhibition** removes the *output* of a lower layer for a fixed time.
- **Suppression** substitutes the *input* to a lower layer.

A higher layer "subsumes" a lower one when it wants control. That is the whole arbitration policy: like priority interrupts wiring behaviours together, not like a planner choosing among them. Brooks' slogan for this line is "Intelligence without representation" (Brooks 1991).

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Subsumption architecture: sensors feed three parallel layers, each layer drives the actuators, and higher layers inhibit or suppress lower ones.">
<defs><marker id="r366s1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="20">Subsumption: behaviour layers</text>
<rect class="bx" x="20" y="118" width="70" height="40" rx="5"/>
<text class="s" x="55" y="143" text-anchor="middle">senses</text>
<rect class="bx" x="400" y="118" width="64" height="40" rx="5"/>
<text class="s" x="432" y="143" text-anchor="middle">acts</text>
<path class="gr" d="M110,54 V222"/>
<path class="gr" d="M370,54 V222"/>
<path class="ln" d="M90,138 H110"/>
<path class="ln" d="M110,54 H150"/>
<path class="ln" d="M110,138 H150"/>
<path class="ln" d="M110,222 H150"/>
<rect class="bxw" x="150" y="34" width="180" height="40" rx="5"/>
<text class="s wa" x="162" y="59">L3 · explore</text>
<rect class="bxa" x="150" y="118" width="180" height="40" rx="5"/>
<text class="s ac" x="162" y="143">L2 · wander</text>
<rect class="bxo" x="150" y="202" width="180" height="40" rx="5"/>
<text class="s ok" x="162" y="227">L1 · avoid</text>
<path class="ln" d="M330,54 H370"/>
<path class="ln" d="M330,138 H370"/>
<path class="ln" d="M330,222 H370"/>
<path class="ln" d="M370,138 H400"/>
<path class="la dash" d="M250,74 V114" marker-end="url(#r366s1a)"/>
<text class="s ac" x="256" y="98">inhibit</text>
<path class="la dash" d="M250,158 V198" marker-end="url(#r366s1a)"/>
<text class="s ac" x="256" y="182">suppress</text>
</svg>
<figcaption>Every layer reads the sensors and writes the actuators; a higher layer takes over by inhibiting or suppressing a lower one.</figcaption>
</figure>

What reactive agents gain: speed (no reasoning step), robustness (one broken layer does not take the agent down), and a tight perception-action loop that handles a changing world. What they lose: goal-directed behaviour that spans time. Müller notes that subsumption robots explored rooms and built maps, "however, to our knowledge, so far there are no subsumption-based robots that can do complex tasks requiring means-end reasoning and/or cooperation."

Russell & Norvig's **simple reflex agent** is the minimal version of this idea: condition-action rules matched against the current percept. Their **model-based reflex agent** adds internal state to track the unobserved part of the world, which is already the first step towards deliberation.

## Deliberative agents: model the world, then reason

The deliberative tradition assumes "that agents maintain an internal representation of their world, and that there is an explicit mental state which can be modified by some form of symbolic reasoning" (Müller 1998). It descends from the **physical symbol system hypothesis** (Newell & Simon 1976) and from AI planning, whose first system, **STRIPS** (Fikes & Nilsson 1971), represented the world as a set of logical facts and searched over operators with preconditions and effects.

The pipeline is sense → update model → reason/plan → act. Because the plan is computed over a model before acting, it can be evaluated, explained and optimised; because it is computed, it costs time, and it depends on the model being right.

The most influential deliberative architecture is **BDI** (beliefs, desires, intentions). Beliefs are what the agent thinks the world is; desires are what it wants; intentions are the committed goals it is currently pursuing. Bratman, Israel & Pollack's **IRMA** (1987) is the pragmatic ancestor: an intention structure, a means-end reasoner, an opportunity analyser and a filter that keeps new options consistent with current intentions. Rao & Georgeff (1991, 1995) turned BDI into a formal modal logic and an interpreter. Müller's summary of why intentions matter: they stop an agent from re-deliberating every option on every cycle, which is what makes resource-bounded reasoning possible.

<figure class="dg">
<svg viewBox="0 0 460 260" role="img" aria-label="The deliberative loop: sense, update the model, choose or plan, act, and repeat; beliefs, desires and intentions live in the middle.">
<defs><marker id="r366s2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="20">Deliberative loop</text>
<rect class="bxa" x="150" y="24" width="140" height="40" rx="5"/>
<text class="s" x="220" y="49" text-anchor="middle">sense</text>
<rect class="bxa" x="310" y="110" width="130" height="40" rx="5"/>
<text class="s" x="375" y="135" text-anchor="middle">update model</text>
<rect class="bxa" x="150" y="196" width="140" height="40" rx="5"/>
<text class="s" x="220" y="221" text-anchor="middle">plan / choose</text>
<rect class="bxa" x="20" y="110" width="120" height="40" rx="5"/>
<text class="s" x="80" y="135" text-anchor="middle">act</text>
<path class="ln" d="M290,44 H375 V106" marker-end="url(#r366s2a)"/>
<text class="s m" x="340" y="70" text-anchor="middle">percept</text>
<path class="ln" d="M375,150 V216 H294" marker-end="url(#r366s2a)"/>
<text class="s m" x="340" y="190" text-anchor="middle">reason</text>
<path class="ln" d="M150,216 H80 V154" marker-end="url(#r366s2a)"/>
<text class="s m" x="112" y="190" text-anchor="middle">commit</text>
<path class="ln dash" d="M80,110 V44 H146" marker-end="url(#r366s2a)"/>
<text class="s m" x="112" y="70" text-anchor="middle">world</text>
<text class="s ac" x="220" y="128" text-anchor="middle">BDI state</text>
<text class="s m" x="220" y="148" text-anchor="middle">beliefs · desires · intentions</text>
</svg>
<figcaption>The model sits between sensing and acting, so every action goes through an explicit reasoning step.</figcaption>
</figure>

The cost is the classic AI cost. Reasoning over a full symbolic model is expensive and, in an open world, not tractable; the model can be wrong or stale; and a planning agent reacts to a surprise only after it has finished its current plan. Müller: "most deliberative systems are based on general-purpose reasoning mechanisms which are not tractable, and which are much less reactive."

## Hybrid agents: put both in layers and arbitrate

The hybrid answer is to run reactive and deliberative components side by side, each in its own layer, with a control mechanism deciding who acts. Müller's footnote gives the sharp definition: "We call an architecture hybrid if it makes use of differing means of representation or mechanisms of control in different layers."

The best-documented example is **TouringMachines** (Ferguson 1992), which has three concurrent layers:

- a **reactive layer** for fast responses to immediate events,
- a **planning layer** that pursues the agent's current goals,
- a **modelling layer** that predicts and reasons about other agents.

Each layer is independently connected to perception and action, and an enveloping **control framework** mediates between them with **censor** rules (filter what a layer perceives) and **suppressor** rules (filter what a layer does). Ferguson notes these resemble Minsky's suppressor-agents and censor-agents from *Society of Mind*.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="TouringMachines: perception feeds a modelling, a planning and a reactive layer, all feeding action; a control framework with censor and suppressor rules mediates between layers.">
<defs><marker id="r366s3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="20">TouringMachines: three layers</text>
<rect class="bx" x="14" y="120" width="54" height="40" rx="5"/>
<text class="s" x="41" y="145" text-anchor="middle">senses</text>
<rect class="bx" x="76" y="120" width="60" height="40" rx="5"/>
<text class="s" x="106" y="145" text-anchor="middle">perceive</text>
<rect class="bx" x="320" y="120" width="56" height="40" rx="5"/>
<text class="s" x="348" y="145" text-anchor="middle">action</text>
<rect class="bx" x="392" y="120" width="66" height="40" rx="5"/>
<text class="s" x="425" y="145" text-anchor="middle">world</text>
<path class="ln" d="M68,140 H76"/>
<path class="ln" d="M136,140 H148"/>
<path class="gr" d="M148,88 V192"/>
<path class="ln" d="M148,88 H170"/>
<path class="ln" d="M148,140 H170"/>
<path class="ln" d="M148,192 H170"/>
<path class="gr" d="M308,88 V192"/>
<path class="ln" d="M290,88 H308"/>
<path class="ln" d="M290,140 H308"/>
<path class="ln" d="M290,192 H308"/>
<path class="ln" d="M308,140 H320"/>
<path class="ln" d="M376,140 H392"/>
<rect class="bxw" x="170" y="68" width="120" height="40" rx="5"/>
<text class="s wa" x="230" y="93" text-anchor="middle">M · modelling</text>
<rect class="bxa" x="170" y="120" width="120" height="40" rx="5"/>
<text class="s ac" x="230" y="145" text-anchor="middle">P · planning</text>
<rect class="bxo" x="170" y="172" width="120" height="40" rx="5"/>
<text class="s ok" x="230" y="197" text-anchor="middle">R · reactive</text>
<path class="la dash" d="M262,108 V116" marker-end="url(#r366s3a)"/>
<path class="la dash" d="M262,160 V168" marker-end="url(#r366s3a)"/>
<rect class="bx dash" x="70" y="44" width="372" height="200" rx="8"/>
<text class="s m" x="256" y="264" text-anchor="middle">control framework: censors filter inputs, suppressors filter outputs</text>
</svg>
<figcaption>Each layer sees and acts on its own; the control framework decides what each layer is allowed to see and do.</figcaption>
</figure>

Müller lists why layering caught on: it modularises the agent, makes parallel execution possible (so reactivity rises while planning continues), and lets each layer carry only the knowledge it needs. The same idea appears as **3T** (Gat's three-layer architecture: reactive, sequencing, deliberative) and in Firby's **RAPs** (Reactive Action Packages), where a planner sketches a plan and a reactive executor fills in the details at run time.

The price of hybrid design is in the arbitration: when the layers disagree, who wins? Censors and suppressors, priorities, or a full meta-controller are all answers, and each is a place where the system can behave surprisingly.

## The other taxonomy: Russell & Norvig's five classes

Russell & Norvig sort agents by how much they represent and reason, which cuts across the three families above:

1. **Simple reflex** — condition-action rules on the percept.
2. **Model-based reflex** — internal state tracks the unobserved world.
3. **Goal-based** — considers the future consequences of actions against a goal.
4. **Utility-based** — attaches a value to outcomes, so it can compare goals and handle uncertainty.
5. **Learning** — improves its behaviour from experience.

The first two are reactive in spirit; the next two are deliberative in spirit; learning is a dimension that can sit on top of any of them. A BDI agent is goal- or utility-based plus a commitment scheme; a subsumption robot is simple reflex layers.

## Wooldridge & Jennings: what an agent is, before how it is built

Wooldridge & Jennings (1995) define an agent by four properties, which is a useful complement to the architecture taxonomy:

- **autonomy** — operates without direct human intervention,
- **reactivity** — perceives and responds to its environment,
- **pro-activeness** — takes initiative towards goals,
- **social ability** — interacts with other agents.

Reactive architectures optimise reactivity; deliberative architectures optimise pro-activeness; hybrid architectures are an attempt to hold both. Autonomy and social ability are orthogonal and matter for multi-agent systems.

## Why this matters for LLM agents

A modern LLM agent is a hybrid, and the classical names still fit:

- the **LLM** is the deliberative core: it holds a world model (in context and weights), reasons and plans;
- **tool calls** are the reactive layer: a fixed schema maps a request to an immediate action in the world;
- the **agent loop** (reason → act → observe) is the arbitration framework, deciding when to keep planning and when to just act;
- **memory and retrieved context** play the role of the modelling layer: they track state that the current percept does not show.

The ReAct pattern (reason + act interleaved) is exactly the hybrid trade-off: a reasoning trace between actions, so the agent gets deliberation without losing the tight feedback loop. And the classic failure modes return with the classic names: a reactive LLM agent loops on the same tool call (no model to notice), and a deliberative one over-plans without checking the world (a stale model).

## Takeaways

- The taxonomy asks one question: is the decision in the percept, in a model, or in an arbitration between layers?
- Reactive = fast, robust, no means-end reasoning. Deliberative = goal-directed, slow, model-dependent. Hybrid = both, at the cost of arbitration complexity.
- Layers in a hybrid are not just code structure; each layer may have a different representation and control mechanism (Müller).
- Russell & Norvig's five classes are a second axis (how much model and reasoning), not a replacement.
- LLM agents sit squarely in the hybrid family, and the classical failure modes are a good checklist for agent bugs.
