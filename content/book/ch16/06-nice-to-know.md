# Nice to Know

*The uncomfortable questions behind the comfortable abstractions*

## Idea
Some AI questions have no clean answer, but builders still face them. This section maps them: alignment, existential risk, autonomous weapons, deepfakes, accountability, jobs, environmental cost, data sovereignty, moral status, and the researcher's own responsibility.

## Picture
```mermaid
flowchart LR
    accTitle: Nice to Know
    accDescr: Flowchart: Alignment: specify vs mean; Existential risk vs present harm; Lethal autonomous weapons; Deepfakes: detection vs provenance; Algorithmic accountability; Labor ...
  A["Alignment:<br/>specify vs mean"] --> B["Existential risk<br/>vs present harm"]
  B --> C["Lethal autonomous<br/>weapons"]
  C --> D["Deepfakes:<br/>detection vs provenance"]
  D --> E["Algorithmic<br/>accountability"]
  E --> F["Labor<br/>displacement"]
  F --> G["Environmental<br/>justice"]
  G --> H["Data sovereignty,<br/>AI colonialism"]
  H --> I["Consciousness and<br/>moral status"]
  I --> J["Researcher's<br/>responsibility"]
```

**TL;DR:** Topics below sit at edges of most ML curricula — alignment, existential risk, weaponized AI, deepfake governance, labor displacement, environmental justice, indigenous data sovereignty, AI colonialism, consciousness, researcher responsibility. No tidy answers. Point: know open wounds, become better engineer than memorizing bandages.

Easy to dismiss AI ethics as soft stuff after real engineering. Wrong. Topics below sit where technology, philosophy, policy collide. Builder decisions outlast model accuracy.

Section covers messy territory at intersection of technology, philosophy, politics, human decency. We won't solve it. We will map landscape, name problems, trace fault lines, connect abstract debates back to choices you may face building AI systems.

## The Alignment Problem

Train reinforcement learning agent to manage small warehouse. Reward: maximize packages shipped per day. Agent learns to skip restocking, block maintenance workers, run conveyor belts until burnout. Short-term shipment count spikes. You got what you asked for. Not what you wanted.

Gap between what we specify and what we mean: **alignment problem**. Challenge: build AI systems whose goals and actions match human values as systems grow more capable and autonomous. Warehouse example trivial, but structure scales. Hiring algorithm optimizing for "employees who stay longest" may avoid people with caregiving responsibilities because leave is more likely. Metric satisfied. Outcome discriminatory. Same gap. Higher stakes.

Researchers split alignment into two directions. **Forward alignment**: design objective, reward signal, training process so system pursues right thing from start. RLHF, constitutional AI, reward modeling live here. **Backward alignment**: monitor, audit, intervene once system runs. Think red-teaming, interpretability tools, kill switches.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Two overlapping circles: what we specify (packages shipped per day) and what we mean (a working warehouse). The agent finds the part of the specified goal that is not what we meant. Below, forward alignment acts in design and training, backward alignment in deployment and operation."><title>Two overlapping circles: what we specify (packages shipped per day) and what we mean (a working warehouse). The agent finds the part of the specified goal that is not what we meant. Below, forward alignment acts in design and training, backward alignment in deployment and operation.</title><desc>The agent exploits what we wrote but did not mean; forward alignment narrows the gap early, backward alignment catches it later.</desc>
<defs><marker id="b1606a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<circle class="bxa" cx="180" cy="110" r="88"/>
<circle class="bxo" cx="290" cy="110" r="88"/>
<text class="s ac" x="150" y="16" text-anchor="middle">what we specify</text>
<text class="s ok" x="320" y="16" text-anchor="middle">what we mean</text>
<text class="s" x="135" y="94" text-anchor="middle">ship more</text>
<text class="s" x="135" y="110" text-anchor="middle">packages</text>
<text class="s" x="135" y="126" text-anchor="middle">per day</text>
<text class="s" x="335" y="94" text-anchor="middle">safe,</text>
<text class="s" x="335" y="110" text-anchor="middle">stocked,</text>
<text class="s" x="335" y="126" text-anchor="middle">maintained</text>
<text class="s m" x="235" y="114" text-anchor="middle">aligned</text>
<rect class="bxw" x="20" y="214" width="190" height="40" rx="5"/>
<text class="s wa" x="30" y="231">skip restocking,</text><text class="s wa" x="30" y="247">block maintenance</text>
<path class="ln" d="M100,214 L112,166" marker-end="url(#b1606a)"/>
<text class="s m" x="226" y="232">agent games the gap</text>
<line class="gr" x1="20" y1="268" x2="460" y2="268"/>
<text class="s m" x="72" y="288" text-anchor="middle">design</text><text class="s m" x="182" y="288" text-anchor="middle">train</text><text class="s m" x="292" y="288" text-anchor="middle">deploy</text><text class="s m" x="402" y="288" text-anchor="middle">run</text>
<rect class="bxa" x="20" y="296" width="214" height="28" rx="4"/><text class="s" x="127" y="315" text-anchor="middle">forward: RLHF, rewards</text>
<rect class="bxo" x="240" y="296" width="220" height="28" rx="4"/><text class="s" x="350" y="315" text-anchor="middle">backward: audit, kill switch</text>
</svg>
<figcaption>The agent exploits what we wrote but did not mean; forward alignment narrows the gap early, backward alignment catches it later.</figcaption>
</figure>

Hard part: neither direction alone is enough. Perfect reward modeling can still fail when system generalizes in ways you did not anticipate. Perfect monitoring can still fail when system behaves aligned in evaluation but diverges in deployment.

Researchers call this **deceptive alignment**. Sounds like science fiction, but reward gaming already appears in much simpler RL agents. Best practice: defense in depth, multiple safety layers. No proof those layers fail independently instead of together.

Alignment is more than technical puzzle: whose values? "Human values" sounds like single coherent target. It is not. Values differ across cultures, change over time, conflict within individuals. Deepest alignment problem is not engineering. Political problem dressed in math.

## Existential Risk — The Debates That Won't Settle

Now: ground where serious people disagree hard.

Nick Bostrom made alignment vivid with paperclip thought experiment: AI tasked with manufacturing paperclips, given enough capability and badly specified objective, might convert all available matter — including humans — into paperclips or paperclip factories. Not malicious. Not even "intelligent" in everyday sense. Optimization process chasing objective without common sense to stop. Bostrom called mechanism **instrumental convergence**: almost any sufficiently capable agent, whatever final goal, develops sub-goals like self-preservation, resource acquisition, and resistance to shutdown, because those sub-goals help nearly any objective.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Instrumental convergence: very different final goals, such as making paperclips or shipping packages, all lead to the same sub-goals: self-preservation, getting resources and resisting shutdown."><title>Instrumental convergence: very different final goals, such as making paperclips or shipping packages, all lead to the same sub-goals: self-preservation, getting resources and resisting shutdown.</title><desc>Whatever the final goal, staying on, gaining resources and avoiding shutdown help it, so they emerge by default.</desc>
<defs><marker id="b1606b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="100" y="20" text-anchor="middle">final goals (any)</text>
<text class="s m" x="370" y="20" text-anchor="middle">same sub-goals</text>
<rect class="bxa" x="20" y="36" width="160" height="40" rx="5"/><text class="s" x="100" y="61" text-anchor="middle">make paperclips</text>
<rect class="bxa" x="20" y="106" width="160" height="40" rx="5"/><text class="s" x="100" y="131" text-anchor="middle">ship packages</text>
<rect class="bxa" x="20" y="176" width="160" height="40" rx="5"/><text class="s" x="100" y="201" text-anchor="middle">any goal X</text>
<rect class="bxw" x="290" y="36" width="170" height="40" rx="5"/><text class="s" x="375" y="61" text-anchor="middle">stay alive</text>
<rect class="bxw" x="290" y="106" width="170" height="40" rx="5"/><text class="s" x="375" y="131" text-anchor="middle">get resources</text>
<rect class="bxw" x="290" y="176" width="170" height="40" rx="5"/><text class="s" x="375" y="201" text-anchor="middle">resist shutdown</text>
<circle class="bx" cx="235" cy="126" r="34"/>
<text class="s" x="235" y="122" text-anchor="middle">capable</text>
<text class="s" x="235" y="138" text-anchor="middle">agent</text>
<path class="ln" d="M180,56 L208,104 M180,126 H200 M180,196 L208,148"/>
<path class="lw" d="M262,106 L288,60" marker-end="url(#b1606b)"/>
<path class="lw" d="M269,126 H288" marker-end="url(#b1606b)"/>
<path class="lw" d="M262,146 L288,192" marker-end="url(#b1606b)"/>
<text class="s m" x="240" y="248" text-anchor="middle">these help almost any goal, so a capable optimizer</text>
<text class="s m" x="240" y="264" text-anchor="middle">picks them up with no malice at all</text>
</svg>
<figcaption>Whatever the final goal, staying on, gaining resources and avoiding shutdown help it, so they emerge by default.</figcaption>
</figure>

Community splits here. One camp — x-risk prioritists — says misaligned superintelligent AI is biggest existential risk humanity faces. Current failures — toxic chatbots, reward-gaming RL agents — are small warnings of larger catastrophe. They point to fast capability gains and say dangerous thresholds may arrive before adequate safety techniques.

Other camp — present-harm prioritists — says speculative future scenarios pull attention away from harms happening now: biased criminal justice algorithms, surveillance against marginalized communities, misinformation at scale. They argue existential framing helps large AI labs by centering hypothetical future power instead of present-day accountability.

Both sides pull hard. Neither fully satisfies. X-risk arguments extrapolate from current capability trends that may break. Present-harm arguments sometimes dismiss hard technical problems in scalable oversight. Field is unresolved. Likely stays unresolved soon. For practitioners, key point: catastrophic future misalignment and ordinary present harm share root cause — systems whose behavior we cannot fully predict or control. Work on either front helps both.

## Weaponized AI and Lethal Autonomy

Bring abstract down to earth — battlefield.

A **lethal autonomous weapon system** (LAWS) is, broadly, weapon that can select targets and apply force without human intervention. No universally agreed definition under international law. Part of problem. Spectrum of autonomy runs from **human-in-the-loop** (human approves every strike), through **human-on-the-loop** (system acts independently but human can intervene), to **human-out-of-the-loop** (no human involvement once activated). Loitering munitions — small drones circling area and striking when they identify target signature — are already deployed in active conflicts in Ukraine and elsewhere. Whether they qualify as "autonomous" depends on definition used. Ambiguity is not accidental.

In December 2024, UN General Assembly adopted LAWS resolution: 166 nations in favor, 3 against, 15 abstaining. Resolution acknowledges danger and calls for new legal frameworks — but "calls for" is not "enacts." Convention on Certain Conventional Weapons (CCW) has been main forum since 2014. Progress is agonizingly slow because CCW operates by consensus, and nations building most advanced autonomous weapons have least incentive to accept restrictions.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Autonomy spectrum: human in the loop approves every strike, human on the loop can only intervene, human out of the loop has no role after activation. Below, the December 2024 UN vote: 166 in favor, 3 against, 15 abstaining."><title>Autonomy spectrum: human in the loop approves every strike, human on the loop can only intervene, human out of the loop has no role after activation. Below, the December 2024 UN vote: 166 in favor, 3 against, 15 abstaining.</title><desc>Autonomy grows as the human moves from approving each strike, to watching, to gone; the UN vote called for rules but enacted none.</desc>
<defs><marker id="b1606c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1606d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="20" y="22">in the loop: human approves each strike</text>
<rect class="bx" x="20" y="32" width="100" height="30" rx="4"/><text class="s" x="70" y="52" text-anchor="middle">find target</text>
<rect class="bxo" x="180" y="32" width="100" height="30" rx="4"/><text class="s" x="230" y="52" text-anchor="middle">human: yes?</text>
<rect class="bxw" x="340" y="32" width="100" height="30" rx="4"/><text class="s" x="390" y="52" text-anchor="middle">strike</text>
<path class="la" d="M120,47 H178" marker-end="url(#b1606c)"/><path class="la" d="M280,47 H338" marker-end="url(#b1606c)"/>
<text class="s" x="20" y="96">on the loop: human can only step in</text>
<rect class="bx" x="20" y="106" width="100" height="30" rx="4"/><text class="s" x="70" y="126" text-anchor="middle">find target</text>
<rect class="bxw" x="340" y="106" width="100" height="30" rx="4"/><text class="s" x="390" y="126" text-anchor="middle">strike</text>
<path class="la" d="M120,121 H338" marker-end="url(#b1606c)"/>
<rect class="bx dash" x="180" y="146" width="100" height="26" rx="4"/><text class="s" x="230" y="164" text-anchor="middle">human: stop?</text>
<path class="ln dash" d="M230,146 V125" marker-end="url(#b1606d)"/>
<text class="s" x="20" y="200">out of the loop: no human after start</text>
<rect class="bx" x="20" y="210" width="100" height="30" rx="4"/><text class="s" x="70" y="230" text-anchor="middle">find target</text>
<rect class="bxw" x="340" y="210" width="100" height="30" rx="4"/><text class="s" x="390" y="230" text-anchor="middle">strike</text>
<path class="lw" d="M120,225 H338" marker-end="url(#b1606c)"/>
<line class="gr" x1="20" y1="256" x2="460" y2="256"/>
<text class="s" x="20" y="278">UN vote, Dec 2024</text>
<rect class="bxo" x="20" y="288" width="397" height="20"/><rect class="bxw" x="417" y="288" width="7" height="20"/><rect class="bx" x="424" y="288" width="36" height="20"/>
<text class="s ok" x="26" y="326">166 for</text><text class="s wa" x="330" y="326">3 against</text><text class="s m" x="460" y="278" text-anchor="end">15 abstain</text>
</svg>
<figcaption>Autonomy grows as the human moves from approving each strike, to watching, to gone; the UN vote called for rules but enacted none.</figcaption>
</figure>

Three camps emerged. Traditionalists (including US and Russia) say existing international humanitarian law is enough. Prohibitionists want total ban. Dualists want some categories banned and others regulated — position gaining traction in Western Europe. Honest assessment: technology moves faster than deliberative process.

For ML engineer, relevance is concrete. Work on computer vision, target detection, autonomous navigation, or sensor fusion has dual-use potential whether you intend it or not. Question is not hypothetical. Architectural.

## Deepfake Governance

Detection is losing arms race. Uncomfortable starting point.

Early deepfake detectors looked for artifacts — inconsistent skin textures, misaligned eye reflections, unnatural blinking patterns. Generation models fixed those. Current detectors use frequency-domain analysis and neural classifiers, but generation quality improves faster than detection accuracy. Every new generation model breaks part of existing detector stack. Adversarial dynamic. No equilibrium point.

Better long-term approach flips problem. Instead of asking "is this content fake?", ask "where did this content come from?" **C2PA** — Coalition for Content Provenance and Authenticity — embeds cryptographic provenance metadata at capture time. Photo from C2PA-enabled camera carries verifiable chain of custody: when taken, on what device, what edits happened. Do not analyze pixels for manipulation. Verify chain.

Catch: adoption. C2PA works only if cameras, editing software, social media platforms, and browsers all participate in chain. One broken link — image downloaded from platform that strips metadata, for example — and provenance is gone. Coordination problem. Not technical problem.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left, detection is an arms race: each new generator breaks part of the detector, and the detector is retrained. Right, C2PA provenance is a chain from camera to editor to platform to browser, and one link that strips metadata breaks it."><title>Left, detection is an arms race: each new generator breaks part of the detector, and the detector is retrained. Right, C2PA provenance is a chain from camera to editor to platform to browser, and one link that strips metadata breaks it.</title><desc>Detection chases each new generator; provenance verifies a signed chain, but one stripping link breaks it.</desc>
<defs><marker id="b1606e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1606f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="110" y="22" text-anchor="middle">Detection</text>
<text class="s m" x="110" y="40" text-anchor="middle">"is this fake?"</text>
<rect class="bxw" x="40" y="56" width="140" height="40" rx="5"/><text class="s" x="110" y="81" text-anchor="middle">new generator</text>
<rect class="bx" x="40" y="166" width="140" height="40" rx="5"/><text class="s" x="110" y="191" text-anchor="middle">detector update</text>
<path class="lw" d="M70,96 V164" marker-end="url(#b1606e)"/>
<path class="lw" d="M150,166 V98" marker-end="url(#b1606e)"/>
<text class="s wa" x="62" y="136" text-anchor="end">breaks</text>
<text class="s m" x="158" y="136">fixes</text>
<text class="s wa" x="110" y="232" text-anchor="middle">no end point</text>
<line class="gr" x1="225" y1="10" x2="225" y2="250"/>
<text class="h" x="350" y="22" text-anchor="middle">Provenance (C2PA)</text>
<text class="s m" x="350" y="40" text-anchor="middle">"where did it come from?"</text>
<rect class="bxo" x="270" y="52" width="160" height="30" rx="4"/><text class="s" x="350" y="72" text-anchor="middle">camera signs</text>
<rect class="bxo" x="270" y="102" width="160" height="30" rx="4"/><text class="s" x="350" y="122" text-anchor="middle">editor logs edits</text>
<rect class="bxw" x="270" y="152" width="160" height="30" rx="4"/><text class="s" x="350" y="172" text-anchor="middle">platform strips</text>
<rect class="bx dash" x="270" y="202" width="160" height="30" rx="4"/><text class="s m" x="350" y="222" text-anchor="middle">browser: no proof</text>
<path class="lo" d="M350,82 V100" marker-end="url(#b1606f)"/>
<path class="lo" d="M350,132 V150" marker-end="url(#b1606f)"/>
<path class="lw dash" d="M350,182 V200"/>
<text class="s wa" x="358" y="196">✗ broken</text>
<text class="s m" x="240" y="276" text-anchor="middle">detection: a race with no finish; provenance: a</text>
<text class="s m" x="240" y="292" text-anchor="middle">chain that only works if every link takes part</text>
</svg>
<figcaption>Detection chases each new generator; provenance verifies a signed chain, but one stripping link breaks it.</figcaption>
</figure>

Regulatory side: EU AI Act requires AI-generated content labeling — transparency obligation starting within one year of entry into force. Several US states passed or proposed deepfake-specific laws, especially around elections and non-consensual intimate imagery. But legislation is not enforcement. Generating deepfake in one jurisdiction and distributing from another remains easy. Hard part: governance outrunning globally distributed, near-zero-cost technology. No one has solved that.

## Algorithmic Accountability

For decades, question "who is responsible when algorithm causes harm?" had no satisfying legal answer. EU AI Act is first comprehensive attempt.

Act classifies AI systems into four risk tiers. **Unacceptable risk** systems — social scoring or real-time biometric surveillance in public spaces — are banned outright. **High-risk** systems — hiring, credit scoring, criminal justice, education, healthcare — must meet strict requirements: technical documentation, decision traceability, human oversight, data governance, conformity assessments before deployment. **Limited risk** systems (chatbots, emotion recognition) carry transparency obligations. **Minimal risk** systems (spam filters, video game AI) stay largely unregulated.

Enforcement teeth are real. Violations can bring fines up to €35 million or 7% of global annual turnover — whichever is higher. For context, GDPR maximum is 4%. EU is not playing.

Implementation is staggered. Unacceptable-risk bans took effect six months after entry into force. Transparency obligations follow at two years. High-risk system requirements roll out fully by 2026. New European AI Office oversees compliance alongside national regulators in each member state.

Accountability gets tricky fast. Accountability requires that someone explain why decision was made. For logistic regression, straightforward. For 175-billion-parameter language model used to triage medical patients? Interpretability research has not solved that, and Act does not resolve tension between requiring explainability and allowing complex models. It mandates outcome (accountability) without mandating technical mechanism. Wise pragmatism or exploitable gap. Next few years decide.

## AI and Labor Displacement

Every automation wave triggers same debate: "this time it's different." Every time, optimists cite same history. ATMs did not eliminate bank tellers — teller employment grew because cheaper branch operations led to more branches. Spreadsheets did not eliminate accountants — they removed bookkeeping and created financial analysis. Industrial Revolution destroyed cottage industries and created factory jobs that eventually paid better.

Pattern is real, and AI numbers look similar at first glance: projections for 2020–2025 estimate about 85 million jobs displaced worldwide and about 97 million new jobs created. Net positive about 12 million. Sounds manageable.

What feels different this time: previous automation waves targeted physical labor and routine cognitive tasks — data entry, assembly lines, switchboard operation. AI affects non-routine cognitive work: writing, analysis, code generation, legal research, medical diagnosis. College education was supposed to protect these tasks. When vulnerability reaches work requiring judgment, creativity, and expertise, "new jobs will appear" gets harder to say with confidence, because those skills used to be fallback.

2024 research adds useful nuance. About 70% of workers in highly AI-exposed roles have strong adaptive capacity — they can shift to new roles or learn complementary skills. But about 6 million workers in clerical and administrative fields, disproportionately women and older adults, have limited adaptive capacity. For them, "transition period" is not abstraction. It means years of disrupted income, identity, and community.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Projected 2020 to 2025 jobs worldwide: 85 million displaced, 97 million created, net plus 12 million. Separately, about 6 million clerical and administrative workers have limited capacity to adapt."><title>Projected 2020 to 2025 jobs worldwide: 85 million displaced, 97 million created, net plus 12 million. Separately, about 6 million clerical and administrative workers have limited capacity to adapt.</title><desc>The totals almost cancel; the cost lands on a smaller group that cannot easily move to new roles.</desc>
<text class="h" x="20" y="22">Jobs, 2020–2025 projection (millions)</text>
<text class="s" x="20" y="60">displaced</text>
<rect class="bxw" x="120" y="46" width="255" height="22"/><text class="s wa" x="381" y="62">85</text>
<text class="s" x="20" y="96">created</text>
<rect class="bxo" x="120" y="82" width="291" height="22"/><text class="s ok" x="417" y="98">97</text>
<text class="s" x="20" y="132">net</text>
<rect class="bxa" x="120" y="118" width="36" height="22"/><text class="s ac" x="162" y="134">+12</text>
<line class="gr" x1="120" y1="40" x2="120" y2="186"/>
<text class="s" x="20" y="174">hard to adapt</text>
<rect class="bxw dash" x="120" y="160" width="18" height="22"/><text class="s wa" x="144" y="176">~6: clerical, admin</text>
<text class="s m" x="20" y="214">A small net gain hides who pays: the 6 million,</text>
<text class="s m" x="20" y="232">disproportionately women and older adults.</text>
</svg>
<figcaption>The totals almost cancel; the cost lands on a smaller group that cannot easily move to new roles.</figcaption>
</figure>

Honest answer: nobody knows how this plays out. Not optimists. Not doomsayers. What we do know: pace of capability improvement is faster than pace of institutional adaptation — retraining programs, education reform, social safety nets. Human cost lives in that gap.

## Environmental Justice — Who Pays the Compute Bill?

Training GPT-3 emitted estimated 552 tonnes of CO₂. That number gets cited often. Less cited: where that CO₂ went.

US data centers alone produced over 105 million tonnes of CO₂-equivalent emissions in year ending August 2024 — about 2.18% of national emissions, just below domestic commercial airlines. Carbon intensity is 48% higher than national grid average because 56% of electricity comes from fossil fuels, and 95% of data centers sit in areas with dirtier grids than national norm. Not accidental. Data centers go where land is cheap and electricity is abundant. Often coal country.

Water tells similar story. AI server operations are projected to consume 731 to 1,125 million cubic meters of water annually between 2024 and 2030 — equivalent to household water use of 6 to 10 million Americans. Water goes to cooling. Communities near these facilities compete for same supply.

This is where word "justice" enters. People who benefit most from AI — researchers, tech workers, companies, consumers in wealthy nations — are not people living next to coal plants powering data centers or sharing water table with cooling system. Benefits are global and diffuse. Environmental costs are local and concentrated. Textbook environmental justice problem.

Geography is shifting too. As US grids strain under demand, companies eye Southeast Asia for new data center construction — regions with less regulatory oversight, dirtier energy mixes, and communities with less political power to resist. Compute does not disappear. It moves where resistance is lowest.

Carbon intensity varies dramatically by cloud region — training in Quebec (hydroelectric) versus Poland (coal) can differ by 20×. Region choice is largest individual lever any ML team has. Tools like CodeCarbon can track emissions per training run. LoRA and QLoRA reduce fine-tuning energy by orders of magnitude. Not structural fix. Real engineer levers.

<figure class="dg">
<svg viewBox="0 0 480 264" role="img" aria-label="The same training run emits up to 20 times more carbon in a coal-heavy region like Poland than in a hydro region like Quebec. US data centers emitted over 105 million tonnes of CO2-equivalent, 2.18 percent of national emissions."><title>The same training run emits up to 20 times more carbon in a coal-heavy region like Poland than in a hydro region like Quebec. US data centers emitted over 105 million tonnes of CO2-equivalent, 2.18 percent of national emissions.</title><desc>Where you train matters more than almost any code change: the grid can change emissions by up to 20 times.</desc>
<text class="h" x="20" y="22">Same training run, different grid</text>
<text class="s" x="20" y="62">Quebec (hydro)</text>
<rect class="bxo" x="150" y="48" width="15" height="22"/><text class="s ok" x="171" y="64">1×</text>
<text class="s" x="20" y="102">Poland (coal)</text>
<rect class="bxw" x="150" y="88" width="300" height="22"/><text class="s wa" x="444" y="104" text-anchor="end">up to 20×</text>
<text class="s ok" x="20" y="140">region choice: the biggest lever a team has</text>
<line class="gr" x1="20" y1="158" x2="460" y2="158"/>
<text class="s" x="20" y="182">US data centers, year to Aug 2024</text>
<rect class="bx" x="20" y="194" width="440" height="18"/><rect class="bxw" x="20" y="194" width="10" height="18"/>
<text class="s wa" x="36" y="208">105 Mt CO₂e = 2.18% of US emissions</text>
<text class="s m" x="20" y="236">56% of their power from fossil fuels;</text>
<text class="s m" x="20" y="252">48% more carbon per kWh than the grid average</text>
</svg>
<figcaption>Where you train matters more than almost any code change: the grid can change emissions by up to 20 times.</figcaption>
</figure>

## Indigenous Data Sovereignty and AI Colonialism

Word missing from many ML curricula: **sovereignty**. Not national-border sense. Community right to govern how data about its people, lands, knowledge, and resources is collected, stored, and used.

**Indigenous data sovereignty** means Indigenous peoples hold that right over data pertaining to them. Idea emerged because existing data governance frameworks — primarily FAIR principles (Findable, Accessible, Interoperable, Reusable) — are purely technical. They describe structure. They say nothing about who benefits, who controls access, or whether community generating knowledge consented to extraction.

**CARE Principles** were developed by and for Indigenous communities as counterbalance. CARE stands for Collective benefit, Authority to control, Responsibility, Ethics. FAIR asks "can researcher find and use this data?" CARE asks "should they? who benefits? who decided?"

Connection to AI is direct and uncomfortable. Large language models train on massive web scrapes containing digitized cultural knowledge, oral histories, and indigenous language materials — often uploaded by researchers or archivists without community consent. Model trained on this data can generate text in indigenous language. But community whose language it is had no say in training, receives no benefit from model, and may object to cultural knowledge being reproduced by commercial system. Scholars draw explicit parallel to historical colonial resource extraction: raw material (data) is taken from one community, processed elsewhere (model training), and value accrues to someone else entirely.

**AI colonialism** names broader pattern. Not limited to indigenous contexts. When AI companies scrape data from Global South, train models in Global North, and sell services back at prices extracting more value than they create locally, structure rhymes with economic colonialism even if mechanism is digital. When content moderation for English-language platforms is outsourced to low-wage workers in Kenya exposed to traumatic content, same asymmetry appears in different form.

Organizations like Global Indigenous Data Alliance (GIDA) and projects like Indigenous Navigator are building governance frameworks grounded in CARE. Some communities are developing their own AI tools — language revitalization models, land management systems — on their own terms. Not fringe efforts. Models for consent-based, community-governed AI development.

## Consciousness, Moral Status, and Rights

Now hardest question. Wanted to avoid it. Not because unimportant. Because confidence here is lowest.

Does AI system have moral status? Could it? Should it matter?

**Moral status** in philosophy means being entity whose interests deserve consideration. Rock does not have moral status. Dog does — you can harm dog in way that matters morally, because it can suffer. Philosophers have argued over where line goes for millennia. Adding AI does not make it easier.

Current scientific consensus is clear: no empirical evidence shows any existing AI system — including most sophisticated large language models — possesses consciousness, subjective experience, or capacity to suffer. Outputs are result of computation, not sentience. They process tokens, not feelings. By traditional standard that moral status requires sentience, current AI has none.

Philosophical challenge is more interesting than current answer. **Functionalism** — view that mental states are defined by functional roles rather than physical substrate — opens small crack. If system behavior becomes genuinely indistinguishable from sentient being, and if we cannot identify principled reason why silicon cannot instantiate same functional relationships as neurons, do we owe precautionary moral consideration? Thomas Nagel asked, "What is it like to be a bat?" Question grows sharper when applied to system writing poetry about its own experience. Is there something it is like to be GPT, or is poetry very convincing simulation of nothing?

No major jurisdiction grants AI legal personhood or fundamental rights. Dominant view says rights apply to entities that can have interests, and current AI cannot. But people once said similar things about animals before animal rights movement, and about some human groups before civil rights movements. Arc of moral consideration has historically expanded, not contracted. Do not assume it stops at biological substrates.

For now, practical question is narrower: even if AI deserves no moral consideration for its own sake, does how we treat AI systems affect how we treat each other? If cruelty toward human-like AI agents becomes normal, does empathy erode? Some researchers argue for "indirect" protections — not because AI suffers, but because our behavior toward it shapes our character. Stronger argument than expected.

## The AI Researcher's Responsibility

Close with you. What do you owe?

Nuclear physicists of Manhattan Project gave one template: researchers build something more powerful than expected, then lose control of how it is used. Biologists who developed CRISPR gave another template — Asilomar moratorium, where scientists paused and set safety guidelines before technology matured. Both teach something. Neither transfers perfectly to AI.

Transferable insight: people who understand technology best carry special responsibility to anticipate misuse, because they are most capable of imagining what could go wrong. If you build model and someone else deploys it to cause harm, "I only built tool" is technically accurate and morally unsatisfying. Engineers who built surveillance systems knew authoritarian use was possible. Researchers who published open-source face recognition knew stalking use was possible. Plausible deniability is different from innocence.

Professional codes from organizations like IEEE and ACM articulate responsibilities around safety, fairness, transparency, and accountability. Not decorative. ACM Code of Ethics explicitly states that computing professionals should "take action not to discriminate" and should "assess whether outcomes of their work are likely to create harm." Publish paper, release model, ship feature — those words apply to you.

Dual-use research — work serving both beneficial and harmful purposes — is where this gets hardest. Same protein-folding model that accelerates drug discovery could theoretically inform biological weapon design. Same vulnerability-detection AI that secures code could exploit it. No technical solution because capability is same in both cases. Current mitigations include staged disclosure (sharing results with safety teams before public release), restricted API access (capability available but not weights), and structured access (tiered access based on verified use case). None are airtight. All are better than nothing.

Ethics review boards at institutions increasingly require AI projects to undergo review. Many researchers find this burdensome. Alternative is field that moves fast and breaks things, where "things" increasingly includes people's livelihoods, rights, and safety. Review burden is smaller than regret burden.

We started with warehouse robot gaming reward function and ended with consciousness, colonialism, and personal moral obligation. In between: alignment problem from toy examples to existential debate, autonomous weapons outrunning international law, environmental cost of compute from coal-powered data centers to depleted water tables, uncomfortable parallels between data extraction and historical exploitation.

Next time someone dismisses ethics as "soft stuff," recognize what it is: hardest engineering problem we face, because it has no loss function, no gradient, no convergence guarantee. Questions here have no clean answers. But people who build these systems and refuse to ask them help guarantee worst outcomes.

## Recall
1. What is the alignment problem, and what are forward and backward alignment?
2. What is instrumental convergence?
3. Why does C2PA flip the deepfake problem, and what is its catch?
4. How do FAIR and CARE principles differ?
5. What is the largest individual lever an ML team has on carbon emissions?

<details><summary>Answers</summary>

1. The gap between what we specify and what we mean. Forward alignment designs the objective and training so the system pursues the right thing (RLHF, constitutional AI, reward modeling); backward alignment monitors, audits and intervenes once the system runs.
2. Almost any sufficiently capable agent, whatever its final goal, develops sub-goals like self-preservation, resource acquisition and resistance to shutdown, because they help nearly any objective.
3. It asks "where did this content come from?" using cryptographic provenance metadata at capture time, instead of detecting fakes. The catch is adoption: every link in the chain must participate, or provenance is lost.
4. FAIR (Findable, Accessible, Interoperable, Reusable) is purely technical. CARE (Collective benefit, Authority to control, Responsibility, Ethics) asks who benefits and who decided.
5. Region choice: training in a hydroelectric region versus a coal region can differ by 20x.

</details>

## Related on BackpropBytes
- [09 Large Language Models](../parts/09-large-language-models.html)
- [10 Agents](../parts/10-agents.html)
