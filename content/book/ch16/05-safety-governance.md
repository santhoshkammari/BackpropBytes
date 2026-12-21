# Safety & Governance

*Regulation · Risk Frameworks · Organizational Governance*

## Idea
Governance answers "how does this model decide, and who is responsible when it is wrong?". This section uses a small health company (MedScreen) to walk through risk assessment, the EU AI Act, US and global rules, internal governance, incidents, ethics boards, open models and compute governance.

## Picture
```mermaid
flowchart TD
    accTitle: Safety & Governance
    accDescr: Flowchart: MedScreen: 3 models, 1 EU letter; Risk assessment (NIST AI RMF); EU AI Act tiers: unacceptable, high, limited, minimal; US orders and global patchwork; Internal ...
  A["MedScreen: 3 models,<br/>1 EU letter"] --> B["Risk assessment<br/>(NIST AI RMF)"]
  B --> C["EU AI Act tiers:<br/>unacceptable, high,<br/>limited, minimal"]
  C --> D["US orders and<br/>global patchwork"]
  A --> E["Internal governance:<br/>owner, registry, gates,<br/>monitoring, retirement"]
  E --> F["Impact assessment"]
  E --> G["Incident response"]
  E --> H["Ethics boards need<br/>structural power"]
  A --> I["Open vs closed models"]
  A --> J["Compute governance<br/>(FLOP thresholds,<br/>export controls)"]
  D & J --> K["Build to the<br/>strictest standard"]
```

Governance feels like somebody else's job — until client compliance team flags your model and you have no documentation, no risk assessment, no audit trail. Then you cannot answer "how does this thing make decisions, and who's responsible when it's wrong?" That question runs through everything below.

AI safety and governance = practices, frameworks, and regulations that shape how AI systems get built responsibly, deployed safely, and held accountable when things break. Scope spans technical alignment, international law, and company structure. Field exploded after 2023 because large language models spread fast and high-profile AI failures made governments pay attention.

## The AI Safety Landscape

AI safety world split in two. Split shapes whole conversation. One side worries about **near-term risks** — harms happening now. Biased hiring algorithms. Hallucinating chatbots giving medical advice. Deepfakes hurting elections. Models leaking personal data. Real. Documented. Growing. OECD's AI Incidents Monitor tracked 233 incidents in 2024, up 56% from year before.

Other side worries about **long-term risks** — sometimes called existential or catastrophic risks. Question: what happens when AI systems become much better than humans at most cognitive tasks? Could system chase goals misaligned with human interests in ways humans cannot correct? Sounds like science fiction. Serious researchers at serious institutions work on this full-time.

Long-term risk view sounded alarmist to me for long time. Then I read actual arguments, not headlines. Core concern is not "robot decide kill us." Concern more subtle: AI system optimizing for badly specified objective at superhuman capability could cause enormous damage with zero malice. Small version already here — recommendation algorithm optimizing for engagement, ending up radicalizing teenagers. Scale that up. Far up.

Practical reality: both camps right. Concerns not competing. Hiring model that discriminates against women = near-term safety failure. Frontier model that can synthesize novel bioweapons = long-term safety concern. Both need governance. Difference is urgency, certainty, and available tools.

Think city building safety. Need fire codes for buildings standing today (near-term). Need earthquake engineering for big one that may hit in fifty years (long-term). Nobody sensible picks one. City needs both. Work on each helps other.

## A Small Company, Three Models, and a Government Letter

Use running example. Small healthcare AI company: MedScreen. Three models in production:

**Model A** — diagnostic assistant helping radiologists flag possible tumors in chest X-rays. Highlights suspicious areas. Gives confidence score. Human radiologist makes final call.

**Model B** — website chatbot answering patient questions about appointment scheduling, insurance coverage, and general health topics. No medical diagnoses, though patients still try.

**Model C** — internal tool predicting which patients will likely miss appointments, so admin team can send reminders. Uses demographics, appointment history, and zip code.

One morning, MedScreen's CEO opens letter from European health authority. Message: "Under the EU AI Act, please provide documentation of your risk classification, conformity assessment, and ongoing monitoring procedures for all AI systems affecting EU patients." CEO stares. Company has none of this. Company has Python scripts, few Jupyter notebooks, and Slack channel called #model-stuff. Story starts here. Common situation.

## Risk Assessment: Figuring Out What Can Go Wrong

Cannot govern what you do not understand. First step: find what can fail. Many organizations miss here. They talk about risks as abstractions — "bias," "privacy," "safety" — instead of concrete failure modes for specific system.

Walk through risk assessment for MedScreen's three models. Ask four questions for each: Who is affected? What is worst realistic outcome? How likely? Can damage be reversed?

**Model A**, tumor detector. Affected: patients whose X-rays get analyzed. Worst realistic outcome: model misses tumor (false negative), patient's cancer goes undiagnosed for months. Or model flags healthy patient as suspicious (false positive), triggering unnecessary biopsies. Both happen. Both cause real harm — delayed treatment in one case, invasive procedures and psychological distress in other. Missed tumor damage is irreversible once discovered late. High-risk system.

**Model B**, scheduling chatbot. Affected: website visitors. Worst realistic outcome: chatbot gives wrong insurance information, patient arrives expecting coverage they do not have. Annoying. Costly. Correctable. Unless chatbot starts giving medical advice — forbidden, but patients push for it, and chatbots are bad at staying in lane. Possible scenario: someone asks "should I go to the ER?" and bot says "based on your symptoms, you're probably fine." Different risk category entirely.

**Model C**, appointment predictor. Affected: patients receiving or not receiving reminders. Worst realistic outcome: model learns patients from certain zip codes miss more appointments, and those zip codes correlate with race. Reminder system becomes proxy for racial profiling — patients from mostly minority neighborhoods get more aggressive reminder calls, which can feel intrusive or condescending. Nobody intended this. Model does not care about intentions.

**NIST AI Risk Management Framework** gives structure here. Released by US National Institute of Standards and Technology. Four functions: **Govern** (set policies and accountability), **Map** (identify failures and affected people), **Measure** (quantify risks with metrics and testing), and **Manage** (decide what to do — mitigate, accept, or avoid). Not legally binding, but government procurement contracts and court cases reference it more and more. "We followed NIST AI RMF" beats "we did our best."

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="NIST AI RMF: Govern sits in the center; Map, Measure and Manage form a cycle around it."><title>NIST AI RMF: Govern sits in the center; Map, Measure and Manage form a cycle around it.</title><desc>Govern sits under everything; Map, Measure and Manage repeat as a loop for each model.</desc>
<defs><marker id="b1605a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="140" y="14" width="200" height="50" rx="6"/><text class="h" x="240" y="36" text-anchor="middle">Map</text><text class="s m" x="240" y="54" text-anchor="middle">failures + who is hit</text>
<rect class="bxa" x="290" y="236" width="180" height="50" rx="6"/><text class="h" x="380" y="258" text-anchor="middle">Measure</text><text class="s m" x="380" y="276" text-anchor="middle">metrics and tests</text>
<rect class="bxa" x="10" y="236" width="180" height="50" rx="6"/><text class="h" x="100" y="258" text-anchor="middle">Manage</text><text class="s m" x="100" y="276" text-anchor="middle">mitigate/accept/avoid</text>
<circle class="bxo" cx="240" cy="158" r="66"/>
<text class="h" x="240" y="152" text-anchor="middle">Govern</text>
<text class="s m" x="240" y="170" text-anchor="middle">policies,</text>
<text class="s m" x="240" y="186" text-anchor="middle">accountability</text>
<path class="la" d="M340,40 Q410,90 390,232" marker-end="url(#b1605a)"/>
<path class="la" d="M290,268 H194" marker-end="url(#b1605a)"/>
<path class="la" d="M90,236 Q70,90 136,42" marker-end="url(#b1605a)"/>
<text class="s m" x="240" y="310" text-anchor="middle">voluntary, but procurement and courts cite it</text>
</svg>
<figcaption>Govern sits under everything; Map, Measure and Manage repeat as a loop for each model.</figcaption>
</figure>

City analogy still works. Risk assessment = building inspection. Walk structure before people move in. Find weak points. Decide what needs reinforcement. Do not skip because building "looks fine from outside." Risks that matter usually hide until you look carefully.

## The EU AI Act: The Regulation That Changed Everything

**EU AI Act** entered force in August 2024. First comprehensive AI regulation in world. Like GDPR before it, Act applies to anyone whose systems affect EU residents — no matter where company sits. Startup in San Francisco building hiring tool for London company? Covered. Model trained in Singapore and deployed by API to Berlin hospital? Also covered.

First read feels overwhelming. Act is long. Legal language thick. Compliance timelines staggered in engineer-confusing way. Break it down piece by piece.

### Risk Tiers

Whole Act runs on one idea: higher risk to fundamental rights and safety means stricter rules. Four tiers.

First tier: **Unacceptable Risk**. Uses banned outright. Social scoring by governments — assigning citizens trustworthiness score from behavior, like China's social credit system — is prohibited. So is real-time biometric identification in public spaces, with narrow law-enforcement exceptions; AI using subliminal manipulation; and systems exploiting vulnerabilities of groups like children or disabled people. Deadline to stop: February 2025. If you do this, already illegal.

Second tier: **High Risk**. Most compliance burden lives here. AI systems for hiring and recruitment, credit scoring, medical diagnosis, critical infrastructure management, law enforcement, immigration decisions, and education assessment fall here. Systems need risk management system, data governance procedures, technical documentation, logging and record-keeping, transparency provisions for users, human oversight mechanisms, plus accuracy, robustness, and cybersecurity requirements. They also need **conformity assessment** — formal review proving system meets requirements — before deployment. Full compliance deadline: August 2026.

Third tier: **Limited Risk**. Chatbots, emotion recognition systems, and deepfake generators land here. Main requirement: transparency. Users must know they interact with AI or view AI-generated content. If chatbot does not clearly identify as non-human, violation. Same deadline: August 2026.

Fourth tier: **Minimal Risk**. Spam filters. AI in video games. Inventory management systems. No specific legal obligations, though EU encourages voluntary codes of conduct.

Back to MedScreen. Model A, tumor detector, is medical device — High Risk, full compliance required. Model B, patient chatbot, is Limited Risk — needs transparency disclosure. Model C, appointment predictor, is harder. If it makes predictions affecting patient access to care, and zip code correlation creates disparate impact, strong argument for High Risk. Legal counsel earns fee here.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="EU AI Act risk pyramid: unacceptable (banned, February 2025), high (conformity assessment, August 2026), limited (transparency, August 2026), minimal (no specific duties). Model A is high risk, Model B limited, Model C maybe high."><title>EU AI Act risk pyramid: unacceptable (banned, February 2025), high (conformity assessment, August 2026), limited (transparency, August 2026), minimal (no specific duties). Model A is high risk, Model B limited, Model C maybe high.</title><desc>The higher the tier, the heavier the duties; Model C's tier depends on whether it affects access to care.</desc>
<defs><marker id="b1605b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<polygon class="bxw" points="150,20 230,20 262.5,90 117.5,90"/>
<polygon class="bxa" points="117.5,90 262.5,90 295,160 85,160"/>
<polygon class="bx" points="85,160 295,160 327.5,230 52.5,230"/>
<polygon class="bxo" points="52.5,230 327.5,230 360,300 20,300"/>
<text class="s" x="190" y="44" text-anchor="middle">unacceptable</text>
<text class="s wa" x="190" y="62" text-anchor="middle">banned</text>
<text class="s m" x="190" y="80" text-anchor="middle">Feb 2025</text>
<text class="h" x="190" y="118" text-anchor="middle">high</text>
<text class="s m" x="190" y="138" text-anchor="middle">assessment, Aug 2026</text>
<text class="h" x="190" y="188" text-anchor="middle">limited</text>
<text class="s m" x="190" y="208" text-anchor="middle">transparency, Aug 2026</text>
<text class="h" x="190" y="258" text-anchor="middle">minimal</text>
<text class="s m" x="190" y="278" text-anchor="middle">no specific duties</text>
<rect class="bxw" x="384" y="94" width="86" height="28" rx="4"/><text class="s" x="427" y="113" text-anchor="middle">Model A</text>
<rect class="bx dash" x="384" y="132" width="86" height="28" rx="4"/><text class="s" x="427" y="151" text-anchor="middle">Model C?</text>
<rect class="bx" x="384" y="180" width="86" height="28" rx="4"/><text class="s" x="427" y="199" text-anchor="middle">Model B</text>
<path class="ln" d="M384,108 H274" marker-end="url(#b1605b)"/>
<path class="ln dash" d="M384,146 H291" marker-end="url(#b1605b)"/>
<path class="ln" d="M384,194 H313" marker-end="url(#b1605b)"/>
<text class="s m" x="427" y="78" text-anchor="middle">tumor finder</text>
<text class="s m" x="427" y="224" text-anchor="middle">chatbot</text>
<text class="s m" x="20" y="326">GPAI over 10²⁵ FLOPs: systemic risk, own rules</text>
</svg>
<figcaption>The higher the tier, the heavier the duties; Model C's tier depends on whether it affects access to care.</figcaption>
</figure>

### General-Purpose AI Models

Foundation models and large language models get separate rules, outside risk tiers. All providers of **General-Purpose AI (GPAI)** models must provide technical documentation and comply with EU copyright law. Models trained with compute above **10^25 FLOPs** — GPT-4 scale and above — count as **systemic risk**. That triggers extra requirements: adversarial testing (red-teaming), incident reporting to EU AI Office, cybersecurity measures, and energy consumption reporting. Obligations started in August 2025.

### Penalties

Numbers that wake executives up. Deploy banned AI system? Up to **€35 million or 7% of global annual turnover**, whichever is higher. Non-compliance with high-risk requirements? Up to **€15 million or 3%**. Give incorrect information to authorities? Up to **€7.5 million or 1%**. For SMEs and startups, fines cap at lower figure. Still enough to sink small company.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Maximum EU AI Act fines: banned AI up to 35 million euros or 7 percent of turnover, high-risk non-compliance up to 15 million or 3 percent, incorrect information up to 7.5 million or 1 percent."><title>Maximum EU AI Act fines: banned AI up to 35 million euros or 7 percent of turnover, high-risk non-compliance up to 15 million or 3 percent, incorrect information up to 7.5 million or 1 percent.</title><desc>Bar length is the euro cap; the worst tier is banned uses, at up to €35 million or 7% of turnover.</desc>
<text class="h" x="20" y="22">Maximum fine, whichever is higher</text>
<text class="s" x="20" y="60">banned AI</text>
<rect class="bxw" x="140" y="46" width="280" height="22"/><text class="s wa" x="148" y="62">€35M or 7%</text>
<text class="s" x="20" y="104">high-risk rules</text>
<rect class="bxw" x="140" y="90" width="120" height="22"/><text class="s" x="266" y="106">€15M or 3%</text>
<text class="s" x="20" y="148">wrong info</text>
<rect class="bxw" x="140" y="134" width="60" height="22"/><text class="s" x="206" y="150">€7.5M or 1%</text>
<line class="gr" x1="140" y1="40" x2="140" y2="166"/>
<text class="s m" x="20" y="188">of global annual turnover; SMEs pay the lower figure</text>
<text class="s m" x="20" y="208">(GDPR maximum: 4%)</text>
</svg>
<figcaption>Bar length is the euro cap; the worst tier is banned uses, at up to €35 million or 7% of turnover.</figcaption>
</figure>

### The Brussels Effect

**Brussels Effect** matters even if you never sell one product in Europe. Same movie as GDPR. Companies will not maintain two separate AI governance systems — one for Europe, one for everybody else. Engineering cost of forking compliance infrastructure is too high. So companies build to strictest standard and ship globally. EU AI Act becomes de facto global floor for AI governance, same way GDPR became global floor for data privacy.

City analogy changes here. EU published building code. Other cities watch. Some adopt whole thing. Others write own code, but use EU version as template. Buildings designed now get built to this code whether architect sits in Brussels or not.

## The United States: Executive Orders and Their Afterlife

US approach to AI governance reads like political thriller. Big reversals. Fast reversals.

In October 2023, President Biden signed **Executive Order 14110**, most comprehensive US AI action so far. Order mandated safety testing and red-teaming for high-risk AI, required federal agencies to run risk assessments, set reporting requirements for developers of frontier models, and created whole-of-government framework for responsible AI development. Ambitious. Detailed. Lasted about fifteen months.

On January 20, 2025 — first day in office — President Trump revoked Biden's AI order. Three days later, he signed **Executive Order 14179**, "Removing Barriers to American Leadership in Artificial Intelligence." Frame changed completely: safety and oversight out; innovation and deregulation in. Mandatory red-teaming requirements got dropped. Agency risk monitoring got rolled back. New order told agencies to review and rescind Biden-era policies seen as barriers to AI innovation. By December 2025, another order sought federal preemption of state-level AI regulations, arguing state-law "patchwork" hurts interstate commerce.

Long-term meaning still unclear. Policy whiplash is real. But some pieces survived administration change. **NIST AI Risk Management Framework** remains intact — voluntary standard, not executive order, so one order cannot revoke it. Federal procurement references it more and more. Technical problems of AI safety also do not change with political winds. Hallucinating model does not care who signed latest order.

Engineer takeaway: do not build safety practices around one executive order. Build around durable standards (NIST AI RMF, ISO 42001) and your own organizational principles. Executive orders come and go. Good engineering practices compound.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Timeline from October 2023 to December 2025: Executive Order 14110 lasts about fifteen months until revoked on January 20, 2025; Executive Order 14179 follows three days later; a December 2025 order seeks preemption of state laws; the NIST AI RMF runs through the whole period."><title>Timeline from October 2023 to December 2025: Executive Order 14110 lasts about fifteen months until revoked on January 20, 2025; Executive Order 14179 follows three days later; a December 2025 order seeks preemption of state laws; the NIST AI RMF runs through the whole period.</title><desc>Executive orders flipped within 15 months; the voluntary NIST framework kept going, so build on durable standards.</desc>
<text class="h" x="20" y="22">US orders come and go</text>
<rect class="bxa" x="40" y="44" width="231" height="30" rx="4"/><text class="s" x="50" y="64">EO 14110: safety tests</text>
<text class="s wa" x="280" y="64">revoked Jan 20, 2025</text>
<rect class="bx" x="276" y="90" width="164" height="30" rx="4"/><text class="s" x="284" y="110">EO 14179: deregulate</text>
<text class="s m" x="268" y="110" text-anchor="end">3 days later</text>
<circle class="fw" cx="440" cy="160" r="5"/><text class="s" x="430" y="164" text-anchor="end">Dec 2025: preempt state laws</text>
<rect class="bxo" x="20" y="184" width="450" height="30" rx="4"/><text class="s" x="30" y="204">NIST AI RMF: voluntary standard, survives</text>
<line class="ln" x1="40" y1="236" x2="440" y2="236"/>
<path class="ln" d="M40,232 v8 M271,232 v8 M440,232 v8"/>
<text class="s m" x="40" y="256" text-anchor="middle">Oct 2023</text>
<text class="s m" x="271" y="256" text-anchor="middle">Jan 2025</text>
<text class="s m" x="440" y="256" text-anchor="end">Dec 2025</text>
</svg>
<figcaption>Executive orders flipped within 15 months; the voluntary NIST framework kept going, so build on durable standards.</figcaption>
</figure>

## The Global Patchwork

Outside EU and US, regulatory landscape is patchwork of philosophies. Each reflects country-wide relationship with technology and governance.

**China** has most prescriptive regime after EU, but character differs sharply. China mandates algorithm registration and pre-launch approval for AI systems. Generative AI must align with "core socialist values." Content control is tight. Penalties can reach 5–10% of revenue. Goal is not EU-style consumer protection — goal is state control over strategically important technology.

**The UK** went opposite direction: principles-based, decentralized, deliberately light-touch. No single AI law. Existing regulators — ICO for data, FCA for finance, CMA for competition — govern AI inside their own domains. Government publishes guidance but avoids prescriptive rules, aiming to foster innovation. Whether this stays sustainable as AI systems get stronger remains open question.

**Canada** sits in middle with proposed **Artificial Intelligence and Data Act (AIDA)**, risk-based approach partly inspired by EU AI Act but tailored to Canada's legal framework. It classifies systems by risk, adds transparency and testing obligations, and layers them on top of existing privacy law.

Same tension across all these systems: how do you govern technology evolving faster than legislation? EU chose prescriptive path and accepted overregulation risk. UK chose flexible path and accepted underregulation risk. US oscillates with administration. China optimizes for state interests. None solved problem fully.

City analogy starts straining here. Not writing safety code for one city anymore. Trying to agree on building codes across countries that do not even agree on meaning of "safe." Fundamental governance challenge.

## Organizational Governance: Building the Internal Machine

Regulations tell you what must happen. Organizational governance is internal machinery making it happen. Hard truth: organizations treating governance like engineering infrastructure ship faster than organizations treating it like legal checkbox.

Sounds backward. More process should mean slower, yes? Not when alternative is building model, deploying model, getting compliance letter, panicking, then spending six months documenting everything while model sits in limbo. MedScreen lacked governance infrastructure. Now company spends about three times longer getting Model A approved than if documentation pipeline existed from start.

What does organizational AI governance look like? Walk through components with MedScreen.

First, **ownership and accountability**. Every model needs owner — specific person, not team, not Slack channel. Model A's owner is Dr. Sarah Chen, lead radiologist who validated clinical performance. She is accountable for behavior in production. This does not mean she writes code. It means when European health authority sends letter, her name goes on response. Hard to establish in organizations where one team builds models, another deploys, third uses. Without clear ownership, accountability turns into finger-pointing.

Second, **a model registry**. MedScreen needs central record of every production model: what it does, who owns it, what data trained it, what limitations are known, and when last review happened. Organizational version of city building registry. Cannot inspect buildings you do not know exist.

Third, **review gates**. Before model reaches production, model passes defined review process. For high-risk model like Model A, process may include independent validation by somebody who did not build it, bias audit, security review, and sign-off from model owner. Lower-risk model like Model B may need lighter review. Key point: process exists and gets documented. Not every model needs same treatment.

Fourth, **ongoing monitoring**. Models degrade. Data drifts. World changes. Model performing beautifully at deployment may fail quietly three months later. MedScreen needs automated monitoring for Model A — tracking sensitivity and specificity on real-world cases, flagging when metrics drift beyond acceptable thresholds, and triggering human review when drift appears.

Fifth, **retirement procedures**. Every model needs defined end-of-life. What triggers retirement? What fallback exists? Model A retirement criteria might be: sensitivity drops below 0.90 on monthly validation, or fairness gap exceeds 5 percentage points across demographic groups. Models do not die gracefully alone. Models degrade silently, like building foundation that looks fine until floor caves in.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Model lifecycle with governance: a registry lists every model; a model is built, passes a review gate, runs in production under monitoring, and is retired when sensitivity drops below 0.90 or the fairness gap exceeds 5 points; one named owner is accountable throughout."><title>Model lifecycle with governance: a registry lists every model; a model is built, passes a review gate, runs in production under monitoring, and is retired when sensitivity drops below 0.90 or the fairness gap exceeds 5 points; one named owner is accountable throughout.</title><desc>Governance wraps the whole life of a model: listed in the registry, gated before launch, watched in production, retired on clear rules.</desc>
<defs><marker id="b1605c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1605d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx dash" x="20" y="12" width="440" height="30" rx="4"/><text class="s" x="240" y="32" text-anchor="middle">registry: what, owner, data, limits, last review</text>
<rect class="bxa" x="20" y="60" width="120" height="56" rx="5"/><text x="80" y="92" text-anchor="middle">build</text>
<rect class="bxa" x="175" y="60" width="130" height="56" rx="5"/><text x="240" y="84" text-anchor="middle">review gate</text><text class="s m" x="240" y="104" text-anchor="middle">audit, sign-off</text>
<rect class="bxo" x="340" y="60" width="120" height="56" rx="5"/><text x="400" y="92" text-anchor="middle">production</text>
<path class="la" d="M140,88 H173" marker-end="url(#b1605c)"/>
<path class="la" d="M305,88 H338" marker-end="url(#b1605c)"/>
<path class="la" d="M400,116 V142" marker-end="url(#b1605c)"/>
<rect class="bxa" x="320" y="144" width="140" height="70" rx="5"/><text x="390" y="168" text-anchor="middle">monitor</text><text class="s m" x="390" y="188" text-anchor="middle">sensitivity,</text><text class="s m" x="390" y="204" text-anchor="middle">drift alerts</text>
<path class="lw" d="M320,179 H252" marker-end="url(#b1605d)"/><text class="s wa" x="285" y="170" text-anchor="middle">trigger</text>
<rect class="bxw" x="20" y="144" width="230" height="70" rx="5"/><text x="30" y="166">retire if</text><text class="mono s" x="30" y="186">sensitivity &lt; 0.90</text><text class="mono s" x="30" y="204">or fairness gap &gt; 5 pts</text>
<rect class="bxa" x="20" y="232" width="440" height="32" rx="4"/><text class="s" x="240" y="253" text-anchor="middle">owner: one named person (Model A: Dr. Sarah Chen)</text>
<text class="s wa" x="20" y="292">no pipeline from the start:</text>
<text class="s wa" x="20" y="310">Model A approval takes about 3x longer</text>
</svg>
<figcaption>Governance wraps the whole life of a model: listed in the registry, gated before launch, watched in production, retired on clear rules.</figcaption>
</figure>

## From Principles to Practice: Impact Assessments

Every major tech company publishes responsible AI principles. Fairness. Transparency. Accountability. Privacy. Looks good on website. Gap between principles and practice is where most organizations fail. Gap is huge.

I have seen companies with beautiful responsible AI frameworks that still could not answer basic questions about one model: Who does this affect? What happens when model is wrong? Did anyone check whether performance differs across demographic groups?

**Algorithmic impact assessment (AIA)** bridges this gap. Structured process. Run before deployment and again later. Force concrete thinking about specific system's effects on specific people. Canada's government adopted early, requiring AIAs for federal AI systems.

Walk through impact assessment for MedScreen's Model C, appointment predictor. Process starts with **scoping**: what system does, who it affects, and what decisions it informs. Model C predicts no-show probability for individual patients. Admin team uses predictions to decide who gets reminder calls. Patients with high no-show scores get multiple calls; patients with low scores get none.

Next, **stakeholder analysis**. Who is affected? Patients getting or not getting reminders. Doctors whose schedules change. Admin staff making calls. Hospital's bottom line. Also — often missed part — patients systematically over-targeted or under-served by model predictions.

Then, **harm analysis**. What can go wrong? Same zip code problem appears: model may learn patients from certain neighborhoods miss more appointments, and those neighborhoods correlate with race. Reminder system becomes proxy for racial profiling. Harms stack up: over-contacted patients feel watched, under-contacted patients miss appointments and lose access to care, hospital faces legal liability.

Then, **mitigation**. Remove zip code feature? Helps, but model may rebuild same signal from correlated features. Deeper fix: audit predictions disaggregated by demographic group and ensure no-show rates get predicted with comparable accuracy across groups. Add fairness constraint to training objective. Monitor demographic distribution of reminder calls in production.

Finally, **documentation and review**. Write it down. Schedule review in six months. When model gets retrained, run assessment again. This separates genuine governance from performative governance.

## When Things Go Wrong: AI Incident Response

Career lesson I wish came earlier: your AI system *will* fail. Not might. Will. Question is not whether incident happens. Question is whether plan exists when incident lands.

OECD launched **AI Incidents Monitor (AIM)** in 2023, tracking AI harms across world. Data is rough. Lawyer used ChatGPT for legal research and filed court documents citing cases that did not exist — model hallucinated entire judicial proceedings, fake case numbers, fabricated quotations. Deepfake celebrity appeared in real estate ads without consent. AI-generated content got used to manipulate elections in multiple countries.

Documented incidents grew 56% from 2023 to 2024. Breakdown: hallucination and factual errors (38%), bias and discrimination (24%), privacy violations (18%), harmful content generation (14%), transparency failures (6%). Not theoretical risks. Normal Tuesday afternoon in production AI.

**AI incident response plan** borrows from cybersecurity incident response, but adapts for AI-specific failures. Core phases:

**Detection.** How do you know something broke? Automated monitoring catches some failures — sudden accuracy drop, spike in user complaints, content filter firing more than usual. But many AI failures are subtle. Model does not crash; model slowly grows more biased, hallucinates a bit more often, or shifts recommendations in ways taking weeks to notice. MedScreen needs automated alerts and regular manual review.

**Triage.** How bad? Model A misidentifying tumor type is not same as Model B giving snarky response. Severity classification determines response speed and escalation path. Patient-safety incident on Model A triggers immediate pause and investigation. Bad chatbot response on Model B may get logged and queued for weekly review.

**Containment.** Stop bleeding. For model producing harmful outputs, this may mean routing traffic to fallback system, adding human-in-the-loop requirement, or taking model offline completely. Key point: plan these options before incident. Do not design rollback procedure mid-crisis.

**Root cause analysis.** Why did this happen? Data quality issue? Concept drift? Gap in training distribution? Adversarial attack? Root cause decides whether you patch problem or need deeper fix.

**Communication.** Who needs to know? Under EU AI Act, providers of GPAI models with systemic risk must report incidents to EU AI Office. Even without legal duty, communication plan still needed: internal stakeholders, affected users, maybe regulators and public. Companies handling AI incidents well stay transparent about what happened and what they are doing. Companies hiding failures end up in worse position when truth comes out.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="AI incident response: detection, triage, containment, root cause analysis, communication. At triage a Model A patient-safety issue means an immediate pause, while a rude Model B reply is logged for weekly review."><title>AI incident response: detection, triage, containment, root cause analysis, communication. At triage a Model A patient-safety issue means an immediate pause, while a rude Model B reply is logged for weekly review.</title><desc>Severity at triage sets the speed: a patient-safety failure stops the model at once, a rude reply waits for review.</desc>
<defs><marker id="b1605e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1605f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="16" width="170" height="40" rx="5"/><text x="105" y="41" text-anchor="middle">1 detect</text>
<rect class="bxa" x="20" y="96" width="170" height="40" rx="5"/><text x="105" y="121" text-anchor="middle">2 triage</text>
<rect class="bxa" x="20" y="196" width="170" height="40" rx="5"/><text x="105" y="221" text-anchor="middle">3 contain</text>
<rect class="bxa" x="20" y="256" width="170" height="40" rx="5"/><text x="105" y="281" text-anchor="middle">4 root cause</text>
<rect class="bxa" x="20" y="316" width="170" height="40" rx="5"/><text x="105" y="341" text-anchor="middle">5 communicate</text>
<path class="la" d="M105,56 V94" marker-end="url(#b1605e)"/>
<path class="la" d="M105,136 V194" marker-end="url(#b1605e)"/>
<path class="la" d="M105,236 V254" marker-end="url(#b1605e)"/>
<path class="la" d="M105,296 V314" marker-end="url(#b1605e)"/>
<text class="s m" x="206" y="41">alerts + manual review</text>
<rect class="bxw" x="230" y="70" width="240" height="44" rx="5"/><text class="s" x="240" y="88">Model A patient safety</text><text class="s wa" x="240" y="106">pause now, investigate</text>
<rect class="bx" x="230" y="124" width="240" height="44" rx="5"/><text class="s" x="240" y="142">Model B rude reply</text><text class="s m" x="240" y="160">log, weekly review</text>
<path class="ln" d="M190,112 L228,94" marker-end="url(#b1605f)"/>
<path class="ln" d="M190,120 L228,142" marker-end="url(#b1605f)"/>
<text class="s m" x="206" y="221">fallback, human in loop, offline</text>
<text class="s m" x="206" y="281">data? drift? gap? attack?</text>
<text class="s m" x="206" y="335">GPAI systemic risk:</text>
<text class="s m" x="206" y="351">report to EU AI Office</text>
</svg>
<figcaption>Severity at triage sets the speed: a patient-safety failure stops the model at once, a rude reply waits for review.</figcaption>
</figure>

## AI Ethics Boards: The Uncomfortable Track Record

Many large tech companies built AI ethics boards — advisory bodies meant to provide oversight and support responsible development. Track record: mixed at best.

Google's Advanced Technology External Advisory Council (ATEAC) lasted one week. Launched in 2019 with fanfare. Dissolved almost immediately after backlash over membership and petition signed by thousands of Google employees. Board included member whose views on immigration and trans rights made many employees feel council could not represent affected communities in meaningful way.

Not even Google's biggest ethics-governance failure. In 2020 and 2021, Google fired two co-leads of internal Ethical AI team — Timnit Gebru and Margaret Mitchell — after they published research highlighting risks in large language models. Message to broader AI community was clear: internal ethics work stays tolerated until business interests get challenged.

Microsoft's AI, Ethics, and Effects in Engineering and Research (AETHER) Committee avoided dramatic headlines, but quieter criticism remains. External observers question whether committee has enough authority to influence product decisions, especially with Microsoft's aggressive AI product push and multi-billion-dollar partnership with OpenAI.

Pattern repeats across industry. Ethics boards usually have advisory authority — can recommend, cannot veto. They report to senior leadership, so same executives whose products get reviewed can overrule them. Proceedings rarely go public, making external accountability impossible. Members often get selected by company, creating built-in conflict of interest.

Point is not that ethics boards are useless. Point is that boards without structural power are insufficient. Ethics board that CEO can overrule is PR tool, not governance mechanism. Organizations doing this well embed ethics review inside engineering process — review gates models must pass before deployment, with power to block launches — instead of separate advisory body management can consult or ignore.

Building inspection analogy returns here. City does not use "advisory building safety council" recommending whether building passes inspection. City uses inspectors with legal authority to condemn unsafe structures. Building goes up or does not. Meaningful AI ethics oversight needs that level of structural power.

## The Open vs. Closed Model Debate

Should most powerful AI models be open-sourced? Hardest fights in AI governance live here. No clean answer.

Case for open models is strong. Transparency enables independent safety research — cannot audit black box. Open models democratize access, stopping AI power from concentrating in handful of companies. Collective scrutiny finds bugs and biases internal teams miss. Meta's Llama models, Mistral releases, and broader open-source ecosystem drove enormous innovation.

Case against is strong too. Once model weights are released, they cannot be unreleased. Model capable of generating convincing disinformation, helping cyberattacks, or giving detailed instructions for dangerous activities lands in everybody's hands, including people wanting harm. Licenses can restrict misuse, but licenses are only as strong as enforcement, and global enforcement of open-source licenses is effectively impossible.

I changed position on this more than once. Best view so far: openness should be tiered by capability. For models below certain capability threshold, openness benefits clearly outweigh risks. Research community thrives on open models. But for frontier models — most capable systems, ones that may show genuinely dangerous emergent capabilities — some access control makes sense.

Industry seems to be moving toward this view. Several proposals describe **"structured access"** — not fully open, not fully closed, but tiered. Researchers get access through vetted channels. Companies get API access with usage monitoring. Full model weights for strongest systems stay restricted to organizations that can demonstrate safety infrastructure. Compromise model. Like most compromises, nobody loves it fully.

Meta keeps releasing stronger models openly. OpenAI, Anthropic, and Google keep theirs closed, with varying API access. EU AI Act applies obligations whether model is open or closed — if model has systemic risk, provider still has obligations. US export control framework, interestingly, exempts open-weight models from AI model weight controls. Whether exemption survives as models get stronger is unclear.

## Compute Governance: Regulating the Hardware

Important insight: you can regulate AI by regulating hardware running it. Training frontier model requires thousands of most advanced GPUs running for months. Hardware comes from small set of companies — mainly NVIDIA, AMD, and to some extent Intel. Fabrication comes from small set of foundries — mainly TSMC in Taiwan. Supply chains are concentrated too. Concentration creates natural governance chokepoint.

In January 2025, US Bureau of Industry and Security released **"Framework for Artificial Intelligence Diffusion"** — export control regime for advanced AI chips and, for first time, AI model weights. Rules work like this: exports of advanced computing chips are controlled globally, with licenses generally required for sales to any country except 18 designated "AI Authorization Countries" (close US allies). Model weights trained using controlled chips above threshold of 10^26 operations are also controlled. Open-weight models are currently exempt.

Geopolitical implications are enormous. US is using dominance in semiconductor design as lever for AI governance, specifically targeting China's ability to develop frontier AI systems. China responded by accelerating domestic chip development, though still years behind on most advanced process nodes.

Compute governance is powerful because compute is physical, quantifiable, and concentrated. Hard to hide data center consuming 100 megawatts of power. Chip shipments can be tracked. Thresholds can be set: models trained with more than X FLOPs trigger extra requirements. EU AI Act uses this approach with 10^25 FLOP threshold for systemic risk classification. US export controls use similar logic.

Limitation is obvious: thresholds are arbitrary and age badly. Today's frontier model becomes next year's mid-tier model. Compute threshold catching GPT-4 today may be reachable by well-funded startups in three years. Governance frameworks built on compute thresholds need regular recalibration. And when algorithmic efficiency improves — more capability from less compute — whole idea of using compute as proxy for capability comes under pressure.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Training compute on a log axis from 10 to the 23 to 10 to the 27 FLOPs. The EU systemic-risk line sits at 10 to the 25 and the US export-control line for weights at 10 to the 26. Frontier compute moves right over time, while better algorithms give the same capability with less compute."><title>Training compute on a log axis from 10 to the 23 to 10 to the 27 FLOPs. The EU systemic-risk line sits at 10 to the 25 and the US export-control line for weights at 10 to the 26. Frontier compute moves right over time, while better algorithms give the same capability with less compute.</title><desc>Thresholds stay fixed while frontier compute grows and efficiency gains move capability below the line.</desc>
<defs><marker id="b1605g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1605h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Fixed lines on a moving axis</text>
<line class="ln" x1="40" y1="150" x2="440" y2="150"/>
<path class="ln" d="M40,146 v8 M140,146 v8 M240,146 v8 M340,146 v8 M440,146 v8"/>
<text class="s m" x="40" y="170" text-anchor="middle">10²³</text><text class="s m" x="140" y="170" text-anchor="middle">10²⁴</text><text class="s m" x="240" y="170" text-anchor="middle">10²⁵</text><text class="s m" x="340" y="170" text-anchor="middle">10²⁶</text><text class="s m" x="440" y="170" text-anchor="middle">10²⁷</text>
<text class="s m" x="240" y="188" text-anchor="middle">training compute (FLOPs)</text>
<path class="lw dash" d="M240,50 V146"/><path class="lw dash" d="M340,80 V146"/>
<text class="s wa" x="234" y="48" text-anchor="end">EU: systemic risk</text>
<text class="s m" x="234" y="66" text-anchor="end">GPT-4 scale</text>
<text class="s wa" x="346" y="78">US: weights</text>
<text class="s wa" x="346" y="96">export control</text>
<path class="la" d="M150,212 H420" marker-end="url(#b1605g)"/>
<text class="s ac" x="150" y="206">frontier grows each year →</text>
<path class="lw" d="M330,244 H150" marker-end="url(#b1605h)"/>
<text class="s wa" x="330" y="262" text-anchor="end">better algorithms: same skill, less compute</text>
</svg>
<figcaption>Thresholds stay fixed while frontier compute grows and efficiency gains move capability below the line.</figcaption>
</figure>

Long-term end state for compute governance is still murky. Short-term picture is clear: governments found semiconductor supply chain, found real leverage over AI development, and now use it.

## International Coordination: Herding Cats at Global Scale

AI ignores borders. Model trained in US on data scraped from global internet, deployed by API to customers in 40 countries, and running on servers in Ireland creates governance duties under multiple overlapping jurisdictions. That is coordination problem keeping policymakers awake.

Several international initiatives try to address this. **OECD AI Principles**, adopted in 2019 and updated since, provide shared vocabulary — five principles covering inclusive growth, human-centered values, transparency, robustness, and accountability. Forty-six countries endorsed them. Principles are aspirational, not enforceable, but still give foundation for national regulations.

**G7 Hiroshima AI Process** (2023) produced voluntary guiding principles and code of conduct for advanced AI systems. **AI Safety Summits** — first at Bletchley Park in 2023, then Seoul and Paris — brought together governments, companies, and researchers. Bletchley Declaration, signed by 28 countries including US and China, acknowledged AI's potential for "serious, even catastrophic, harm" and called for international cooperation on safety.

Honest assessment: international AI governance coordination moves slowly compared with AI development speed. OECD principles are useful. G7 commitments are voluntary. Summit declarations are non-binding. Meanwhile regulatory divergence across regions keeps growing. EU is prescriptive. US is deregulatory. China is state-controlled. UK is laissez-faire. These systems are not converging.

Most optimistic scenario looks like aviation safety. International Civil Aviation Organization (ICAO) sets standards most countries adopt, creating reasonably consistent global framework while still allowing national variation. OECD could possibly play that role for AI. But aviation safety took decades to reach current coordination level, and airplanes move much slower than AI capabilities.

For MedScreen, practical implication is clear: if you operate across borders, comply with strictest applicable regulation. Right now that is EU AI Act, and Brussels Effect means likely for some time. Build to that standard. Then you stay compliant almost everywhere.

## Recall
1. What are the four EU AI Act risk tiers, and where do MedScreen's models fall?
2. What are the four functions of the NIST AI Risk Management Framework?
3. What is the Brussels Effect?
4. Name the five components of organizational AI governance.
5. Why is compute a good lever for governance, and what is its weakness?

<details><summary>Answers</summary>

1. Unacceptable (banned), high, limited (transparency), minimal. Model A (tumor detector) is high risk, Model B (chatbot) is limited risk, Model C (appointment predictor) may be high risk if it affects access to care with disparate impact.
2. Govern, Map, Measure, Manage.
3. Companies will not run two governance systems, so they build to the strictest standard (the EU) and ship globally; the EU AI Act becomes a de facto global floor, like GDPR.
4. Ownership and accountability, a model registry, review gates, ongoing monitoring, and retirement procedures.
5. Compute is physical, quantifiable and concentrated (few chip makers and foundries). But thresholds are arbitrary and age badly, and better algorithmic efficiency weakens compute as a proxy for capability.

</details>

## Related on BackpropBytes
- [12 MLOps](../parts/12-mlops.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
