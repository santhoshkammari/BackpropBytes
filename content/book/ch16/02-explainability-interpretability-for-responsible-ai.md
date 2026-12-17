# Explainability & Interpretability for Responsible AI

## Idea
A person hurt by an AI decision must be able to understand it and challenge it. This section covers the law (GDPR, EU AI Act), who needs which explanation, documentation, audits, contestability, and why one explanation is never the whole truth.

## Picture
```mermaid
flowchart TD
  A["Priya's loan denied:<br/>why?"] --> B["Law: GDPR Article 22,<br/>EU AI Act Article 13"]
  A --> C["Four audiences"]
  C --> C1["Affected person:<br/>actionable, counterfactual"]
  C --> C2["Developer:<br/>diagnostic"]
  C --> C3["Regulator:<br/>forensic"]
  C --> C4["Deployer:<br/>operational"]
  A --> D["Fidelity vs<br/>comprehensibility"]
  A --> E["Documentation:<br/>model cards, datasheets"]
  A --> F["Audits: internal,<br/>external, regulatory"]
  A --> G["Contestability:<br/>notify, explain, appeal,<br/>human review, feedback"]
  A --> H["Rashomon set:<br/>explanations not unique"]
```

Ignored explainability-as-a-governance problem too long. Knew SHAP. Knew LIME. Could make feature importance plots in sleep. Then legal asked if applicant could understand *why* denial happened, regulator asked if model could be proven non-discriminatory, SHAP waterfall chart felt like calculator in courtroom. Technical XAI tools one thing. *Obligation* to explain — to real people, under real laws, with real consequences — different beast. Here dive.

**Explainability for Responsible AI** sits where technical interpretability (Chapter 16, Section 2 covered tools) meets legal, ethical, and social demands around deployed AI systems. Here you stop asking "what did model attend to?" and start asking "can person harmed by decision understand it well enough to challenge it?" GDPR put version of this question into law in 2018. EU AI Act, finalized in 2024, raised stakes hard.

## A Loan Application and the Question It Raises

Start with scenario we return to. Priya applies for home loan through online lender. She fills form, clicks submit, gets rejection email in seconds. Email says: *"After careful review, we are unable to approve your application at this time."*

That it. No reason. No explanation. No hint what she could change.

Priya confused. She has steady job, decent savings, no bankruptcies. She suspects decision was automated — no way human reviewed application in 11 seconds. Now simple question: **why?**

That "why" drives rest. Proper answer means navigating law, ethics, technical tradeoffs, documentation standards, and core tension between accuracy and understandability. Priya's question sits in middle.

## The Right to Explanation — Where the Law Stands

When European Union's General Data Protection Regulation (GDPR) took effect in 2018, it sent quiet shockwave through ML world. **Article 22** says, in essence: person has right not to be subject to decision based solely on automated processing that produces legal effects concerning them, or similarly significantly affects them. Loan denial qualifies.

Exceptions exist — decision can be automated if necessary for contract, if person gives explicit consent, or if member state's law permits it. But when exception applies, organization still must add safeguards: right to obtain human intervention, right to express point of view, and right to **contest** decision.

Now messy part. Actual text of Article 22 does not say "right to explanation." Phrase comes from Recitals 71 and 63, and from Article 15 (right of access), which together say data subject has right to "meaningful information about logic involved, as well as significance and envisaged consequences" of automated processing. Whether this creates legally enforceable right to explanation or weaker transparency duty — legal scholars still argue. I read five law review articles, got five interpretations.

What is not debatable: practical reality. If you deploy automated decision system in EU that affects lives — loan approvals, hiring decisions, insurance pricing — you need explanation of what happened and why. Question is not whether explanation needed. Question: what kind, for whom, and how good.

**EU AI Act**, finalized in 2024, pushed bar higher. It classifies AI systems by risk tier. Systems used in credit scoring, hiring, criminal justice, and healthcare are "high-risk" and face strict transparency requirements under Article 13: they must be designed so deployers can "reasonably understand system's functioning." Technical documentation mandatory. Penalties for non-compliance run up to €35 million or 7% of global annual turnover. Not typo. Seven percent.

Think building code for house. GDPR is foundation — says you need walls and roof (basic transparency). AI Act is inspection checklist — wall thickness, fire exits, load-bearing requirements. Skip inspection, penalty can bankrupt you.

But law has limits. It says you need explanation. It says explanation must be "meaningful." It does not say what meaningful explanation looks like. Technical and ethical trouble starts there.

## Who Needs the Explanation? Stakeholder-Specific Explanations

Back to Priya's loan denial. Lender's system *does* produce explanation internally — SHAP waterfall chart showing her debt-to-income ratio contributed +0.34 to rejection probability, her credit history length contributed -0.12 (positive signal), and her employment tenure contributed +0.08. Twelve more features follow.

Useful. But useful to *whom*?

Same decision must be explained to at least four very different audiences, and each needs different thing. Think single medical test result — one meaning for patient, another for GP, another for specialist, another for hospital's insurance auditor. Same data. Four explanations.

**The affected individual** — Priya — needs something she can act on. She does not care about Shapley values or marginal contributions. She needs sentence: "Your debt-to-income ratio of 42% exceeds our threshold. If you reduced your monthly debt payments by approximately $400, you would likely qualify." Explanation must use plain language, be actionable, and stay honest about what she can change versus what she cannot. Counterfactual explanation works well here: "what would need to be different for outcome to change?"

**The developer** — data scientist who built model — needs full technical picture. SHAP values, feature interactions, partial dependence plots, model performance on subgroups. Developer's explanation is diagnostic: finding bugs, catching bias, debugging edge cases where model does something unexpected.

**The regulator** — data protection authority auditing lender — needs documentation. Not one prediction explanation, but evidence system is fair in aggregate, tested on relevant subgroups, trained on appropriate data, and backed by complaint-handling process. Regulator's explanation is forensic: reconstruct how system was built and validate that builder followed proper procedures.

**The deployer or business user** — loan officer managing system — needs to know when to trust model and when to override it. They need confidence indicator, edge-case flag, and enough context to make final call when human review triggers. Their explanation is operational: making decision about model's decision.

Spent long time thinking these four perspectives were nice categorization exercise that changed nothing in practice. Wrong. Common production failure: build one explanation, serve it to everyone. Developer gets SHAP chart. Regulator asks for documentation, someone screenshots SHAP chart into PDF. Applicant asks why denial happened, someone paraphrases SHAP chart in simpler language. None of these audiences gets what they need.

Explanation is not one thing. It is four different things, built for four different purposes, with four different levels of technical detail. Building all four is expensive. That is why most organizations build one.

## The Fidelity-Comprehensibility Tradeoff

Core tension sits under all of this. Once you see it, you cannot unsee it.

**Fidelity** is how accurately explanation reflects what model actually does. Perfectly faithful explanation is model itself — every weight, every nonlinear interaction, every edge case. **Comprehensibility** is how well human can understand explanation. Perfectly comprehensible explanation might be: "you were rejected because your debt is too high."

Problem: these two properties pull opposite ways. Not little. Hard.

Back to Priya's loan model. Full model considers 47 features with nonlinear interactions. Her debt-to-income ratio matters, but effect depends on employment sector, savings trajectory over past 6 months, and whether she lives in postal code with rising or declining property values. Faithful explanation of rejection includes all this. No human — not Priya, not developer, not regulator — can hold 47-dimensional interaction space in head.

So we simplify. We say "debt-to-income ratio was most important factor." Comprehensible. But also lie — or at least lossy compression. Model did not decide on debt-to-income alone. Model used complex function of 47 variables, and we projected that onto single axis. Simplification can hide exact patterns we care about: maybe model penalizes her postal code in way that correlates with race. That detail gets compressed away.

Think map. London subway map is very comprehensible — you plan route fast. But it is geometrically unfaithful. Distances between stations are wrong, curves are straightened, whole neighborhoods vanish. Satellite photo of London is perfectly faithful — every street, every building. But try planning commute on it. Subway map and satellite photo are both "explanations" of London's geography. Neither wrong. Each serves different purpose at different fidelity level.

Research community attacks this tradeoff from several angles. **Hybrid explanations** layer simple summary over more detailed technical breakdown — subway map with zoom into satellite photo. **User-adaptive explanations** change complexity based on who asks. **Fidelity metrics** try to quantify how much accuracy you lose when you simplify, so you at least know cost of comprehensibility.

But honest truth: nobody solved this. Every explanation of complex model is simplification, and every simplification hides something. Question is never "is this explanation complete?" — it is "is what it hides acceptable for this audience and this purpose?"

## Model Documentation — Model Cards and Datasheets

Individual prediction explanations matter, but not enough. Regulator does not want to audit one decision at time — they want to understand *system*. Developer inheriting colleague's model does not need one SHAP plot — they need training data, intended use, failure modes, and tested biases.

This is where documentation standards enter. Confession: I thought model documentation was bureaucratic busywork until I inherited production model with no documentation and spent three weeks figuring out what training data even was.

**A model card**, proposed by Mitchell et al. in 2019, is closest thing ML has to nutrition label. Nutrition label does not tell you whether food is "good" or "bad" — it gives enough information for your judgment based on your needs. Model card does same for trained model. Key sections:

**Model Details** — who built it, when, what architecture, what version. Sounds trivial until production model has been silently retrained three times and nobody recorded which version is serving.

**Intended Use** — what model is designed for *and* what it is explicitly not designed for. For Priya's loan model: "intended for preliminary credit screening of individual consumer loan applications in UK market. Not intended for business lending, mortgage underwriting, or applications outside UK."

**Performance Metrics** — not one accuracy number, but performance broken down by relevant subgroups. How does model perform on applicants over 50? On applicants from rural areas? On applicants with thin credit files? These disaggregated metrics expose hidden biases.

**Training Data** — what data was used, how it was collected, what time period it covers, what preprocessing was applied. For Priya's model, this might reveal training data contains no applicants from Northern Ireland, so model predictions for that population are extrapolations, not interpolations.

**Ethical Considerations** — known risks, potential misuse, tested-for biases. This section is one most organizations leave blank, and one regulators read first.

**Caveats and Recommendations** — limitations, failure modes, things next person needs to know. "Model performance degrades significantly for applicants with less than 2 years of credit history. Consider manual review for these cases."

**Datasheets for datasets**, proposed by Gebru et al. in 2021, apply same philosophy to data. They ask: Why was dataset created? Who funded it? What's in it? How was consent obtained? What known limitations exist? Datasheet for training data behind Priya's loan model should disclose that data comes from single lender's historical decisions — decisions that may already be biased.

Nutrition label analogy goes further. Nutrition label does not stop you from eating junk food — it makes accidental junk-food choice harder. Model cards and datasheets do not stop irresponsible AI — they make deploying irresponsible AI while claiming ignorance much harder.

IBM extended idea with **FactSheets**, which cover full AI service lifecycle including deployment context and operational monitoring. For NLP specifically, **Data Statements** (Bender and Friedman, 2018) capture sociolinguistic information — who speakers are, what dialects appear, what demographics were included — critical for understanding whose language model actually understands.

## Algorithmic Auditing — Checking Your Own Work

Documentation tells you what system is supposed to do. Auditing tells you what it actually does. Difference matters more than I first thought.

**Algorithmic audit** is systematic examination of AI system's behavior, inputs, and outputs to assess whether it meets specified standards for fairness, accuracy, safety, or compliance. Think financial audit: do not take company at its word. Verify books independently.

Walk through audit of Priya's loan model.

First layer is **internal audit** — team that built model tests it themselves. They run model on held-out data, disaggregate performance by protected attributes (race, gender, age), check disparate impact, and verify features do not include prohibited variables or close proxies. Necessary but insufficient, same reason you cannot grade your own homework. Too close to work. Assumptions hide inside assumptions.

Second layer is **external audit** — independent third party examines system. Organizations like ForHumanity, BSI, and TüV SÜD now offer AI audit services. External auditor might run independent test cases, inspect training data pipeline, interview development team, and assess contestability mechanisms. Fresh eyes. No incentive to declare system acceptable.

Third layer is **regulatory audit** — government authority examines system for compliance with specific laws. Under EU AI Act, high-risk AI systems face conformity assessments before they can be placed on market. Organization must maintain technical documentation, logging, and incident reports that auditors can access.

**NIST AI Risk Management Framework** (AI RMF), released in 2023, gives structured approach: identify risks, measure them, mitigate them, document everything. It is not prescriptive about specific techniques — it is meta-framework telling you what questions to ask and what evidence to produce. **ISO/IEC 42001:2023** goes further, providing certifiable management system standard for organizations using AI.

**Algorithmic Impact Assessments** (AIAs) flip audit timeline. Instead of auditing *after* deployment, AIA evaluates likely societal impacts *before* deployment. What populations will be affected? What harms might happen? What mitigation measures exist? Canada's government has required AIAs for federal automated decision systems since 2019 — one of earliest mandated pre-deployment assessment frameworks in world.

Why layered approach matters: no single audit catches everything. Internal auditors know system deeply but have blind spots. External auditors bring independence but less context. Regulatory auditors enforce compliance but may miss subtle technical issues. Each layer covers others' weaknesses. Defense in depth, applied to governance.

## Contestability — The Right to Fight Back

We talked about explaining decisions and auditing systems. One piece often gets missed, and it may be most important: what happens when person affected by decision thinks it is wrong?

**Contestability** means individuals should be able to challenge automated decisions that affect them. Not politely request reconsideration — actually challenge, with meaningful process and real chance decision gets reversed.

GDPR Article 22 puts this directly into law: when automated decisions with significant effects are made, person has right to obtain human intervention, express point of view, and contest decision. EU AI Act reinforces it for high-risk systems. UNESCO's 2021 Recommendation on Ethics of AI calls for contestability mechanisms globally.

What does good contestability look like in practice? Build it for Priya's loan case.

First, **notification**. Priya must be told decision was automated. Not buried on page 47 of terms of service — proactively, when decision is communicated. "This decision was made with assistance of automated system."

Second, **explanation**. She needs enough information to understand basis for decision. Not "your application didn't meet our criteria" but "your debt-to-income ratio of 42% and your credit history length of 18 months were primary factors."

Third, **clear appeals process**. How does she contest? Who does she contact? What timeline applies? If appeals process is mailto: link to general inbox nobody checks, not real process.

Fourth, **meaningful human review**. When Priya appeals, actual human reviews case substantively — not human who rubber-stamps model output. Harder than it sounds. If loan officer always defers because "model knows better," human review is theater.

Fifth, **feedback loops**. Successful contestations should feed back into system. If Priya's appeal shows model systematically undervalues applicants with non-traditional income sources, that is training data problem and should be fixed.

Honest truth — few organizations implement all five well. Most get notification right, give mediocre explanation, and run appeals process that is more symbolic than functional. Meaningful human review is expensive. Feedback loops need engineering investment. Contestability, done right, is product feature — not checkbox.

## Transparency Reports — Showing Your Work Publicly

Model cards document one model. Audits verify one system at one point in time. **Transparency reports** are broader: public-facing documents describing organization's AI practices, decisions, and outcomes in aggregate.

Idea is not new — tech companies have published transparency reports about government data requests for years. Applied to AI systems, this means disclosing things like: how many automated decisions were made this quarter, what percentage were contested, how many contestations were upheld, what changes followed, and what aggregate performance looks like across demographic groups.

Good transparency report for Priya's lender might include: total automatically processed applications (say, 240,000), approval rate broken down by age, gender, and region, number of appeals (1,800), number of appeals that reversed decision (340), and any model retraining or updates. It would also disclose what external audits were run and what they found.

Nobody pretends organizations publish these reports joyfully. Real competitive concern exists: disclosing approval rates by demographic group might reveal patterns that trigger regulatory scrutiny or public criticism, even when patterns reflect legitimate risk differences. But alternative — opaque systems affecting millions with no public accountability — is becoming untenable. EU AI Act requires deployers of high-risk AI systems to maintain logs and cooperate with regulators. Some jurisdictions are moving toward mandatory public transparency for automated decision systems used by government agencies.

Building code analogy works again. Transparency report is like building's certificate of occupancy posted in lobby. It does not prove building is safe — it proves someone checked, and tells you who to call if you disagree.

## Explanation in High-Stakes Domains

Everything so far — right to explanation, stakeholder-specific communication, documentation, auditing, contestability — gets stress-tested hardest in domains where bad decisions are severe or irreversible. Three domains stand out. Each shows different failure mode.

### Criminal Justice

Case that pushed algorithmic explainability into public view was **COMPAS** — Correctional Offender Management Profiling for Alternative Sanctions system, used across United States to predict likelihood defendant will reoffend. Judges use COMPAS scores to inform bail, sentencing, and parole decisions.

In 2016, ProPublica published investigation showing COMPAS was significantly more likely to falsely label Black defendants as high-risk than white defendants with similar profiles. False positive rate for Black defendants was nearly twice rate for white defendants.

But explainability failure may have been worse than bias itself. COMPAS is proprietary. Defendants could not inspect model. Defense attorneys could not challenge its logic. In *State v. Loomis* (2016), Wisconsin defendant argued that using COMPAS in sentencing violated due process because methodology was trade secret. Wisconsin Supreme Court ruled COMPAS could be used — but acknowledged proprietary nature was problematic and sentencing courts should use caution.

Think what that means. Person's freedom is influenced by score nobody outside company can verify. Company says "trust us." Court says "proceed with caution." Gap between "trust us" and "here's how it works, check for yourself" is explainability gap — and in criminal justice, gap between functional justice system and algorithmic sentencing theater.

### Healthcare

In healthcare, explainability challenge takes different shape. AI system recommending treatment or flagging diagnosis must produce explanation clinician can *integrate into existing clinical reasoning* — not replace it.

Deep learning model that reads chest X-rays and says "pneumonia, 0.87 confidence" is useful. Same model saying "pneumonia, 0.87 confidence — here's GradCAM heatmap highlighting lower left lobe" is more useful, because clinician can check whether model is looking at right part of image. But heatmap has limits: it shows *where* model looked, not *why* it concluded pneumonia instead of, say, pleural effusion.

Deeper issue in healthcare: explanation has dual function. Doctor must understand model — and *patient* must understand decision too. Patient told "our AI system recommends this treatment" is in very different position from patient told "based on your imaging results and similar cases, this treatment has 73% success rate — here's what alternative options look like." Second explanation enables *informed consent*. First does not.

I am still building intuition for where AI explanation and clinical explanation should merge versus stay separate. Direction is clear: healthcare AI explanations must serve clinician's diagnostic workflow and patient's autonomy. One explanation cannot do both.

### Finance

Finance has longest history of regulated explainability, so gap between legal requirements and actual practice is most visible there. In United States, Equal Credit Opportunity Act (ECOA) requires lenders to provide **specific reasons** for adverse credit decisions — not "your score was too low" but factors like "ratio of revolving balances to credit limits is too high." Fair Credit Reporting Act (FCRA) gives consumers right to dispute inaccurate information that affects credit decisions.

These laws predate ML by decades. They were written for rule-based credit scoring systems where "reasons" were literal rules. When gradient-boosted ensemble replaces rule-based system, legal requirement does not change — you still need specific reasons — but technical challenge of extracting those reasons from nonlinear model becomes non-trivial.

This is where Priya's story reconnects to technical XAI. Lender uses SHAP values to identify top contributing features and translates them into legally required "reason codes." But as discussed earlier, SHAP values are approximations and may not perfectly reflect model's actual logic. If Priya disputes decision and investigation shows stated reasons do not match model's real behavior, lender has legal problem — not technical one.

What ties all three domains together: explainability is not nice-to-have bolted on at end. It is structural requirement shaping how system is designed, deployed, documented, and contested from start.

## The Rashomon Problem — When Explanations Aren't Unique

Here is something that hit hard when I first saw it. Still does.

For most real-world datasets, there is not one "best" model. There is set of models — sometimes very large set — that all achieve essentially same accuracy. Cynthia Rudin and others call this **Rashomon set**, named after Akira Kurosawa film where different witnesses give contradictory accounts of same event.

Two models in Rashomon set might both predict Priya's loan rejection correctly. But one model might say primary reason was her debt-to-income ratio, and other might say it was her employment tenure. Both models have same accuracy. Both explanations are faithful — to their respective models. And they contradict each other.

This is deeply uncomfortable if you want explanations to ground contestability or regulation. If Priya receives explanation saying "debt-to-income ratio was main factor," she might act to reduce debt. But if different, equally valid model would have given different explanation, was first explanation *real*? Or artifact of arbitrary model selection?

Rashomon effect also has constructive implication. If Rashomon set contains models that are both accurate and interpretable, we do not need black box at all. We can search set for model that is inherently understandable. Rudin has argued persuasively that for high-stakes decisions, existence of large Rashomon set is reason to *require* interpretable models — because when many good models exist, excuse that "we need black box for accuracy" gets much weaker.

Favorite part of Rashomon problem: it forces honesty. Any single explanation of complex model's decision is one of many possible explanations, and anyone presenting one explanation as "the" explanation is, at best, incomplete. At worst, choosing explanation that makes them look best.

## Putting It All Together

We started with Priya's simple question — "why was I denied?" — and followed it into thick mess of law (GDPR Article 22, EU AI Act), stakeholder-specific communication (four audiences, four explanations), tradeoff between faithful and understandable explanations, documentation standards (model cards, datasheets, FactSheets), three audit layers (internal, external, regulatory), contestability as system requirement, transparency reports as public accountability, domain-specific challenges (criminal justice, healthcare, finance), and Rashomon problem, which questions whether explanations are even unique.

Thread through all of it: explainability for responsible AI is not technical feature — it is sociotechnical system. SHAP values are one component. Documentation is another. Appeals process is another. Transparency report is another. Each is necessary. None is sufficient alone.

Hope for next time legal or compliance asks "can we explain this model's decisions?": do not grab SHAP plot and call work done. Ask *who* needs explanation, *what* they need to do with it, and *whether system is built to support that* — from documentation to appeals process to public transparency. Harder question. Right question.

## Recall
1. What does GDPR Article 22 give a person, and where does the phrase "right to explanation" really come from?
2. Which four audiences need an explanation, and what kind does each need?
3. What is the fidelity-comprehensibility tradeoff? Give the map analogy.
4. What are the five parts of good contestability?
5. What is the Rashomon set, and why does it matter for explanations?

<details><summary>Answers</summary>

1. The right not to be subject to a decision based solely on automated processing with legal or similarly significant effects, plus safeguards (human intervention, express a view, contest). The phrase comes from Recitals 71 and 63 and Article 15, not from the text of Article 22.
2. The affected individual (plain, actionable, counterfactual), the developer (diagnostic, full technical picture), the regulator (forensic documentation), and the deployer or business user (operational: when to trust or override).
3. Fidelity is how accurately an explanation reflects the model; comprehensibility is how well a human understands it. They pull in opposite ways. The London subway map is easy to use but geometrically wrong; a satellite photo is faithful but hard to use.
4. Notification, explanation, a clear appeals process, meaningful human review, and feedback loops.
5. The set of many models with about the same accuracy. Two such models can give contradicting explanations for the same decision, so any single explanation is one of many; it also weakens the excuse that a black box is needed for accuracy.

</details>

## Related on BackpropBytes
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
- [12 MLOps](../parts/12-mlops.html)
