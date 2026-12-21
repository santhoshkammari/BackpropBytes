# Chapter 16: Responsible AI & Ethics

This chapter is about building AI that is fair, explainable, private, secure and well governed.
You learn how bias enters models, how to explain decisions to real people, how to protect data and models from attacks, and how laws like the EU AI Act shape your work.
After it, you can audit a model for fairness, pick privacy and security defenses, and set up basic governance for a model in production.

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="Map of chapter 16: fairness leads to explainability, privacy leads to security, both pairs feed safety and governance, which leads to the open questions in nice to know."><title>Map of chapter 16: fairness leads to explainability, privacy leads to security, both pairs feed safety and governance, which leads to the open questions in nice to know.</title><desc>Sections 1-2 ask about the model's decisions, 3-4 about data and attackers; all of them feed governance in section 5.</desc>
<defs><marker id="b1600a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="120" y="14" text-anchor="middle">the model's decisions</text>
<text class="s m" x="360" y="14" text-anchor="middle">the data and the attacker</text>
<rect class="bxa" x="20" y="22" width="200" height="62" rx="6"/>
<text class="h" x="120" y="48" text-anchor="middle">1 Fairness &amp; Bias</text>
<text class="s m" x="120" y="70" text-anchor="middle">who gets hurt?</text>
<rect class="bxa" x="260" y="22" width="200" height="62" rx="6"/>
<text class="h" x="360" y="48" text-anchor="middle">3 Privacy</text>
<text class="s m" x="360" y="70" text-anchor="middle">does data leak?</text>
<path class="la" d="M120,84 V136" marker-end="url(#b1600a)"/>
<text class="s" x="128" y="115">audit per group</text>
<path class="la" d="M360,84 V136" marker-end="url(#b1600a)"/>
<text class="s" x="352" y="115" text-anchor="end">same attacks</text>
<rect class="bxa" x="20" y="140" width="200" height="62" rx="6"/>
<text class="h" x="120" y="166" text-anchor="middle">2 Explainability</text>
<text class="s m" x="120" y="188" text-anchor="middle">can people see why?</text>
<rect class="bxa" x="260" y="140" width="200" height="62" rx="6"/>
<text class="h" x="360" y="166" text-anchor="middle">4 ML Security</text>
<text class="s m" x="360" y="188" text-anchor="middle">can attackers break it?</text>
<path class="la" d="M120,202 V256" marker-end="url(#b1600a)"/>
<text class="s" x="128" y="233">docs, audits</text>
<path class="la" d="M360,202 V256" marker-end="url(#b1600a)"/>
<text class="s" x="352" y="233" text-anchor="end">red-teaming</text>
<rect class="bxo" x="20" y="260" width="440" height="62" rx="6"/>
<text class="h" x="240" y="286" text-anchor="middle">5 Safety &amp; Governance</text>
<text class="s m" x="240" y="308" text-anchor="middle">EU AI Act tiers, NIST AI RMF, owners, incidents</text>
<path class="la" d="M240,322 V352" marker-end="url(#b1600a)"/>
<rect class="bx" x="110" y="356" width="260" height="56" rx="6"/>
<text class="h" x="240" y="380" text-anchor="middle">6 Nice to Know</text>
<text class="s m" x="240" y="400" text-anchor="middle">open questions, no clean answer</text>
</svg>
<figcaption>Sections 1-2 ask about the model's decisions, 3-4 about data and attackers; all of them feed governance in section 5.</figcaption>
</figure>

```mermaid
flowchart LR
    accTitle: Chapter 16: Responsible AI & Ethics
    accDescr: Flowchart: 1. Fairness and Bias bias entry points impossibility theorem pre-, in-, post-processing; 2. Explainability right to explanation four audiences model cards, ...
  S1["1. Fairness and Bias<br/>bias entry points<br/>impossibility theorem<br/>pre-, in-, post-processing"] --> S2["2. Explainability<br/>right to explanation<br/>four audiences<br/>model cards, contestability"]
  S2 --> S3["3. Privacy-Preserving ML<br/>differential privacy<br/>DP-SGD, federated learning<br/>machine unlearning"]
  S3 --> S4["4. ML Security<br/>adversarial attacks<br/>poisoning, model stealing<br/>prompt injection"]
  S4 --> S5["5. Safety and Governance<br/>EU AI Act risk tiers<br/>NIST AI RMF<br/>incident response"]
  S5 --> S6["6. Nice to Know<br/>alignment, x-risk<br/>deepfakes, labor<br/>moral status"]
```
