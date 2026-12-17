# Chapter 16: Responsible AI & Ethics

This chapter is about building AI that is fair, explainable, private, secure and well governed.
You learn how bias enters models, how to explain decisions to real people, how to protect data and models from attacks, and how laws like the EU AI Act shape your work.
After it, you can audit a model for fairness, pick privacy and security defenses, and set up basic governance for a model in production.

```mermaid
flowchart LR
  S1["1. Fairness and Bias<br/>bias entry points<br/>impossibility theorem<br/>pre-, in-, post-processing"] --> S2["2. Explainability<br/>right to explanation<br/>four audiences<br/>model cards, contestability"]
  S2 --> S3["3. Privacy-Preserving ML<br/>differential privacy<br/>DP-SGD, federated learning<br/>machine unlearning"]
  S3 --> S4["4. ML Security<br/>adversarial attacks<br/>poisoning, model stealing<br/>prompt injection"]
  S4 --> S5["5. Safety and Governance<br/>EU AI Act risk tiers<br/>NIST AI RMF<br/>incident response"]
  S5 --> S6["6. Nice to Know<br/>alignment, x-risk<br/>deepfakes, labor<br/>moral status"]
```
