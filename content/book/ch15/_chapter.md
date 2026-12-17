# Chapter 15: ML Systems & Production

This chapter is about everything around the model: data, training loops, deployment, MLOps, monitoring, hardware and LLM apps.
After it, you can design an ML system end to end, ship a model safely, keep it healthy in production, and pick hardware and cloud setups that fit the budget.

```mermaid
flowchart LR
  S1["1. ML System Design<br/>problem to ML formulation<br/>three metric layers<br/>retrieve then rank"]
  S2["2. Data Infrastructure<br/>lakehouse and pipelines<br/>feature stores<br/>validation gates"]
  S3["3. Model Development<br/>baselines and tracking<br/>reproducibility and HPO<br/>registry and A/B tests"]
  S4["4. Deployment and Serving<br/>ONNX and serving modes<br/>quantize, prune, distill<br/>canary and blue-green"]
  S5["5. MLOps<br/>code, data, model CI<br/>continuous training<br/>maturity levels 0 to 2"]
  S6["6. Monitoring and Observability<br/>three kinds of drift<br/>PSI, KS, KL<br/>logs, metrics, traces"]
  S7["7. Infrastructure and Cloud<br/>VRAM math<br/>FSDP, tensor, pipeline<br/>spot and cloud choice"]
  S8["8. AI Engineering with Foundation Models<br/>RAG and prompts as code<br/>evaluation layers<br/>caching and routing"]
  S9["9. Nice to Know<br/>technical debt<br/>feedback loops<br/>regulation and build vs buy"]
  S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9
```
