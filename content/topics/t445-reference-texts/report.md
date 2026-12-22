# Reference texts

## What a reference text is for

MLOps has a small canon and a large pile of tool documentation. A text earns a place in the canon when it does at least one of three things:

1. **It names a failure mode you will actually meet** and gives it a name you can use in a review ("pipeline jungle", "data cascade", "training-serving skew").
2. **It gives you a number or a rubric** you can test your own system against (28 tests, 9 components, 4 DORA keys, 12 GAI risks).
3. **It defines the vocabulary** that later books, vendors and regulators reuse, so reading it stops you from re-litigating definitions.

Tool docs do a fourth job: they tell you how one implementation behaves today. They age fast and belong in a different pile. This note separates the two piles.

The whole list below is roughly **10 founding papers, 8 books, 8 practitioner guides, 8 governance documents, 7 tool references**. You do not need all of them. The reading ladder at the end picks by the question you have now.

## 1. Founding papers: why ML systems break

These are the papers the rest of the field cites.

### Sculley et al., "Machine Learning: The High-Interest Credit Card of Technical Debt" (2014)

- **Where:** SE4ML workshop at NIPS 2014, Google. PDF: `research.google.com/pubs/archive/43146.pdf`.
- **What it says:** ML makes it easy to accrue maintenance cost at the system level. The paper lists ML-specific risk factors: boundary erosion, entanglement, hidden feedback loops, undeclared consumers, data dependencies, changes in the external world, and configuration debt.
- **Why it matters:** it is the first clear statement that the hard part of an ML system is not the model. "High-interest" is the point: the debt compounds.

### Sculley et al., "Hidden Technical Debt in Machine Learning Systems" (NIPS 2015, pp. 2503-2511)

- **Where:** NeurIPS 2015 proceedings.
- **What it says:** the same argument, longer and sharper. It adds the "CACE" principle (Changing Anything Changes Everything), talks about glue code, pipeline jungles, dead experimental code paths, configuration debt, and abstraction debt.
- **The line everyone quotes:** only a tiny fraction of the code in many ML systems is actually devoted to learning or prediction; the rest is plumbing. Figure 1 draws the ML code as a small black box in a large diagram.
- **Gotcha:** secondary sources often turn that into "5% ML code". The paper's own wording is "only a tiny fraction". Quote the paper, not the gloss.
- **Why it matters:** it is the best single answer to "why does MLOps exist?"

### Breck, Cai, Nielsen, Salib, Sculley, "The ML Test Score" (IEEE Big Data 2017, pp. 1123-1132)

- **What it says:** 28 tests and monitoring needs, drawn from production ML systems, grouped into four sections of seven:
  - features and data
  - model development
  - ML infrastructure
  - monitoring
- **Scoring:** each test scores 0 if not done, 0.5 if done manually, 1 if automated and repeated. Sum each section, then **the final score is the minimum of the four section sums**, not the average.
- **Why the minimum:** a model with perfect features and no monitoring is not "mostly ready". The weakest area is the ceiling.
- **Why it matters:** it is the one readiness rubric with a real paper behind it, and it is cheap to run as a self-audit.

### Sambasivan et al., ""Everyone wants to do the model work, not the data work": Data Cascades in High-Stakes AI" (CHI 2021, Best Paper)

- **Where:** CHI 2021, Google Research. DOI `10.1145/3411764.3445518`.
- **What it says:** a qualitative study of 53 practitioners in high-stakes domains (health, agriculture, finance, public services). Data problems compound upstream and surface as model failures downstream - "data cascades". **92% reported at least one cascade; 45.3% reported at least two.**
- **Why it matters:** it turns "data quality" from an abstraction into an observed, quantified failure pattern. It is also the best argument that data work is system work.

### Paleyes, Urma, Lawrence, "Challenges in Deploying Machine Learning: A Survey of Case Studies" (ACM CSUR 55(6), Article 114, 2022)

- **What it says:** a review of published deployment case studies, grouped by lifecycle stage, plus the challenges teams reported at each.
- **Why it matters:** it is the evidence base for "where projects actually stall". Use it when someone claims a problem is specific to their company.

### Kreuzberger, Kühl, Hirschl, "MLOps: Overview, Definition, and Architecture" (IEEE Access 11:31866-31879, 2023)

- **What it says:** a literature review that ends in a definition and a reference architecture with nine components:
  - C1 CI/CD
  - C2 source repository
  - C3 workflow orchestration
  - C4 feature store
  - C5 model training infrastructure
  - C6 model registry
  - C7 ML metadata store
  - C8 model serving
  - C9 monitoring
- **Why it matters:** it is the academic anchor for the term "MLOps". If you need one citation for what the discipline is, this is it.

## 2. The lifecycle, end to end

### Google Cloud, "MLOps: Continuous delivery and automation pipelines in machine learning"

- **The maturity model:** three levels.
  - **Level 0 - manual process:** scripts and notebooks, manual deployment, no continuous training.
  - **Level 1 - ML pipeline automation:** the training pipeline is automated, including data and model validation, for continuous training.
  - **Level 2 - CI/CD pipeline automation:** CI/CD for the pipeline itself, so the whole system can be rebuilt and retrained automatically.
- **Why it matters:** it is the most-copied maturity model in the field.

### Microsoft, "MLOps maturity model" (Azure Architecture Center)

- **Five levels, 0-4:** no MLOps; DevOps without MLOps; automated training; automated model deployment; full MLOps automation.
- **Gotcha:** Google's model has **three** levels (0-2), Microsoft's has **five** (0-4). They are not the same scale, and blog posts mix them up constantly. Say which one you mean.

### Google Cloud, "Practitioners guide to MLOps" (Salama, Kazmierczak, Schut, May 2021)

- **What it says:** a lifecycle with seven processes: ML development, training operationalization, continuous training, model deployment, prediction serving, continuous monitoring, and data & model management as a cross-cutting function. Then a capability map: experimentation, data processing, training, evaluation, serving, online experimentation, monitoring, pipelines, model registry, dataset/feature repository, metadata and artifact tracking.
- **Why it matters:** it is the most complete short description of what an MLOps platform must contain, vendor name attached but architecture reusable.

### ml-ops.org and the SIG MLOps "MLOps Principles"

- **What it says:** MLOps aims at an end-to-end ML development process that produces reproducible, testable and evolvable ML-powered software. The principles are iterative-incremental development, automation, CI/CD, versioning, continuous training and monitoring.
- **Why it matters:** the vendor-neutral definition, good for slides and for settling arguments about scope.

### Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022)

- **What it says:** the systems view, chapter by chapter: production vs research, requirements (reliability, scalability, maintainability, adaptability), data engineering, training data, feature engineering, model selection and training, offline evaluation, deployment, monitoring and distribution shifts, continual learning, and the human side.
- **Why it matters:** the best single book for the full lifecycle. Its Stanford course CS329S published lecture notes that became the book, and the notes are still free.

### Burkov, *Machine Learning Engineering* (True Positive, 2020)

- **What it says:** the practical path from objective to deployment: decision-making and product management, domain expertise, data engineering and analysis, prototyping, statistics, production engineering, and reliability engineering.
- **Why it matters:** the shortest book that covers "I have a model, now what".

### Amershi et al., "Software Engineering for Machine Learning: A Case Study" (ICSE-SEIP 2019, pp. 291-300)

- **What it says:** observations of Microsoft teams, distilled into a nine-stage ML workflow (data collection, cleaning, labelling, feature engineering, training, evaluation, deployment, monitoring, and the feedback loop), plus how teams bolt that onto existing Agile processes.
- **Why it matters:** industry evidence that the workflow is neither waterfall nor plain Agile.

### Sato, Wider, Windheuser, "Continuous Delivery for Machine Learning" (Thoughtworks, 2019)

- **What it says:** CD4ML extends continuous delivery to three versioned artefacts - code, data, model - through a deployment pipeline. It popularised "model as a testable artefact".
- **Why it matters:** the bridge between the DevOps canon and MLOps.

## 3. The bookshelf

| Book | Year | Best for | Read instead when |
| --- | --- | --- | --- |
| Huyen, *Designing ML Systems* | 2022 | the full lifecycle, systems thinking | you want code first |
| Burkov, *Machine Learning Engineering* | 2020 | a concise engineering map | you want depth on data |
| Treveil & Dataiku, *Introducing MLOps* | 2020 | a non-technical intro for managers | you are the engineer |
| Gift & Deza, *Practical MLOps* | 2021 | hands-on AWS/GCP/Azure recipes | you are vendor-neutral |
| Chen, Murphy, Parisa, Sculley, Underwood, *Reliable ML* | 2022 | SRE thinking applied to ML | you want ML theory |
| Lakshmanan, Robinson, Munn, *ML Design Patterns* | 2020 | 30 reusable design patterns | you want a lifecycle tour |
| Hapke & Nelson, *Building ML Pipelines* | 2020 | TFX pipeline mechanics | you are not on TFX |
| Barocas, Hardt, Narayanan, *Fairness and ML* | 2023 | fairness foundations, legal context | you want a compliance checklist |

- **Huyen** is the one to buy first. **Chen et al.** is the one to read once you run something in production.
- **Barocas et al.** is a textbook, not a policy document. It is honest about its limits: the authors say most "debias" methods assume simple mathematical systems and ignore long-term effects on society.

## 4. Practitioner courses and free curricula

- **Full Stack Deep Learning 2021** (`fullstackdeeplearning.com/spring2021`): 12 weeks of lectures and labs, taught at UC Berkeley as CS194-080. Lecture 6 is infrastructure and tooling, lecture 10 testing and explainability, lecture 11 deployment and monitoring. Good when you want a structured sweep with labs.
- **Made With ML** (`madewithml.com`, Goku Mohandas): a project-based course from design to production. The 2022 open-source release had 49 lessons across data, modeling, testing, reproducibility, serving, CI/CD and monitoring. Now maintained under Anyscale and focused on Ray.
- **MLOps Zoomcamp** (DataTalks.Club): free, six modules plus a project - intro and maturity, experiment tracking with MLflow, orchestration, deployment (web, streaming, batch), monitoring (Evidently, Prometheus, Grafana), and best practices (pytest, CI/CD, Terraform).
- **CS329S, Machine Learning Systems Design** (Stanford, Chip Huyen): lecture notes and slides are public; the course covers data management, evaluation, deployment, monitoring, shifts, and team/business questions.

**How to choose:** take one course, not four. Zoomcamp if you want to deploy something in a month; FSDL if you want breadth; Made With ML if you want a single end-to-end project; CS329S notes if you want to read, not code.

## 5. Platform and tooling references

| Text | What it is | Why it is in the canon |
| --- | --- | --- |
| Baylor et al., "TFX: A TensorFlow-Based Production-Scale ML Platform" (KDD 2017, pp. 1387-1395) | the first widely cited end-to-end ML platform paper | reports time-to-production dropping from months to weeks, and a 2% app-install increase from the Google Play use case |
| Zaharia et al., "Accelerating the ML Lifecycle with MLflow" (IEEE Data Eng. Bull. 41(4):39-45, 2018) | experiment tracking, reproducibility, deployment | defined the three-part abstraction most trackers now copy |
| Li, Chen, Hermann, Zhang, Wang, "Scaling Machine Learning as a Service" (MLSys 2017) | Uber's Michelangelo | feature store, model hierarchy, one-click deployment and real-time serving at scale |
| Kubeflow Pipelines docs (`kubeflow.org`) | containerised ML workflows on Kubernetes | the reference for pipeline-as-DAG; components, pipelines, IR YAML, caching |
| Feast docs (`docs.feast.dev`) | the open-source feature store | the clearest description of the offline/online split and point-in-time joins |
| DVC docs (`doc.dvc.org`) | data and model versioning, experiment tracking | versioning large artefacts through Git metafiles, `dvc.yaml` pipelines, experiments as Git refs |
| Apache Airflow docs (`airflow.apache.org`) | workflow orchestration | DAGs, scheduler, executor, metadata database - the vocabulary of orchestration |

- **The pattern to notice:** every platform paper tells the same story - a pile of ad-hoc scripts became a platform, and the platform exists because glue code was the debt. TFX, Michelangelo, Kubeflow and MLflow are four answers to the same problem.
- **Tool docs expire.** Pin the version you cite (KFP, Feast, DVC and Airflow all ship breaking changes), and prefer the concept pages over the tutorials.

## 6. Reliability and delivery canon (the DevOps side)

MLOps inherits its operational vocabulary from software delivery. These are the sources of that vocabulary.

- **Forsgren, Humble, Kim, *Accelerate* (2018):** the research behind the four DORA keys - delivery lead time, deployment frequency, time to restore service, change fail rate. Use them for ML delivery too, with one caveat: model retraining is a deployment, so count it.
- **Beyer et al., *Site Reliability Engineering* (O'Reilly, 2016):** SLIs, SLOs, SLAs, and the error budget (error budget = 1 - SLO). Chapter 4 is the one to read. The core idea is that 100% reliability is the wrong target, because it blocks change.
- **Beyer et al., *The Site Reliability Workbook* (2018):** the practical companion, with a step-by-step recipe for implementing SLOs and an example SLO document.
- **Humble & Farley, *Continuous Delivery* (Addison-Wesley, 2010):** the deployment pipeline - commit stage, acceptance stage, capacity stage, UAT, production - with increasing confidence and increasingly production-like environments at each stage.
- **Kim, Humble, Debois, Willis, *The DevOps Handbook* (IT Revolution, 2016):** the Three Ways - flow, feedback, continual learning and experimentation.
- **Skelton & Pais, *Team Topologies* (IT Revolution, 2019):** four team types (stream-aligned, enabling, complicated-subsystem, platform) and three interaction modes (collaboration, X-as-a-Service, facilitating). The "platform team" in an ML org comes from here.
- **Wiggins, *The Twelve-Factor App* (2011, last revised 2017):** twelve factors for SaaS apps. The ones ML teams quote most: config in the environment, build/release/run separation, stateless processes, dev/prod parity, logs as event streams. Heroku open-sourced the document in 2024.

**Why these belong in an MLOps list:** almost every "MLOps problem" is a delivery or reliability problem wearing a model. If you have not read the DevOps side, you will reinvent it badly inside a notebook.

## 7. Governance and responsible AI

This is where the canon is moving fastest and where dates go stale first.

### Documentation

- **Mitchell et al., "Model Cards for Model Reporting" (FAT* 2019, pp. 220-229):** a short document with intended use, factors, metrics, evaluation data, training data, quantitative analyses (disaggregated by group), ethical considerations, and caveats. Now a standard artefact in model registries.
- **Gebru et al., "Datasheets for Datasets" (CACM 64(12):86-92, 2021):** the dataset analogue - motivation, composition, collection process, preprocessing, uses, distribution, maintenance. Read both before you write either.

### Frameworks and standards

- **NIST AI Risk Management Framework 1.0 (NIST AI 100-1, January 2023):** four functions - **govern, map, measure, manage** - plus trustworthy-AI characteristics. Voluntary, cross-sector, and the most common reference in US AI governance.
- **NIST AI 600-1, Generative AI Profile (July 2024):** a cross-sector profile of the AI RMF for generative AI, defining **12 GAI risks** (CBRN, confabulation, dangerous content, data privacy, environmental, harmful bias, human-AI configuration, information integrity, information security, intellectual property, obscene content, value chain). Useful as a checklist even outside the US.
- **ISO/IEC 42001:2023:** requirements for an AI management system (AIMS). It is a management-system standard, like ISO 27001 for security: it certifies the organisation's process, not a model. Certification is voluntary and done by independent bodies.
- **ISO/IEC 23894:2023:** guidance on AI risk management, built on ISO 31000. 26 pages. NIST publishes a crosswalk between it and the AI RMF, so you can map one onto the other.

### Principles and regulation

- **OECD AI Principles (2019, updated 2024):** the first intergovernmental AI standard, five values-based principles (inclusive growth; human rights and fairness; transparency and explainability; robustness, security and safety; accountability) plus five policy recommendations. 47 adherents including the EU.
- **EU AI Act, Regulation (EU) 2024/1689 (13 June 2024):** a product-safety-style law with a risk ladder (prohibited, high-risk, limited-risk, minimal-risk), plus obligations for general-purpose AI. It applies in stages, not all at once, and was amended in 2026; by the consolidated text, certain high-risk obligations under Annex I apply from 2 August 2028. **Do not quote dates from memory** - read EUR-Lex.
- **Barocas, Hardt, Narayanan, *Fairness and Machine Learning* (MIT Press, 2023):** the conceptual foundation under the checklists - measurement, learning, action and feedback, and what "fair" can even mean.

**A useful split:** NIST tells you *what to do*, ISO tells you *how to run a management system around it*, and the EU AI Act tells you *what is legally required*. They are complementary, not competing.

## 8. Data and testing

- **Breck, Polyzotis, Roy, Whang, Zinkevich, "Data Validation for Machine Learning" (MLSys 2019):** TensorFlow Data Validation in production. Hundreds of product teams, several petabytes of production data per day, and an analysis over more than 700 pipelines. It distinguishes single-batch validation, inter-batch validation (training/serving skew), and model unit testing.
- **Zha et al., "Data-centric Artificial Intelligence: A Survey" (ACM CSUR 57(5), Article 129, 2025):** the systematic map of data-centric AI - data acquisition, preparation, quality, and the workflow around it. It is explicit that "data-centric" is not "data-driven": the job is engineering the data, not just using it.
- **Pineau et al., "Improving Reproducibility in Machine Learning Research" (JMLR 22(164):1-20, 2021):** the NeurIPS reproducibility program and checklist. Short, practical, and the reason half the modern paper checklist exists.
- **Mattson et al., "MLPerf Training Benchmark" (MLSys 2020):** the industry benchmark that measures time-to-train to a quality target, with fixed model and data per benchmark. Useful when you need to compare hardware claims instead of believing them.

## 9. LLMOps additions

LLMOps is MLOps with a model you did not train, a prompt you do change, and an evaluation problem you cannot solve with accuracy.

- **Huyen, *AI Engineering* (O'Reilly, 2024):** foundation models, evaluation, prompt engineering, RAG, finetuning, inference optimisation, and the AI engineering stack. The successor to *Designing ML Systems*.
- **Yan, Bischof, Frye, Husain, Liu, Shankar, "What We've Learned From a Year of Building with LLMs" (2024, `applied-llms.org`):** tactical, operational and strategic lessons from practitioners. The most useful free LLM-in-production text.
- **Díaz-de-Arcaya et al., "Large Language Model Operations (LLMOps): Definition, Challenges, and Lifecycle Management" (SpliTech 2024):** a literature review that admits the term has no agreed definition yet and tries to give it one.
- **NIST AI 600-1** (above) is also the best public list of LLM-specific risks.

**The honest position:** the LLMOps canon is not settled. Read *AI Engineering* and the applied-LLMs notes, and treat everything else as a paper in progress.

## The reading ladder

| Rung | Time | Read | You can then answer |
| --- | --- | --- | --- |
| 1 | 2 hours | Sculley 2014; Breck et al. 2017 | "Why does MLOps exist, and how ready am I?" |
| 2 | 1 weekend | Sculley 2015; Sambasivan 2021; Kreuzberger 2023 | "What exactly is the discipline, and where does it fail?" |
| 3 | 2 weeks | Huyen 2022; Google's Practitioners Guide; Google maturity levels | "What does the full lifecycle look like, and what does a platform need?" |
| 4 | ongoing | SRE 2016 ch. 4-5; Accelerate; Team Topologies | "How do I run and staff this?" |
| 5 | as needed | NIST AI RMF; ISO/IEC 42001; EU AI Act; model cards and datasheets | "What must I document, and what is legally required?" |
| 6 | when LLMs are involved | Huyen *AI Engineering*; applied-LLMs.org; NIST AI 600-1 | "What changes when the model is a foundation model?" |

If you only ever read one rung, read rung 1. It is the highest ratio of understanding to pages in the whole list.

## What to trust, and what to re-check

- **Stable:** the failure modes and the vocabulary. Glue code, pipeline jungles, data cascades and training-serving skew will outlive every tool in this note.
- **Versioned, re-check yearly:** tool documentation (KFP, Feast, DVC, Airflow), standards editions (ISO/IEC 42001, 23894), and regulation (EU AI Act dates and scope).
- **Often misquoted:**
  - The "5% ML code" number. The paper says "only a tiny fraction". Quote that.
  - The maturity levels. Google has 0-2; Microsoft has 0-4.
  - Publication years. The credit-card paper is 2014; the hidden-debt paper is 2015. They are different papers with overlapping authors.
- **Drop unconfirmed numbers.** If a statistic is not in a primary source you can link, do not put it on a slide, even if everyone repeats it.

## One-line summary of the whole note

Read the failure-mode papers to understand why, the lifecycle books to understand what, the platform papers to understand where, the DevOps canon to understand how, and the standards to understand what you must prove.
