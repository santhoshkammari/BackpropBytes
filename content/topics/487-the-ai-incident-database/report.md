# 487 — The AI Incident Database

**Part:** 12 MLOps > Monitoring, Drift & Observability > The AI Incident Database
**Status:** done
**Started:** 2026-12-22
**Method:** read primary sources (AIID site and papers, OECD AIM, AVID, AIAAIC) → notes → report

## What it is

The AI Incident Database (AIID) is a public archive that "indexes the collective history of harms or near harms realized in the real world by the deployment of artificial intelligence systems" (https://incidentdatabase.ai/). It is a project of the Responsible AI Collaborative (RAIC), an independent nonprofit chartered to advance it (https://incidentdatabase.ai/about/). You read it like a library: one page per incident, each pointing to every source document that reported it.

The unit is the **incident**, not the article. A single crash, fraud, or discriminatory system can be described by dozens of news stories, filings and blog posts; the AIID groups them under one incident ID so the event is counted once and all its evidence sits in one place (https://incidentdatabase.ai/about/).

## Why: learn from the past, like aviation and security

The AIID is explicitly modeled on two older safety records:

- **Aviation accident and incident databases** (the FAA and NTSB records). Every accident is investigated, given an ID, and written up so the next designer can read what went wrong.
- **The CVE system** for software vulnerabilities. A shared ID makes a failure findable, comparable, and citable across vendors and years.

The AIID paper argues that AI development repeats failures because the field has no memory of them; a shared catalog turns "we heard this went badly somewhere" into a searchable precedent (McGregor, *Preventing Repeated Real World AI Failures by Cataloging Incidents: The AI Incident Database*, IAAI-21, https://arxiv.org/abs/2011.08512). The same paper notes that air-travel fatalities per passenger mile fell about 81-fold since 1970, and credits a large part of that to systematic accident investigation and shared records.

## History

- **November 2020:** public launch, then under the Partnership on AI, with more than 1,000 reports already indexed (https://incidentdatabase.ai/about/; https://arxiv.org/abs/2011.08512).
- **Later:** the project spun out to the independent Responsible AI Collaborative, which now runs it (https://incidentdatabase.ai/about/).

## The record model

The AIID is more than a list of links. Its schema (described in the Editor's Guide, https://docs.incidentdatabase.ai/editors-guide/) separates:

| Record | What it is |
|---|---|
| **Incident** | One real-world event, with a stable incident ID (for example, incident 4). |
| **Report** | One source document about the event: a news article, a court filing, a company blog post, a paper. |
| **AI issue** | The specific potential harm an incident exhibits (for example, unsafe autonomous driving). Issues can be shared across incidents. |
| **Incident variant** | Another incident that looks like a different manifestation of the same underlying issue, grouped so variants do not get treated as unrelated. |
| **Entity** | A party or system involved: the developer, the deployer, the harmed party, the implicated AI system. |
| **Classification** | A taxonomy-specific label attached by annotators (CSET, GMF, MIT AI Risk Repository). |
| **Incident response** | What was done afterwards: recall, policy change, lawsuit, regulator action. |

Separating *incident* from *report* is what makes counting possible. Two hundred articles about one outage are one incident; one article that mentions three separate harms may feed three incidents.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Three source documents on the left, a news article, a court filing and a company blog, all point into one incident box, incident 4, the 2018 Uber autonomous vehicle crash in Tempe. The incident points to three taxonomy classifications, CSETv1, GMF and MIT. Below, four chips show what is also linked to every incident: AI issues, variants, entities and responses.">
<defs><marker id="t487r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">from source document to classified incident</text>
<text class="s m" x="90" y="38" text-anchor="middle">reports (sources)</text>
<text class="s m" x="275" y="38" text-anchor="middle">incident</text>
<text class="s m" x="420" y="38" text-anchor="middle">classifications</text>
<rect class="bx" x="20" y="48" width="140" height="28" rx="5"/>
<text class="s" x="90" y="66" text-anchor="middle">news article</text>
<rect class="bx" x="20" y="84" width="140" height="28" rx="5"/>
<text class="s" x="90" y="102" text-anchor="middle">court filing</text>
<rect class="bx" x="20" y="120" width="140" height="28" rx="5"/>
<text class="s" x="90" y="138" text-anchor="middle">company blog</text>
<path class="la" d="M160,62 H208" marker-end="url(#t487r1a)"/>
<path class="la" d="M160,98 H208" marker-end="url(#t487r1a)"/>
<path class="la" d="M160,134 H208" marker-end="url(#t487r1a)"/>
<rect class="bxa" x="210" y="48" width="130" height="100" rx="6"/>
<text class="s" x="275" y="80" text-anchor="middle">incident 4</text>
<text class="s m" x="275" y="100" text-anchor="middle">Uber AV crash</text>
<text class="s m" x="275" y="118" text-anchor="middle">Tempe, 2018</text>
<rect class="bx" x="380" y="48" width="80" height="26" rx="5"/>
<text class="s" x="420" y="65" text-anchor="middle">CSETv1</text>
<rect class="bx" x="380" y="84" width="80" height="26" rx="5"/>
<text class="s" x="420" y="101" text-anchor="middle">GMF</text>
<rect class="bx" x="380" y="120" width="80" height="26" rx="5"/>
<text class="s" x="420" y="137" text-anchor="middle">MIT</text>
<path class="la" d="M340,61 H378" marker-end="url(#t487r1a)"/>
<path class="la" d="M340,97 H378" marker-end="url(#t487r1a)"/>
<path class="la" d="M340,133 H378" marker-end="url(#t487r1a)"/>
<path class="gr" d="M20,176 H460"/>
<text class="s m" x="20" y="200">linked to every incident</text>
<rect class="bx" x="20" y="212" width="100" height="30" rx="5"/>
<text class="s" x="70" y="231" text-anchor="middle">AI issues</text>
<rect class="bx" x="130" y="212" width="100" height="30" rx="5"/>
<text class="s" x="180" y="231" text-anchor="middle">variants</text>
<rect class="bx" x="240" y="212" width="100" height="30" rx="5"/>
<text class="s" x="290" y="231" text-anchor="middle">entities</text>
<rect class="bx" x="350" y="212" width="100" height="30" rx="5"/>
<text class="s" x="400" y="231" text-anchor="middle">responses</text>
<text class="s m" x="20" y="272">entities name who built it, who deployed it,</text>
<text class="s m" x="20" y="290">who was harmed, and which system was involved.</text>
</svg>
<figcaption>Many reports roll up into one incident, and each incident carries issues, entities, responses and taxonomy labels.</figcaption>
</figure>

## One incident, up close: #4

The AIID page for incident 4 (https://incidentdatabase.ai/cite/4/) describes the March 2018 crash in Tempe, Arizona, where an Uber test autonomous vehicle struck and killed the pedestrian Elaine Herzberg. The page holds **25 reports**, and names its editors (Sean McGregor and Khoa Lam). It carries four taxonomy classifications: CSETv0, CSETv1, GMF and MIT. This is a normal incident page: a human-readable summary, the full source list, the taxonomy labels, and the entity roles.

## How incidents are classified

Classifications are not free text. The AIID applies published taxonomies, each with its own vocabulary:

- **CSET AI Harm Taxonomy (v0, v1)** from Georgetown's Center for Security and Emerging Technology. Two independent annotators label each incident and disagreements are reviewed; by 2024, 214 incidents carried CSET classifications (https://incidentdatabase.ai/apps/classifications/).
- **GMF** (Goals, Methods, Failures), which asks what the system was trying to do, how, and where it failed. It uses confidence modifiers for uncertain cases; by 2024, 188 incidents carried GMF labels.
- **MIT AI Risk Repository**, applied at scale by a machine classifier with a prompt (`aiid.v2`) and a human-correction flag (https://airisk.mit.edu/).

Because the taxonomies overlap, one incident can be counted in several charts at once. That is a feature for browsing, but a trap for naive counting.

## How big is it?

- **November 2020 (launch):** more than 1,000 reports (https://arxiv.org/abs/2011.08512).
- **September 2024:** more than 750 incidents and more than 3,000 reports (https://arxiv.org/abs/2409.16425).
- **Q3 2026:** one editorial roundup added 179 new incident IDs, numbered 1,619 to 1,797 (https://incidentdatabase.ai/blog/).
- **December 2026:** the latest incident IDs shown on the home page are in the 1,900s (1908, 1909, 1910), and the bibliography lists 1,273 works that cite AIID data (https://bib.incidentdatabase.ai/).

Incident IDs are not a dense count: they can have gaps, and the number of incidents is therefore not exactly the largest ID. Reports grow faster than incidents, because each new article about an old event becomes another report.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A timeline with three points. November 2020: launch, more than 1,000 reports. September 2024: more than 750 incidents and more than 3,000 reports. December 2026: incident IDs in the 1,900s and 1,273 works citing AIID data.">
<defs><marker id="t487r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">scale over time</text>
<path class="la" d="M40,150 H450" marker-end="url(#t487r2a)"/>
<circle class="fa" cx="90" cy="150" r="5"/>
<circle class="fa" cx="250" cy="150" r="5"/>
<circle class="fa" cx="410" cy="150" r="5"/>
<text class="s m" x="90" y="176" text-anchor="middle">Nov 2020</text>
<text class="s m" x="250" y="176" text-anchor="middle">Sep 2024</text>
<text class="s m" x="410" y="176" text-anchor="middle">Dec 2026</text>
<text class="s" x="90" y="62" text-anchor="middle">launch</text>
<text class="s ok" x="90" y="84" text-anchor="middle">1,000+ reports</text>
<text class="s" x="250" y="62" text-anchor="middle">750+ incidents</text>
<text class="s ok" x="250" y="84" text-anchor="middle">3,000+ reports</text>
<text class="s" x="410" y="62" text-anchor="middle">IDs in the 1,900s</text>
<text class="s ok" x="410" y="84" text-anchor="middle">1,273 citing works</text>
<path class="ln dash" d="M90,100 V144"/>
<path class="ln dash" d="M250,100 V144"/>
<path class="ln dash" d="M410,100 V144"/>
<text class="s m" x="20" y="214">Every new article about an old event is another report.</text>
</svg>
<figcaption>Reports grew from 1,000+ at launch to 3,000+ in 2024, while incidents passed 750 and later reached IDs in the 1,900s.</figcaption>
</figure>

## Getting the data

The AIID is meant to be reused, and it publishes everything four ways (https://incidentdatabase.ai/research/snapshots/):

1. **Weekly MongoDB snapshot**, as JSON, CSV or a Mongo archive (about 170 MB in December 2026).
2. **Weekly Excel export** for spreadsheet users.
3. **Read-only GraphQL API** at `https://incidentdatabase.ai/api/graphql`. Since the automated-traffic boom it requires a logged-in account (HTTP 401 with `API_LOGIN_REQUIRED` otherwise), but schema introspection is open (https://github.com/responsible-ai-collaborative/aiid).
4. **Open-source code** in the `responsible-ai-collaborative/aiid` GitHub repository.

The terms of use license the core database under CC BY-SA 4.0. Submitted incident report text and submissions are excluded from that license, so quote them from the original source, not from the AIID (https://incidentdatabase.ai/terms-of-use/).

## What is hard about curating AI incidents

The 2024 paper *Lessons for Editors of AI Incidents* (https://arxiv.org/abs/2409.16425) names the recurring difficulties:

- **Temporal ambiguity:** a harm may unfold over months (a hiring system used for years), so the event has no clean date.
- **Multiplicity:** one event produces many reports, and one report can describe several harms. Editors must decide what is one incident.
- **Aggregate and societal harms:** a model that shifts wages or attention harms many people slowly, with no single victim or moment.
- **Epistemic uncertainty:** the AI's role may be alleged, contested, or one cause among many.

The schema's answers are the incident/report split, AI issues (a harm can span incidents), variants, and confidence modifiers on taxonomy labels.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The editorial flow. Submit a report, then triage: is it AI, is there harm, is it a duplicate. The report is attached to an existing incident or opened as a new incident ID. Then it is classified with taxonomies, and finally published and exported as a snapshot, Excel file or API.">
<defs><marker id="t487r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">the editorial loop</text>
<rect class="bx" x="20" y="40" width="160" height="50" rx="6"/>
<text class="s" x="100" y="63" text-anchor="middle">submit a report</text>
<text class="s m" x="100" y="80" text-anchor="middle">article, filing, blog</text>
<path class="la" d="M180,65 H218" marker-end="url(#t487r3a)"/>
<rect class="bx" x="220" y="40" width="240" height="50" rx="6"/>
<text class="s" x="340" y="63" text-anchor="middle">triage: AI? harm? duplicate?</text>
<text class="s m" x="340" y="80" text-anchor="middle">a human editor decides</text>
<path class="la" d="M340,90 V128" marker-end="url(#t487r3a)"/>
<rect class="bxa" x="220" y="130" width="240" height="50" rx="6"/>
<text class="s" x="340" y="153" text-anchor="middle">attach to an existing incident</text>
<text class="s m" x="340" y="170" text-anchor="middle">or open a new incident ID</text>
<path class="la" d="M220,155 H182" marker-end="url(#t487r3a)"/>
<rect class="bx" x="20" y="130" width="160" height="50" rx="6"/>
<text class="s" x="100" y="153" text-anchor="middle">classify</text>
<text class="s m" x="100" y="170" text-anchor="middle">CSET, GMF, MIT</text>
<path class="la" d="M100,180 V228" marker-end="url(#t487r3a)"/>
<rect class="bxo" x="20" y="230" width="440" height="44" rx="6"/>
<text class="s" x="240" y="257" text-anchor="middle">publish → weekly snapshot, Excel, GraphQL API</text>
</svg>
<figcaption>Humans decide what counts as an incident; the published result is exported every week for reuse.</figcaption>
</figure>

## Related trackers

The AIID is one of several incident resources, with different curation models:

- **OECD AI Incidents and Hazards Monitor (AIM)** (https://oecd.ai/en/incidents): automated. It watches news through Event Registry, classifies articles with LLMs, and records both **incidents** (actual harm) and **hazards** (potential harm). In December 2026 it showed about 20,168 incidents and hazards. Its methodology page describes the LLM pipeline and its human review.
- **AIAAIC Repository** (https://www.aiaaic.org/aiaaic-repository): a long-running manually curated list of AI, algorithmic and autonomous systems incidents and controversies.
- **AVID** (AI Vulnerability Database, https://avidml.org/): vulnerabilities, closer to the CVE model, with a taxonomy for AI security and safety weaknesses.
- **MIT AI Risk Repository** (https://airisk.mit.edu/): a taxonomy of AI risks, which also classifies AIID incidents.
- **Political Deepfakes Incidents Database** and **DAIL** (a data catalog of AI incidents and laws): narrower, domain-specific datasets.

The practical difference: AIID is deep per incident (many reports, taxonomy labels, human review) but slow and selective; AIM is broad and fast but machine-classified and noisier. Neither gives rates, because neither knows the denominator of how many systems were deployed.

## Using it in an ML monitoring loop

- **Before deploy:** search for your use case and model family to read prior failures. It is the closest thing AI has to an accident report file.
- **During monitoring:** turn the top incident patterns for your domain into alert rules or red-team tests. A drift alert that matches a known incident type is easier to act on.
- **After an incident:** map your event onto an existing incident or open a new one. Taxonomy labels help you find comparable cases and responses (recalls, lawsuits, policy changes).
- **In governance:** cite incident IDs in risk assessments and model cards; the ID is stable and auditable.

## Limits and pitfalls

- **Reported, not real, distribution:** the database can only hold what someone noticed and wrote down. Media attention, language and jurisdiction all bias coverage.
- **No denominators:** counts of incidents cannot tell you a failure rate, because the number of deployed systems is unknown.
- **Counts are not comparable across sites:** one AIID incident may be 25 reports, while AIM counts articles per event differently.
- **Lags and revisions:** entries are edited after publication; use the dated snapshot if you need reproducible numbers.
- **Not a legal record:** the AIID summarizes and links; it does not establish liability or causation.
- **License boundary:** core data is CC BY-SA 4.0, but report text is not; link to the original source.

## Sources

- https://incidentdatabase.ai/ and https://incidentdatabase.ai/about/
- https://incidentdatabase.ai/cite/4/
- https://docs.incidentdatabase.ai/editors-guide/ (Editor's Guide)
- https://incidentdatabase.ai/apps/classifications/
- https://incidentdatabase.ai/research/snapshots/
- https://incidentdatabase.ai/terms-of-use/
- https://bib.incidentdatabase.ai/ (bibliography)
- https://incidentdatabase.ai/blog/
- McGregor, *Preventing Repeated Real World AI Failures by Cataloging Incidents*, IAAI-21: https://arxiv.org/abs/2011.08512
- *Lessons for Editors of AI Incidents*: https://arxiv.org/abs/2409.16425
- https://github.com/responsible-ai-collaborative/aiid
- OECD AIM: https://oecd.ai/en/incidents
- AVID: https://avidml.org/
- AIAAIC Repository: https://www.aiaaic.org/aiaaic-repository
- MIT AI Risk Repository: https://airisk.mit.edu/
