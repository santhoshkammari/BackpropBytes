# 01. The dataset and the starter

The starter kit is two things: a seeded generator that writes the messy corpus, and a README. There is no half-written retriever to fill in: the design is part of the exercise.

Everything lives in `content/deepdives/retrieval-capstone/starter/` in the site repo.

## Make the data

```bash
cd starter
python make_corpus.py --out data
python make_corpus.py --out data --truth
```

- `--seed 11` is the default. The same seed writes byte-identical files, so your numbers and a friend's can be compared.
- `--tickets 500` is the default size. 50 is good while you build the pipeline; the full size is good before you believe an interval.
- `--truth` prints the hidden answer key (which article answers each issue). Do not look at it until your own numbers are on paper.

`data/` is generated, not committed. Add it to `.gitignore`.

## The four files

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Entity diagram: articles have chunks; tickets resolve to one article and produce click impressions; eval queries point at a gold article and gold sentences. Product is shared metadata that enables filters.">
<defs><marker id="c11b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="24" width="170" height="88" rx="6"/>
<text class="h" x="32" y="48">articles.jsonl</text>
<text class="s m" x="32" y="70">id, title, product</text>
<text class="s m" x="32" y="88">text, updated_at</text>
<text class="s m" x="32" y="104">status, canonical</text>
<rect class="bxa" x="290" y="24" width="170" height="88" rx="6"/>
<text class="h" x="302" y="48">tickets.jsonl</text>
<text class="s m" x="302" y="70">ticket_id, user_id</text>
<text class="s m" x="302" y="88">product, plan, locale</text>
<text class="s m" x="302" y="104">subject, body, created_at</text>
<path class="ln" d="M190,58 H290" marker-end="url(#c11b)"/>
<text class="s" x="240" y="50" text-anchor="middle">resolved_by</text>
<text class="s m" x="240" y="68" text-anchor="middle">N : 1</text>
<path class="ln" d="M375,112 V150" marker-end="url(#c11b)"/>
<rect class="bxa" x="290" y="152" width="170" height="88" rx="6"/>
<text class="h" x="302" y="176">clicks.csv</text>
<text class="s m" x="302" y="198">ticket_id, user_id</text>
<text class="s m" x="302" y="216">article_id, rank</text>
<text class="s m" x="302" y="232">clicked, helpful</text>
<path class="ln" d="M105,112 V150" marker-end="url(#c11b)"/>
<rect class="bxa" x="20" y="152" width="170" height="88" rx="6"/>
<text class="h" x="32" y="176">eval_queries.jsonl</text>
<text class="s m" x="32" y="198">qid, query, query_type</text>
<text class="s m" x="32" y="216">gold_article, gold_sentences</text>
<text class="s m" x="32" y="232">segment, split, answerable</text>
<rect class="bx" x="150" y="262" width="180" height="30" rx="6"/>
<text class="s" x="240" y="282" text-anchor="middle">product: the filter key</text>
<path class="ln dash" d="M105,240 V262" marker-end="url(#c11b)"/>
<path class="ln dash" d="M375,240 V262" marker-end="url(#c11b)"/>
</svg>
<figcaption>Articles are the corpus, tickets and clicks are the behaviour, and eval queries are the only labelled set. Product is the one metadata field every table shares, which is why it is the filter you can honestly evaluate.</figcaption>
</figure>

### `articles.jsonl` (37 rows before cleaning)

| Column | Type | Meaning |
| - | - | - |
| `id` | text | `kb-000` for a current article, `kb-000-v1` for an older copy |
| `title` | text | what the article is about |
| `product` | text | `billing`, `sync`, `auth` or `export` |
| `text` | text | the markdown body, several sentences, sometimes with PII |
| `updated_at` | date | used to pick the winner when two copies are the same article |
| `status` | text | `current`, `outdated` or `policy` |
| `canonical` | text | the issue key the article belongs to |

### `tickets.jsonl` (500 rows, plus planted duplicates)

| Column | Type | Meaning |
| - | - | - |
| `ticket_id` | text | `T-1000` style; not guaranteed unique in the file |
| `user_id` | text | who wrote in; a user mostly sticks to one product |
| `product` | text | may disagree with the resolved article |
| `plan` | text | `free`, `pro`, `enterprise`; may be empty |
| `locale` | text | `en-US`, `en-GB`, `de-DE`, `ja-JP` |
| `subject`, `body` | text | free text, may be empty or huge |
| `created_at` | timestamp | may be in the future |
| `resolved_article` | text | the article the agent used, joins to `articles.id` |
| `csat` | int | 1 to 5 |
| `gold_issue` | text | the hidden issue key; do not use it as a feature |

### `clicks.csv` (about 3,000 impressions)

| Column | Type | Meaning |
| - | - | - |
| `ticket_id`, `user_id` | text | who saw the result |
| `article_id` | text | which article was shown |
| `rank` | int | 1 to 6, position in the old search box |
| `clicked` | 0/1 | position-biased: a lower rank is clicked less |
| `helpful` | 0/1 | clicked and the customer said yes |

### `eval_queries.jsonl` (100 queries)

| Column | Type | Meaning |
| - | - | - |
| `qid` | text | stable id |
| `query` | text | the customer question; some have typos on purpose |
| `query_type` | text | `lexical`, `paraphrase` or `unanswerable` |
| `segment` | text | `free` or `enterprise`; the typo slice is the free one |
| `product` | text | the product the question is about, or empty |
| `gold_article` | text | the right article, or empty |
| `gold_sentences` | list | the two fix steps that count as a correct answer |
| `answerable` | bool | false for off-topic questions |
| `split` | text | `dev` for tuning, `test` for the final number |

## What "messy" means here

The defects are planted, not random noise. Each kind is something a real export does:

| Kind | What it looks like | What a good engineer does |
| - | - | - |
| Duplicate rows | The same ticket id twice; the same article under `kb-000` and `kb-000-v1` | Dedupe, keep the newest, count what merged |
| Missing | Empty ticket body, empty plan | Keep the row, decide per field, count the choice |
| Impossible | A ticket dated 2031 | Flag it, do not trust it |
| Contradictory labels | The ticket says `sync`, its resolved article is `billing` | The article wins; the label was a guess |
| Oversized | A 4,000-character body | Truncate at a limit and say so |
| PII | Emails, phones, cards, SSNs and URLs in articles and tickets | Redact at the edge, before chunking or indexing |
| Near-duplicates | Seven article pairs that say the same thing, one older | Entity resolution, newest wins |
| Position bias | Clicks fall off with rank even for the right article | Never treat a click as a label without saying so |

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="The Unicode sandwich for this corpus: raw JSONL is decoded, audited and redacted once at the edge; typed articles and tickets flow to dedupe and chunks; bad rows branch to a reject log that ends in the report.">
<defs><marker id="c11c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="16" y="24" width="104" height="44" rx="6"/>
<text class="s" x="68" y="44" text-anchor="middle">raw JSONL</text>
<text class="s m" x="68" y="60" text-anchor="middle">utf-8</text>
<path class="ln" d="M120,46 H166" marker-end="url(#c11c)"/>
<rect class="bx" x="168" y="24" width="130" height="44" rx="6"/>
<text class="s" x="233" y="44" text-anchor="middle">audit + redact</text>
<text class="s m" x="233" y="60" text-anchor="middle">one pass, at the edge</text>
<path class="ln" d="M298,46 H344" marker-end="url(#c11c)"/>
<rect class="bx" x="346" y="24" width="118" height="44" rx="6"/>
<text class="s" x="405" y="44" text-anchor="middle">typed rows</text>
<text class="s m" x="405" y="60" text-anchor="middle">Article, Ticket</text>
<path class="ln" d="M405,68 V108" marker-end="url(#c11c)"/>
<rect class="bxo" x="300" y="110" width="164" height="44" rx="6"/>
<text class="s" x="382" y="136" text-anchor="middle">dedupe → chunks</text>
<path class="ln" d="M300,132 H250" marker-end="url(#c11c)"/>
<rect class="bxw" x="120" y="110" width="128" height="44" rx="6"/>
<text class="s" x="184" y="130" text-anchor="middle">reject log</text>
<text class="s m" x="184" y="146" text-anchor="middle">line, reason, count</text>
<path class="ln" d="M184,154 V188" marker-end="url(#c11c)"/>
<rect class="bx" x="90" y="190" width="190" height="24" rx="6"/>
<text class="s" x="185" y="206" text-anchor="middle">a row in the report</text>
<text class="s m" x="300" y="206">never a silent drop</text>
</svg>
<figcaption>Decode and redact once, at the edge. After that the pipeline only sees typed rows, and every refused row still ends up as a number in the report.</figcaption>
</figure>

## Rules of engagement

- Do not edit the JSONL by hand. Fix the reader, not the file.
- A rejected row is a result, not an error: log the id, the reason and the count.
- Redact before you chunk. A chunk that contains an email is a chunk that can be retrieved and pasted into an answer.
- Keep the raw files. Cleaning is a function from raw to clean, not a destructive step.
- The generator is the only source of data. If a value looks impossible, check `make_corpus.py`; the planted defects are all in the "plant defects" block.

Next: [02. Milestones](02-milestones.html) turns this into a build order.
