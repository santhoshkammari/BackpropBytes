# 01. The dataset and the starter

The starter kit is two things: a seeded generator that writes the messy exports, and a README. There is no half-written analysis to fill in: the design is part of the exercise.

Everything lives in `content/deepdives/capstone-01/starter/` in the site repo.

## Make the data

```bash
cd starter
python make_data.py --out data
python make_data.py --out data --truth
```

- `--seed 7` is the default. The same seed writes byte-identical files, so your numbers and a friend's numbers can be compared.
- `--users 24000` is the default size. Smaller (1000) is good while you build; the full size is good before you believe an interval.
- `--truth` prints the conversion and revenue per user the simulation actually used, per arm and per device. Do not look at it until your own numbers are on paper: it is the answer key for the data, not for the analysis.

`data/` is generated, not committed. Add it to `.gitignore`.

## The three files

- `events.csv` (UTF-8 with a BOM, ~65,600 rows): one event per row, view, cart or purchase.
- `users.csv` (latin-1, a legacy export, 24,000 rows): one assigned user per row.
- `experiments.csv` (plain UTF-8, 1 row): the experiment window and planned split.

The encodings are part of the exercise.

### `events.csv`

| Column | Type | Meaning |
| - | - | - |
| `event_id` | text | id of the event; not guaranteed unique in the file |
| `user_id` | text | who did it, `u_00000` style |
| `ts` | text | ISO timestamp, `2026-03-02T13:45:00` |
| `event_type` | text | `view`, `add_to_cart` or `purchase` |
| `revenue` | text | money for purchases (may be empty), empty otherwise |
| `page` | text | `/home`, `/pricing` or `/checkout` |

### `users.csv`

| Column | Type | Meaning |
| - | - | - |
| `user_id` | text | joins to events |
| `variant` | text | `A` or `B`; may be blank when the export lost it |
| `country` | text | may be blank; contains non-ASCII names such as `Türkiye` |
| `device` | text | `desktop`, `mobile`, `tablet`; case may vary |
| `signup_date` | text | `dd/mm/yyyy` |

### `experiments.csv`

One row: `exp_id`, `name`, `started_at`, `ended_at`, `planned_split` (`50/50`). It is the authority on the analysis window: an event outside it is not part of this experiment, even if its timestamp parses.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Entity diagram: users one to many events, experiments window filters events, and only users with variant A or B enter the per-user table.">
<defs><marker id="cp01a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="180" height="86" rx="6"/>
<text class="h" x="32" y="44">users.csv</text>
<text class="s m" x="32" y="66">user_id (key)</text>
<text class="s m" x="32" y="84">variant, country, device</text>
<text class="s m" x="32" y="100">signup_date</text>
<rect class="bxa" x="280" y="20" width="180" height="86" rx="6"/>
<text class="h" x="292" y="44">events.csv</text>
<text class="s m" x="292" y="66">event_id, user_id</text>
<text class="s m" x="292" y="84">ts, event_type</text>
<text class="s m" x="292" y="100">revenue, page</text>
<path class="ln" d="M200,50 H280" marker-end="url(#cp01a)"/>
<text class="s" x="240" y="44" text-anchor="middle">1 : N</text>
<path class="ln" d="M240,106 V138" marker-end="url(#cp01a)"/>
<rect class="bx" x="120" y="140" width="240" height="86" rx="6"/>
<text class="h" x="240" y="164" text-anchor="middle">per-user table</text>
<text class="s m" x="240" y="186" text-anchor="middle">one row per assigned user</text>
<text class="s m" x="240" y="204" text-anchor="middle">revenue, orders, converted</text>
<rect class="bxo" x="40" y="140" width="60" height="60" rx="6"/>
<text class="s mono" x="70" y="166" text-anchor="middle">exp</text>
<text class="s m" x="70" y="184" text-anchor="middle">window</text>
<path class="ln dash" d="M100,170 H118" marker-end="url(#cp01a)"/>
</svg>
<figcaption>The event window comes from the experiment file, and the join to users is what turns events into a per-user table.</figcaption>
</figure>

## What "messy" means here

The defects are planted, not random noise. Each kind is something a real export does:

| Kind | What it looks like | What a good analyst does |
| - | - | - |
| Encoding | A BOM before the first header; a latin-1 file with `Türkiye` in it | Decode at the edge (`utf-8-sig`, then `latin-1` as a last resort), then work in text |
| Structure | A row with an extra field, a row with too few | Reject the row with a reason; never let it shift later columns |
| Duplicates | The same row twice; the same `event_id` with two different revenues | Dedupe on the id, keep the latest, count the conflicts |
| Missing | Empty revenue on a purchase; empty variant; empty country | Decide per column: zero, drop, or `(unknown)`; count each choice |
| Time | `2026-02-30 25:61:00`; events before or after the window | Reject unparseable rows; filter the window, count what leaves |
| Referential | Events whose user is not in `users.csv`; users with no events | Left join with an indicator; keep zero-event users in the denominator |
| Semantics | A refund (negative purchase); whale orders; users with two orders; `Desktop` next to `desktop`; `31/02/2025` | Keep, normalise, or flag: each is a decision, not an accident |

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="The Unicode sandwich: raw bytes are decoded once at the edge, parsed into typed rows, and everything after works on typed data. Bad rows branch to a reject log.">
<defs><marker id="cp01b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="24" width="100" height="44" rx="6"/>
<text class="s" x="70" y="50" text-anchor="middle">bytes</text>
<path class="ln" d="M120,46 H168" marker-end="url(#cp01b)"/>
<rect class="bx" x="170" y="24" width="120" height="44" rx="6"/>
<text class="s" x="230" y="44" text-anchor="middle">decode once</text>
<text class="s m" x="230" y="60" text-anchor="middle">utf-8-sig → latin-1</text>
<path class="ln" d="M290,46 H338" marker-end="url(#cp01b)"/>
<rect class="bx" x="340" y="24" width="120" height="44" rx="6"/>
<text class="s" x="400" y="50" text-anchor="middle">text rows</text>
<path class="ln" d="M400,68 V108" marker-end="url(#cp01b)"/>
<rect class="bxo" x="300" y="110" width="160" height="44" rx="6"/>
<text class="s" x="380" y="136" text-anchor="middle">typed Event / User</text>
<path class="ln" d="M300,132 H250" marker-end="url(#cp01b)"/>
<rect class="bxw" x="120" y="110" width="130" height="44" rx="6"/>
<text class="s" x="185" y="130" text-anchor="middle">reject log</text>
<text class="s m" x="185" y="146" text-anchor="middle">line, reason, count</text>
<path class="ln" d="M185,154 V188" marker-end="url(#cp01b)"/>
<rect class="bx" x="90" y="190" width="190" height="32" rx="6"/>
<text class="s" x="185" y="211" text-anchor="middle">a number in the memo</text>
<text class="s m" x="300" y="211">never a silent drop</text>
</svg>
<figcaption>Decode at the edge, parse into typed rows, and send every refused row to a log that ends up in the memo.</figcaption>
</figure>

## Rules of engagement

- Do not edit the CSVs by hand. Fix the reader, not the file. (If you must, keep the original and show the diff.)
- A rejected row is a result, not an error: log the line number, the reason and the count.
- The generator is the only source of data. If you think a value is impossible, check `make_data.py`; the planted defects are all there, in the "plant defects" block.
- Keep the raw files. Cleaning is a function from raw to clean, not a destructive step.

Next: [02. Milestones](02-milestones.html) turns this into a build order.
