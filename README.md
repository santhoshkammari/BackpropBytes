# BackpropBytes

**AI from zero to hero, one topic at a time.**

Live site: **https://santhoshkammari.github.io/backprop-bytes/**

BackpropBytes is a free study site that goes from Python internals to LLMs, agents and MLOps.
It is one curriculum of 12 parts. Each part has sections, and each section holds three kinds of page:

| Kind | What it is | Where it lives on the site |
|---|---|---|
| Topic | One concept in four tabs: Concept, Technical, Hands-on, Interview. | `learn/NN-<name>.html` |
| Long read | A full chapter-length note on the section's subject, with the same four tabs. | `notes/<name>.html` |
| Guide | A complete deep dive into one system, read from its code (first one: vLLM). | `vllm/...` |

Topics also link to their own **deep dives** (`topics/...`): the full study notes behind each lesson.

## The 12 parts

1. Python & Scientific Computing
2. Data Structures & Algorithms
3. Mathematical Foundations
4. Classical Machine Learning
5. Deep Learning
6. Sequence Models & Transformers
7. Computer Vision
8. NLP & Applications
9. Large Language Models (the vLLM guide sits under Inference & Serving)
10. Agents
11. Retrieval, Search & Generative Models
12. MLOps

Every part has a home page: why it matters, the goal, the outcomes and one picture of the whole idea, then its topics.
It also has a full syllabus page that lists every subtopic, and an **experts** page: one free course, book or talk for each topic, with the exact lecture or chapter to open.

## Find your way around

- **Front page:** one screen with a start button, the knowledge graph and the 12 parts.
- **Sidebar:** the part you are in, with its sections, topics, long reads and guides. A topic with no page yet is plain text.
- **Four tabs** on every topic and long read: **Concept** (the idea), **Technical** (code, cost, real systems, papers), **Hands-on** (many simple examples)
  and **Interview** (questions with answers). A tab that nobody has written yet says so.
- **Search:** press `/` anywhere and type. It looks in titles and in the text of every lesson, long read, guide page and deep dive.
- **Knowledge graph:** `graph.html` draws the whole curriculum. Click a dot to open it.
- **Previous / Next** at the bottom of every page follow one reading order through the whole site.
- **Theme:** dark by default, with a light toggle in the top right.
- **Found a mistake?** Every page ends with a link that opens a GitHub issue with the page filled in.

## How the repo is organised

```
content/     everything that you read on the site, in markdown
ui/          everything that turns it into the site
PLAN.md      how agents research one concept on the whole internet and write its four tabs
AGENTS.md    rules for agents that add or update pages
Makefile     the commands: make setup, serve, check
```

How to help, for people: [CONTRIBUTING.md](.github/CONTRIBUTING.md).

Inside `ui/`:

```
theme/       the look (style.css) and the browser scripts of the site
assets/      fonts (SIL OFL), diagram styles, KaTeX, Mermaid and the graph library (MIT)
tools/       the commands: build, mapping tree, tracker and checks
tests/       tests of the build code
docs/        how to write and review: template, review list, guide recipe, tracker
```

Inside `content/`:

```
todos.md            every topic: ID, part, section, task, status (drives the site)
parts/NN.md         the overview on the home page of part NN
pages/NN.md         the Concept tab of topic NN, in ui/docs/TEMPLATE.md shape
pages/NN.<tab>.md   its other tabs: NN.technical.md, NN.hands-on.md, NN.interview.md
progress.json       how far each topic is; ui/docs/TRACKER.md is generated from it
map.json            topic ID -> its deep-dive folders in topics/
topics/<folder>/    deep-dive notes (report.md)
syllabus/NN.md      full syllabus outline for part NN
experts/NN.md       the best free course or book for every topic of part NN
book/chNN/*.md      long reads, with their other tabs in the same way
deepdives/<name>/   guides (vllm/ is the first)
placement.json      which section each long read and guide belongs to (hand-edited)
tree.json           the mapping tree: generated, never edited by hand
```

Inside `ui/tools/`:

```
build.py            builds the whole site; its code is in builder/, one file for each job
tree.py             builds content/tree.json from content/ and checks placement.json
tracker.py          updates progress.json and ui/docs/TRACKER.md
check_diagrams.py   checks the SVG diagrams in the markdown
check_lessons.py    checks the shape of a lesson and runs its code
check_text.py       checks the text of the built pages: lists, bare addresses, lost signs, working notes
check_site.py       checks the built site: links, tabs, page heads, sitemap, contrast, names
check_links.py      opens every address of the experts list and names the dead ones
check_width.py      opens every built page in Chrome at 360 px and finds sideways scrolling
```

## The mapping tree

`content/tree.json` is the single source of truth for where every page sits:
part > section > topics, long reads and guides. Each entry has an `id`, `title`, `url`, `source`
file and, for topics, a `status`. The file also holds the reading order and the redirects from old URLs.
The sidebar, graph, part pages and Previous / Next are all generated from it.

To move a long read or a guide, change its line in `content/placement.json` and run `python ui/tools/tree.py content`.

## Look and feel

Every page uses the Reflect theme (Instrument Serif headings, IBM Plex Mono text, warm dark palette with
a light toggle, coral rules) and the full-width layout: a sidebar on the left, and content that fills the rest of the screen.
There is no right sidebar.
This is the default for every page, and `AGENTS.md` requires it.

## Add or update pages

1. Read `content/tree.json` to see where the page belongs.
2. **A topic:** follow "Finishing a topic" in `AGENTS.md`: write its tabs in `ui/docs/TEMPLATE.md` shape, have another agent review them against `ui/docs/REVIEW.md`, merge, then check them live.
   To fill an empty tab, add its file beside the Concept file. `python ui/tools/tracker.py tabs` lists the pages that miss one.
3. **A long read:** add `content/book/chNN/MM-slug.md` and give it a line in `content/placement.json`.
4. **A guide:** follow `ui/docs/DEEPDIVE.md`, then give it a line under `"guides"` in `content/placement.json`.
5. Run `python ui/tools/tree.py content` and `python ui/tools/check_diagrams.py content`, and commit `content/tree.json` with your change.

When `ui/docs/TEMPLATE.md` changes, agents follow `AGENTS.md` to bring every topic page to the new shape.

## Build and deploy

Every push to `main` rebuilds the site and deploys it to GitHub Pages
(`.github/workflows/pages.yml`, about a minute). CSS and script links carry a version tag,
so browsers load the new files after each deploy.

Preview locally:

```
make setup    # once: installs the one Python package that the build needs
make serve    # builds the site and serves it
make check    # every check that a pull request must pass
```

Without `make`: `pip install -r ui/requirements.txt`, `python ui/tools/build.py content _site`, `python -m http.server -d _site 8000`.

Then open http://localhost:8000/.
