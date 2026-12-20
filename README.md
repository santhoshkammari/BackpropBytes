# BackpropBytes

**AI from zero to hero, one topic at a time.**

Live site: **https://santhoshkammari.github.io/BackpropBytes/**

BackpropBytes is a free study site that goes from Python internals to LLMs, agents and MLOps.
It is one curriculum of 12 parts. Each part has sections, and each section holds three kinds of page:

| Kind | What it is | Where it lives on the site |
|---|---|---|
| Topic | A short page: the idea, a picture, a little code, recall questions. | `learn/NN-<name>.html` |
| Long read | A full chapter-length note on the section's subject. | `notes/<name>.html` |
| Guide | A complete deep dive into one system, read from its code (first one: vLLM). | `vllm/...` |

Topics also link to their own **deep dives** (`topics/...`): the full study notes behind each short page.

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

Every part also has a full syllabus page that lists every subtopic.

## Find your way around

- **Sidebar:** every part, section, topic, long read and guide, in reading order. "Done only" hides topics that are not written yet.
- **Search:** press `/` anywhere and type.
- **Knowledge graph:** `graph.html` draws the whole curriculum. Click a dot to open it.
- **Previous / Next** at the bottom of every page follow one reading order through the whole site.
- **Theme:** dark by default, with a light toggle in the top right.

## Comments

Content pages end with a **Discussion** box powered by [giscus](https://giscus.app) and GitHub Discussions
(Discussions must be enabled on the repository). The widget is not loaded with the page: `site.js` injects it
only when you scroll down to it. Each page maps to one discussion by its URL (`data-mapping="url"`), so a page
keeps the same thread even when its title changes.

To turn comments off:

- **Everywhere:** set `COMMENTS = False` (or empty `GISCUS`) near the top of `tools/build.py` and rebuild.
- **On one page:** pass `comments=False` to `page()` where that page is written.
- **The threads:** they are ordinary discussions in `santhoshkammari/BackpropBytes`; delete, lock or convert
  them there. Removing the giscus app from the repository also stops new comments from posting.

The setup lives in `GISCUS` in `tools/build.py` (repository id, category `Q&A` and its id). If the repository
or category changes, copy the new values from https://giscus.app.

## How the repo is organised

```
content/
  todos.md            every topic: ID, part, section, task, status (drives the site)
  pages/NN.md         short topic page for topic NN, in TEMPLATE.md shape
  map.json            topic ID -> its deep-dive folders in topics/
  topics/<folder>/    deep-dive notes (report.md)
  syllabus/NN.md      full syllabus outline for part NN
  book/chNN/*.md      long reads
  deepdives/<name>/   guides (vllm/ is the first)
  placement.json      which section each long read and guide belongs to (hand-edited)
  tree.json           the mapping tree: generated, never edited by hand
assets/               fonts (SIL OFL), diagram styles, Mermaid and the graph library (MIT)
tools/
  tree.py             builds content/tree.json from content/ and checks placement.json
  build.py            builds the whole site from the tree
  check_diagrams.py   checks the SVG diagrams in the markdown
TEMPLATE.md           shape of every short topic page (changes over time)
DEEPDIVE.md           how to write a guide like the vLLM one
AGENTS.md             rules for agents that add or update pages
```

## The mapping tree

`content/tree.json` is the single source of truth for where every page sits:
part > section > topics, long reads and guides. Each entry has an `id`, `title`, `url`, `source`
file and, for topics, a `status`. The file also holds the reading order and the redirects from old URLs.
The sidebar, search, graph, part pages and Previous / Next are all generated from it.

To move a long read or a guide, change its line in `content/placement.json` and run `python tools/tree.py content`.

## Look and feel

Every page uses the Reflect theme (Instrument Serif headings, IBM Plex Mono text, warm dark palette with
a light toggle, coral rules) and the full-width layout: content fills the space beside the sidebar,
text lines stay at a readable length, and code, tables and diagrams use the full width.
This is the default for every page, and `AGENTS.md` requires it.

## Add or update pages

1. Read `content/tree.json` to see where the page belongs.
2. **A topic:** write the deep-dive notes in `content/topics/<NNN-name>/report.md`, add the folder to
   `content/map.json`, write `content/pages/NN.md` in `TEMPLATE.md` shape, and mark the topic `✅ Done` in `content/todos.md`.
3. **A long read:** add `content/book/chNN/MM-slug.md` and give it a line in `content/placement.json`.
4. **A guide:** follow `DEEPDIVE.md`, then give it a line under `"guides"` in `content/placement.json`.
5. Run `python tools/tree.py content` and `python tools/check_diagrams.py content`, and commit `content/tree.json` with your change.

When `TEMPLATE.md` changes, agents follow `AGENTS.md` to bring every topic page to the new shape.

## Build and deploy

Every push to `main` rebuilds the site and deploys it to GitHub Pages
(`.github/workflows/pages.yml`, about a minute). CSS and script links carry a version tag,
so browsers load the new files after each deploy.

Preview locally:

```
pip install markdown
python tools/build.py content _site
python -m http.server -d _site 8000
```

Then open http://localhost:8000/.
