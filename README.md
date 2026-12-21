# BackpropBytes

**AI from zero to hero, one topic at a time.**

[![build](https://github.com/santhoshkammari/BackpropBytes/actions/workflows/pages.yml/badge.svg?branch=main)](https://github.com/santhoshkammari/BackpropBytes/actions/workflows/pages.yml)
[![last deploy](https://img.shields.io/github/deployments/santhoshkammari/BackpropBytes/github-pages?label=last%20deploy)](https://santhoshkammari.github.io/BackpropBytes/)

Live site: **https://santhoshkammari.github.io/BackpropBytes/**

![The BackpropBytes home page](docs/screenshot.png)

A free study site that goes from Python internals to LLMs, agents and MLOps. It is one
curriculum of 12 parts; each part has sections, and each section holds short topic pages,
long reads and guides. Every part also has a syllabus page listing all its subtopics.

## Status

<!-- status:start -->
| Part | Topics done |
|:--|--:|
| 01 Python & Scientific Computing | 36 / 36 |
| 02 Data Structures & Algorithms (Coding Interviews) | 10 / 31 |
| 03 Mathematical Foundations | 0 / 50 |
| 04 Classical Machine Learning | 0 / 53 |
| 05 Deep Learning | 0 / 49 |
| 06 Sequence Models & Transformers | 0 / 38 |
| 07 Computer Vision | 0 / 38 |
| 08 NLP & Applications | 0 / 26 |
| 09 Large Language Models | 0 / 43 |
| 10 Agents | 0 / 35 |
| 11 Retrieval, Search & Generative Models | 0 / 39 |
| 12 MLOps | 0 / 64 |
| **All parts** | **46 / 502** |
<!-- status:end -->

Status comes from `content/todos.md` (one row per topic). The table is written by
`python tools/tree.py content`, so do not edit it by hand.

## Use the repo

- **Read the site:** the sidebar lists everything in reading order ("Done only" hides
  unwritten topics), `/` searches, `graph.html` draws the whole curriculum, and
  Previous / Next at the bottom of each page follow one reading order.
- **Preview locally:**

  ```
  pip install markdown
  python tools/build.py content _site
  python -m http.server -d _site 8000
  ```

  Then open http://localhost:8000/.
- **Add or update a page:** read `content/tree.json` first, then follow `AGENTS.md`
  (topic: notes in `content/topics/`, page in `content/pages/`; long read: `content/book/`;
  guide: `DEEPDIVE.md`). Run `python tools/tree.py content` and commit `content/tree.json`
  with the change.
- **Check before pushing:** `python tools/check_diagrams.py content`.

How to contribute: branch, make the change, run the build and diagram checks, and open a
PR against `main`; `AGENTS.md` has the page rules.

## Layout

```
content/          the curriculum: todos.md, pages/, topics/, book/, deepdives/, placement.json, tree.json
assets/           fonts (SIL OFL), diagram styles, Mermaid and the graph library (MIT)
tools/            tree.py (tree.json + the status table), build.py (the site), check_diagrams.py
AGENTS.md         rules for agents that add or update pages
TEMPLATE.md       shape of every short topic page
DEEPDIVE.md       how to write a guide like the vLLM one
```

## Build and deploy

Every push to `main` rebuilds and deploys the site to GitHub Pages
(`.github/workflows/pages.yml`, about a minute). CSS and script links carry a version tag,
so browsers load the new files after each deploy.
