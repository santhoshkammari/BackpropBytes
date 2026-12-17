# Rules for agents working on BackpropBytes

## What this repo is
A GitHub Pages site. Source is markdown in `content/`. `tools/build.py` turns it into HTML.
Every push to `main` rebuilds and redeploys the site (`.github/workflows/pages.yml`).

## Layout
- `content/todos.md`: every topic (ID, part, section, task, status). Status here drives the site.
- `content/pages/NN.md`: short topic page for topic ID NN, in `TEMPLATE.md` shape. Only done topics have one.
- `content/map.json`: topic ID -> deep-dive folders in `content/topics/` (the "Go deeper" links).
- `content/topics/<folder>/report.md`: long deep-dive notes. Source material; do not reshape them.
- `content/syllabus/NN.md`: full syllabus outline for part NN (every subtopic).
- `content/book/chNN/`: the "Zero to Hero AI" study book (the owner's own book from the zero-to-hero-ai repo), one file per section plus `_chapter.md`. Built by `tools/build_book.py` (runs after `tools/build.py`) into `book/`. Section pages: Idea, Picture (Mermaid), full notes, Recall, Related. Mermaid is bundled in `assets/mermaid.min.js` (MIT).
- `content/nav-extra.json` (optional): extra sidebar groups for sections outside the 12 parts, e.g.
  `[{"title": "vLLM deep dive", "url": "vllm/index.html", "items": [{"title": "Scheduler", "url": "vllm/scheduler.html"}]}]`.
  URLs are relative to the site root. Pages there can be plain HTML copied into the site by the build workflow, or added to `tools/build.py`.

## Finishing a new topic
1. Write the deep-dive notes in `content/topics/<NNN-name>/report.md`.
2. Add the folder to that topic's list in `content/map.json`.
3. Write `content/pages/NN.md` from those notes, in `TEMPLATE.md` shape.
4. Mark the topic `✅ Done` in `content/todos.md`.

## The page template
`TEMPLATE.md` is the shape of every short topic page. It will change over time.

When `TEMPLATE.md` changes:
1. Rewrite each `content/pages/NN.md` to match the new template.
2. Keep the content: move facts, examples and code into the new sections. Do not drop facts. Use the deep-dive notes in `content/map.json` for anything new the template asks for.
3. If a section has no content yet, leave a short `TODO` line under it. Do not make up facts.
4. Keep the `# title` line exactly as the task name in `content/todos.md`.
5. Run `python tools/build.py content _site` and check it builds with no errors.
6. Commit with a message that names the template version, then push to `main`.

## Other rules
- Change a topic's status only in `content/todos.md`.
- Do not add PDFs or copied book or paper text. Link to sources instead.
- Do not add private or work-related content.

## Repo deep dives
- Full architecture guides of code repos live in `content/deepdives/<name>/NN-*.md` (first one: vLLM).
- Follow `DEEPDIVE.md` for a new one: one writer agent per subsystem, sections stitched whole (never summarized).
- `tools/build_deepdives.py` builds them after `tools/build.py`; add each guide to `content/nav-extra.json`.
