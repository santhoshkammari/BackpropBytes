# Rules for agents working on BackpropBytes

## What this repo is
A GitHub Pages site (https://santhoshkammari.github.io/backprop-bytes/). Source is markdown in `content/`.
`ui/tools/build.py` turns it into HTML (the code is in `ui/tools/builder/`, the styles and browser scripts are in `ui/theme/`). Every push to `main` rebuilds and redeploys the site (`.github/workflows/pages.yml`).

## The owner's rules (read them first, they win over everything below)
These are settled. Do not ask about them again and do not change them unless the owner says so.
1. **It is a Wikipedia of all of AI, from start to end, for everybody.** It tracks nothing: no done marks, counts, progress, "continue" or "up next".
   A topic with no page yet is fine. It is plain text in the lists, and an agent fills it later.
2. **Left sidebar plus content, and nothing else.** The content uses the full width of the screen that is left. No right sidebar, no "On this page" column, no width cap.
3. **The front page is one laptop screen without scrolling:** a headline, one start button, the real knowledge graph (every part, section and page,
   with the names of the parts showing; a click on a dot opens it) and one tile for each part.
4. **Every part has a home page that calms and motivates.** See "The home page of a part".
5. **Every topic and every long read has four tabs: Concept, Technical, Hands-on, Interview.** Always these four, in this order, also when a tab is still empty.
   See "The four tabs".
6. **Simple first.** Nothing on a page may scare a reader or distract from the text. Easy words, short sentences, no hype.
7. **The repo root stays clean.** What people read is in `content/`, everything else is in `ui/`. Do not add files or folders to the root.
8. **Do not delete content.** Move it or improve it.

## The four tabs
A topic is one page with one address. Under its title the reader picks a tab:

| Tab | What the reader gets | File |
|---|---|---|
| **Concept** | Everything about the idea: the problem, small numbers, pictures, the formula, why it works, when to use it. | `content/pages/NN.md` |
| **Technical** | Code and everything technical: build it from scratch, cost, real systems, what goes wrong, the papers. | `content/pages/NN.technical.md` |
| **Hands-on** | Simple examples, and a lot of them. Then small tasks with closed answers. | `content/pages/NN.hands-on.md` |
| **Interview** | Interview-level questions with full answers, traps, trade-offs, the 30-second answer. | `content/pages/NN.interview.md` |

- A long read works the same way: `content/book/chNN/MM-slug.md` is its Concept tab, `MM-slug.technical.md` and so on stand beside it.
- **To fill a tab, add its file.** Nothing else changes: no list, no `tree.json`, no code. To see what is missing: `python ui/tools/tracker.py tabs 20`.
- A tab with no file shows "Not written yet." Do not add empty files, counts or "coming soon".
- One fact has one home. The other tabs link to it with `[Concept](#tab-concept)`, `[Technical](#tab-technical)`, `[Hands-on](#tab-hands-on)` or `[Interview](#tab-interview)`.
- Everything that was on the site before the tabs is in Concept. Many of those lessons still hold code, tasks and interview questions there.
  Leave them, unless you write the other tabs of that topic: then move them as "Move, then add" in `PLAN.md` says.
- What goes in each tab, heading by heading: `ui/docs/TEMPLATE.md`.
- Guides, deep dives, the syllabus and the home pages of the parts have no tabs.
- The code is `tabs()` in `ui/tools/builder/pages.py` and `reveal()` in `ui/theme/site.js`. The names are `TABS` in `ui/tools/tree.py`.
  An address such as `...html#tab-technical` opens a tab, and `...html#some-heading` opens the tab that holds the heading.
  Heading ids are unique on the page: if Concept has `#sources`, the one in Technical is `#sources_1`.

## The home page of a part
It works like the abstract of a research paper: after one screen the reader has the whole idea, knows why it is worth the time, and feels able to start.
The text is `content/parts/NN.md`. The build puts the part name above it, and a start button and the closed lists of topics below it. In this order:
1. **The idea**, two or three sentences with no heading. A person who has never heard of the subject understands every word.
2. **One picture** of the whole concept, drawn by the rules in "Diagrams". Show how the pieces work together, not a list of the sections. At most 480 wide and 410 high.
3. `## Why it matters`: a real reason to learn this and where the reader meets it. Honest and interesting, 40 to 70 words.
4. `## Goal`: one sentence. What the reader can do at the end that they cannot do now.
5. `## Outcomes`: "After this part you can:" and four short lines that start with a verb.

No topic counts, no lists of terms, no formulas, no "advanced" or "prerequisites". A new part needs this file too: the build stops without it.

## The experts list
`content/experts/NN.md` names, for every topic of part NN, one free course, book or talk by people who know it well, and the exact place in it to open.
It is built to `experts/`, and the sidebar and the home page of each part link to it. The reader wants wisdom, not a pile of links:
- **One pick for each topic**, on one line: `- **Exact topic title**: Watch [Lecture 17: Python Classes](address), MIT 6.100L. Why this one.`
  Start with Watch, Read, Do or Use. Name the lecture, chapter or section, who made it, and why in one or two plain sentences. If it leaves out a big piece, say so.
  A second link only if the reader needs it first.
- **Free, with no account.** No paid or "audit" courses, no pirated books, no link lists, no anonymous tutorials.
- **Open the page before you link it**, and read there that the lecture or chapter exists and covers the topic. Never write an address from memory.
- The sections and titles are those of `content/todos.md`, in the same order. The build stops when they differ: a new or renamed topic needs its line here too.
- The first link of the file is the main course of the part. The first page of the list shows it.
- A different agent checks each new pick. `python ui/tools/check_links.py` finds dead addresses (GitHub runs it on a pull request that changes the list).

## Read the mapping tree first (every agent, every time)
`content/tree.json` is the one map of the whole site: part > section > pages. Each section holds
its topics (`kind: "topic"`), long reads (`kind: "read"`) and guides (`kind: "guide"`), each with
`id`, `title`, `url`, `source` (the markdown file), and `status` for topics. It also has `order`
(every page in reading order; Previous/Next follow it) and `redirects` (old URL -> new URL).
- **Before you add, move or rename a page, read `content/tree.json`** to find where it belongs and what is there already.
- Do not edit `tree.json` by hand. It is generated by `ui/tools/tree.py` from the sources below.
  To move a long read or a guide, change its line in `content/placement.json`.
  To add a topic, add its row to `content/todos.md`.
- After any change, run `python ui/tools/tree.py content` (it checks that every long read and guide has a
  place and that each place matches exactly one section) and commit the updated `content/tree.json`
  with your change. `ui/tools/build.py` regenerates it too, so the site and the file never disagree.
- The sidebar, knowledge graph, part pages and Previous/Next are all built from this tree.
  There is no separate "book" or "extra" navigation any more.
- If you move a page, add its old URL to `MOVED` in `ui/tools/tree.py` so old links keep working.

## Researching a topic
`PLAN.md` says how agents pick the next topic or missing tab, search the whole internet for one concept and condense it into the four tabs.

## Layout
- `content/todos.md`: every topic (ID, part, section, task, status). Status here drives the site.
- `content/parts/NN.md`: the overview on the home page of part NN, see "The home page of a part".
- `content/pages/NN.md`: the Concept tab of topic ID NN, in `ui/docs/TEMPLATE.md` shape. Only done topics have one. The other tabs are the files beside it, see "The four tabs".
- `content/progress.json`: how far each topic is (written, reviewed, merged, live). `ui/docs/TRACKER.md` is generated from it, see "The tracker".
- `content/map.json`: topic ID -> deep-dive folders in `content/topics/` (the "Go deeper" links).
- `content/topics/<folder>/report.md`: long deep-dive notes. Source material; do not reshape them. Diagrams may be inserted (see ui/docs/TEMPLATE.md, 2 to 6 per note) as long as no existing line changes.
- `content/syllabus/NN.md`: full syllabus outline for part NN (every subtopic).
- `content/experts/NN.md`: the best free course or book for every topic of part NN, see "The experts list".
- `content/book/chNN/MM-slug.md`: long reads (the text of the owner's own "Zero to Hero AI" study book).
  They are part of the curriculum now: each one sits under one curriculum section (see `content/placement.json`)
  and is built to `notes/<slug>.html`. Old `book/...` URLs redirect there. Shape: Idea, Picture (Mermaid), full notes, Recall, Related.
  `_chapter.md` files are kept as source only; they are not published.
- `content/deepdives/<name>/`: guides (first one: vLLM), built to `<name>/...` and placed under a section by `placement.json` (`"guides"`).
- `content/placement.json`: the only hand-edited map. `"reads": {"chNN/MM-slug": "<part number> | <start of section title>"}`,
  `"guides": {"<name>": "<part number> | <start of section title>"}`. The section text must match the start of exactly one section in that part.
- `content/tree.json`: generated, see above.
- Mermaid is bundled in `ui/assets/mermaid.min.js` (MIT); a page loads it only when it has a ```mermaid block.
- Markdown quirks the build fixes for you (`lift_fences`, `list_breaks` in `ui/tools/builder/text.py`): a ``` fence indented under a list item
  is moved to the left edge, a blank line is added before a list that sits right under a line of text, and a nested list
  gets the 4 spaces for each level that Python-Markdown needs. `link_names` makes a bare `https://...` a link and `__init__` code.
  Still, write fences at the left edge and leave a blank line before lists.
- Outside backticks, `2*3 and 4*5` turns into italics and `<NA>` disappears: write `2·3` or use backticks.
- Deep dives are study notes. `study_log()` in `ui/tools/builder/notes.py` leaves the log out of the page: labels (Status, Method, Part), scores,
  "[checked]", "Next targets", headings with nothing below them. "What is still missing" is shown as "Not covered on this page",
  "What to verify next" and "Readings left off the list" as "Not checked for this page". Say there honestly, in full sentences,
  what is weak, not read or not run. An address that ends in "..." gets "(full address not kept)" after it.
- A page that is not in the sidebar needs `nav=` in its call of `page()`: the address there that it belongs to ("you are here").
- `404.html` is built for GitHub Pages and uses `<base>` so its links work at any missing address. Do not add `#` links to it.
- Before pushing, run `make check`. It runs the tests in `ui/tests/`, `python ui/tools/build.py content /tmp/out`, `python ui/tools/check_diagrams.py content`,
  `python ui/tools/check_text.py /tmp/out` (lists, bare addresses, lost signs, working notes),
  `python ui/tools/check_site.py /tmp/out` (links, anchors, page heads, contrast, names, four tabs on every topic and long read, no right sidebar, an overview for every part); all must pass.
  If you have Chrome, also run `python ui/tools/check_width.py /tmp/out`: no page may scroll sideways at 360 px.
- Give each call of `page()` its `url` and `source`: the sitemap, the link preview and the "report a mistake" link come from them.
  The description is taken from the page text (`describe()`); pass `desc` for a page that has no text of its own.
- Script files that the build writes: `data.js` (the sidebar, on every page, so keep it small) and `graph-data.js` (home and graph page).
- The site address is `site` in `ui/tools/tree.py`. Do not write it anywhere else.
- Maths: ```` ```math ```` fences and inline $`x`$ are drawn by KaTeX, bundled in `ui/assets/katex` (MIT); a page loads it only when it has maths.
- `[text](topic:NN)` links to a topic by ID. The build fails on an unknown ID.

## Finishing a topic
`PLAN.md` says which topic or tab is next. A new topic gets all four tabs, Concept first. A topic that is on the site gets the tabs that it misses.
1. **Write.** One agent writes the files of the tabs in `ui/docs/TEMPLATE.md` shape, from primary sources. Drafts and notes are leads to check, never proof.
   If the topic has notes in `content/topics/<NNN-name>/report.md`, correct them too, and add the folder to `content/map.json`.
2. **Review.** A different agent, which did not write them, checks each new or changed tab against `ui/docs/REVIEW.md`. It opens the sources, runs the code and redoes the maths.
   A tab goes back to be fixed until every gate passes. No tab is merged on the writer's word.
3. **Merge.** For a new topic, mark it `✅ Done` in `content/todos.md` and regenerate the tree. For tabs of a topic that is on the site, only their files change.
   Open one pull request for the topic. No agent merges its own lesson: the owner, or a reviewer that the owner chose, merges it when the checks are green.
4. **Live.** After the deploy, open every tab on the live page. For a new topic, record it: `python ui/tools/tracker.py live NN`.

## The tracker
`ui/docs/TRACKER.md` has one tick box for each topic. A tick means that its Concept tab is written, reviewed, merged and seen live.
The other three tabs need no record: their file is there or not (`python ui/tools/tracker.py tabs`).
It is generated. Do not edit it by hand: use `python ui/tools/tracker.py` (run it with no arguments for help), which updates `content/progress.json`.
`content/todos.md` still decides what the site shows; `python ui/tools/tracker.py check` fails if the two disagree.

## The page template
`ui/docs/TEMPLATE.md` is the shape of every tab. It can change over time. When it does:
1. Bring each file in `content/pages/` to the new template. Keep the facts, and check each one again before you keep it.
2. If a part has no content yet, write it from primary sources. Do not make up facts and do not leave a TODO on a live page.
3. Keep the `# title` line exactly as the task name in `content/todos.md`.
4. Run `python ui/tools/check_lessons.py --run` on each file, then the build and the diagram check, then follow "Finishing a topic".

## Diagrams
- Every Concept tab carries several diagrams, the other tabs where a picture helps. Rules, forms and the SVG classes are in `ui/docs/TEMPLATE.md` ("Diagrams").
- Styles live in `ui/assets/diagrams.css` (theme variables only). Never put colors in an SVG.
- Run `python ui/tools/check_diagrams.py content` before you commit; it must report 0 problems.

## Other rules
- Change a topic's status only in `content/todos.md`.
- Do not add PDFs or copied book or paper text, figures or tables. Link to sources instead.
- Do not add private or work-related content.

## Repo deep dives
- Full architecture guides of code repos live in `content/deepdives/<name>/NN-*.md` (first one: vLLM).
- Follow `ui/docs/DEEPDIVE.md` for a new one: one writer agent per subsystem, sections stitched whole (never summarized).
- `ui/tools/build.py` builds them; give each new guide a line under `"guides"` in `content/placement.json`.

## Look and feel (required on every page)
- **Every page uses the Reflect theme and the full-width layout. This is the default; do not opt out.**
  Build every page through `page()` in `ui/tools/builder/layout.py`. Do not hand-write HTML pages or a second page shell.
- Progress is for agents, never on a page: `content/progress.json` and `ui/docs/TRACKER.md`.
- The short names of the parts, on the front page and in the graph, are `TILES` in `ui/tools/builder/data.py`. The graph is `ui/theme/graph.js` on both pages.
- There is no top bar: the sidebar head holds only the name (the logo), the sidebar shows only the part of the open page,
  and the site has no search bar and no theme toggle (it is dark for everyone).
- Full width means: text, code and tables fill all the space to the right of the sidebar. Do not add `max-width` caps on `main`, `article` or text.
- Diagrams are never stretched to fill the column. Hand-drawn SVGs get their size from their viewBox width
  (`size_svgs()` in `ui/tools/builder/layout.py` sets 1.1 x viewBox width, centred, so their text is about body size); they shrink to fit
  but not below 75%, then scroll sideways. Do not put `width` or `style` on an `<svg>` yourself.
- Mermaid diagrams draw at their natural size (`useMaxWidth:false`), shrink to fit down to 75%, and wide ones scroll sideways.
  Check new pages at desktop width (about 1440 px) and phone width (about 400 px) before you push.
- One theme for every page: editorial serif headings (Instrument Serif), mono body text (IBM Plex Mono), warm dark palette, coral rules and labels, orange only for the main button.
- All of it lives in `ui/theme/style.css`. Topic pages, long reads, guides and deep dives all use the same `page()` shell. Do not add page-specific colors; use the CSS variables (`--fg`, `--mut`, `--band`, `--faint`, `--mark`, `--rule`, `--ink`, `--accent`, `--ok`).
  `--rule` is for lines only: as text it is too pale in the light theme, use `--ink`.
- Fonts are bundled in `ui/assets/fonts` with their SIL OFL licenses. Do not hotlink fonts.
- Mermaid diagrams take their colors from `window.BBMERMAID()` in `site.js`.
