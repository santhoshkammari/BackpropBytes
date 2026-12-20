# Contributing to BackpropBytes

Thanks for helping. The most common jobs are fixing a fact, reporting a broken page and asking for a new topic.

## Fix a fact

1. Find the page on the site, then find its source in `content/tree.json` (each entry has a `url` and a `source`).
   - Short topic page: `content/pages/NN.md`
   - Deep-dive notes: `content/topics/<folder>/report.md`
   - Long read: `content/book/chNN/MM-slug.md`
   - Guide: `content/deepdives/<name>/NN-*.md`
2. Edit the markdown. Keep a topic page in the shape of `TEMPLATE.md`.
3. Run the checks (below), commit and open a pull request.

Not comfortable editing? Open an issue with the **Wrong fact** template and say what is wrong, where, and what the correct version is.

## Add a topic

1. Read `content/tree.json` to see which part and section the topic belongs to and what is already there.
2. Add a row to `content/todos.md` (ID, part, section, task, status) with the next free ID.
3. Write the deep-dive notes in `content/topics/<NNN-name>/report.md`.
4. Add that folder to the topic's list in `content/map.json`.
5. Write `content/pages/NN.md` from those notes, in `TEMPLATE.md` shape.
6. Mark the topic `✅ Done` in `content/todos.md`.
7. Run `python tools/tree.py content` so `content/tree.json` is regenerated, then the checks below.

Have an idea but no notes yet? Open an issue with the **Topic request** template.

## Report a broken page

Open an issue with the **Broken page** template: the page URL, what you expected, what you got, and your browser if it looks browser-specific.

## Run the build

```sh
pip install markdown
python tools/tree.py content          # regenerate content/tree.json and check placement
python tools/build.py content _site   # build the whole site
python tools/check_diagrams.py content  # check the SVG diagrams: must report 0 problems
python -m http.server -d _site 8000   # preview at http://localhost:8000/
```

All three checks must pass before you open a pull request.

## Style

- Small commits: one page, one topic or one fix each.
- No AI attribution in commits, pull requests or code (no `Co-Authored-By`, no "Generated with" lines).
- Link to sources instead of pasting book or paper text, and do not add PDFs.
- Do not add private or work-related content.
- Diagrams follow the rules in `TEMPLATE.md`; styles live in `assets/diagrams.css` (theme variables only, no colors in the SVG).

## Pull requests

Branch, push, and open a pull request against `main`. Say which page(s) you changed and why. Every push to `main` rebuilds and deploys the site (`.github/workflows/pages.yml`), so a merged pull request goes live in about a minute.

See `AGENTS.md` for the full rules on the mapping tree, placement and page layout.
