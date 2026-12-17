# Rules for agents working on BackpropBytes

## What this repo is
A GitHub Pages site. Source is markdown in `content/`. `tools/build.py` turns it into HTML.
Every push to `main` rebuilds and redeploys the site (`.github/workflows/pages.yml`).

## The page template
`TEMPLATE.md` is the shape of every topic page. It will change over time.

When `TEMPLATE.md` changes:
1. Rewrite each `content/topics/*/report.md` (and `report/README.md`) to match the new template.
2. Keep the content: move facts, examples, code and sources into the new sections. Do not drop facts.
3. If a section has no content yet, leave a short `TODO` line under it. Do not make up facts.
4. Keep the `# title` line and the `**Part:**` line. The build uses them.
5. Run `python tools/build.py content _site` and check it builds with no errors.
6. Commit with a message that names the template version, then push to `main`.

## Other rules
- Change a topic's status only in `content/todos.md`.
- Do not add PDFs or copied book or paper text. Link to sources instead.
- Do not add private or work-related content.
