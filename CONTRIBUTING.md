# How to help

**You found a mistake.** Every page of the site ends with "report a mistake on this page". It opens an issue with the page filled in.

**You want to fix it yourself.**
1. Find the file: the same link names the source file of the page, for example `content/pages/220.md`.
2. Change it on a branch. Add a link to a primary source for each fact that you change.
3. Run `make setup` once, then `make check`.
4. Open a pull request that says what was wrong and how you know.

**You want to write a lesson.** Take a topic without a tick from [docs/TRACKER.md](docs/TRACKER.md). Follow [docs/TEMPLATE.md](docs/TEMPLATE.md).
Somebody else reviews it with [docs/REVIEW.md](docs/REVIEW.md) before it is merged.

**You want to change the site itself.** The look is in `theme/`. The build code is in `tools/builder/`, one file for each job, with tests in `tests/`.

**You run agents.** They read [AGENTS.md](AGENTS.md) first, then [PLAN.md](PLAN.md).

Two rules for everybody: write in your own words (no copied text, figures or tables), and keep private or work-related content out.
