# BackpropBytes

AI from zero to hero, one topic at a time: 12 parts, from Python internals to MLOps.

## Update the site
1. Add or edit `content/topics/<NNN-topic>/report.md` (first `# ` line is the title, `**Part:**` line picks the part).
2. Change a topic's status in `content/todos.md`.
3. Push to `main`. GitHub Actions rebuilds and redeploys the site.

Local preview: `pip install markdown && python tools/build.py content _site`
