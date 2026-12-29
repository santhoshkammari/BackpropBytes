# Task lists for agents

| File | Tasks | Ids |
|---|---:|---|
| `agent_tasks.json` | 704 | 1 to 704 |
| `agent_tasks_v2.json` | 111 | 1001 to 1111, built around pretrain-index |

One task is one branch `task-<id>` and one pull request. The open pull request is the claim. The `_about` line in each file has the rules.
Before you take a task, look for its pull request: most tasks of the first list already have one.

These lists were written before the repository was reorganized, and their text is unchanged. Where a task names an old place, use the new one:

| A task says | It is now in |
|---|---|
| `TEMPLATE.md`, `REVIEW.md`, `DEEPDIVE.md`, `TRACKER.md` | `docs/` |
| `page()` in `tools/build.py` | `tools/builder/layout.py` |
| something about CSS or browser scripts in `tools/build.py` | `theme/` |
| any other function in `tools/build.py` | `tools/builder/` |

The commands did not change: `python tools/build.py content OUT` and every `tools/check_*` still work.

## Bring in an older pull request

Git follows a moved file by itself, so most branches merge as before:

```
git fetch origin
git switch -c finish-task-K origin/task-K
git merge origin/main
python tools/tree.py content
make check
```

- **Conflict in `content/todos.md` or `content/map.json`:** keep the lines of both sides.
- **Conflict in `content/tree.json`:** take any side, then run `python tools/tree.py content`. It writes the file again.
- **Conflict in `tools/build.py`:** keep the version of `main`, and make the same change by hand in `tools/builder/` or `theme/`.
