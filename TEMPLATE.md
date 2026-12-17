# Topic page template (v1, basic)

Every short topic page `content/pages/NN.md` (NN = topic ID from `content/todos.md`) follows this shape.
The long notes in `content/topics/` are deep dives; they are not in this shape and stay as they are.
This file can change. When it does, agents update the topic pages (see AGENTS.md).

```markdown
# <Task title, exactly as in content/todos.md>

## Idea
One line: what it is and why it matters.

## Picture
One diagram (ASCII or Mermaid) that shows how it works.

## Code
A small code snippet (under 15 lines) with only the core.

## Recall
1. Question one?
2. Question two?
3. Question three?

<details><summary>Answers</summary>

1. Answer one.
2. Answer two.
3. Answer three.

</details>

## Key facts
- 3 to 6 bullets: the most useful facts, numbers or gotchas.
```

The site adds the part, section, "Go deeper" links (from `content/map.json`) and previous/next links by itself.

Keep each page short enough to read on one phone screen.
