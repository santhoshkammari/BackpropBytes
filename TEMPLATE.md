# Topic page template (v2, diagrams)

Every short topic page `content/pages/NN.md` (NN = topic ID from `content/todos.md`) follows this shape.
The long notes in `content/topics/` are deep dives; they are not in this shape and stay as they are.
This file can change. When it does, agents update the topic pages (see AGENTS.md).

```markdown
# <Task title, exactly as in content/todos.md>

## Idea
One line: what it is and why it matters.

## Picture
2 to 4 hand-drawn SVG diagrams (see "Diagrams" below) that show how it works:
the structure, the data flow, and the tensor shapes or numbers.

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

## Diagrams (every page: topic pages, book sections, deep dives)

Diagrams teach faster than words. Every page carries several, each placed right after the text it explains.

Pick the form that fits the idea:
- **Structure / architecture**: boxes and arrows for layers, modules, components.
- **Data flow**: what goes in, each step, what comes out (with shapes, like `(B, T, C)`).
- **Tensor-shape picture**: grids for matrices, how dims line up, broadcast, split or merge.
- **Before / after or compare**: two panels side by side (list vs array, SGD vs Adam).
- **Curve or bar sketch**: a loss curve, a function, a speed-up, with labelled axes.
- **Timeline or sequence**: who sends what to whom, in order.
- **Memory / state**: what sits where (cache blocks, KV pages, pointers).

Topic pages: 2 to 4. Book sections: 4 to 8 (about one for each main idea). Deep-dive sections: 3 to 6.

How to draw (inline SVG, checked by `python tools/check_diagrams.py content`):
```html
<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="What the picture shows, in one sentence.">
<defs><marker id="p20a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="120" height="40" rx="6"/><text x="80" y="45" text-anchor="middle">Input</text>
<path class="ln" d="M140,40 H220" marker-end="url(#p20a)"/>
</svg>
<figcaption>One plain sentence: what to see in this picture.</figcaption>
</figure>
```
- The block starts at the start of a line, with a blank line before and after, and **no blank line inside**.
- No colors in the SVG. Use the classes in `assets/diagrams.css` so the site theme and dark mode apply:
  boxes `bx` (plain) `bxa` (accent) `bxo` (good) `bxw` (warning); fills `fa fo fw fm fb`;
  lines `ln la lo lw gr` (+ `dash`); arrow heads `ah aha aho ahw`;
  text classes `s` (small) `l` (large) `h` (heading) `m` (muted) `ac ok wa` (colors) `mono`.
- Readable on a phone: viewBox width 360 to 520 (never over 600), text 12 px or more, short labels.
  Prefer tall layouts to wide ones.
- Ids (markers, gradients) must be unique on the page: prefix them, for example `p20a`, `ch07s3d2a`.
- Labels in plain words. Every number in a diagram must match the page text.
- Mermaid (```mermaid) also works on book and deep-dive pages (not topic pages); use it for flowcharts
  and sequence diagrams, and keep labels in quotes.
