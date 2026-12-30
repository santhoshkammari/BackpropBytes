# Lesson template (v3, full depth)

Every topic page `content/pages/NN.md` (NN = topic ID from `content/todos.md`) is a **lesson** in this shape.
The goal: a reader who knows only the linked "you need" topics can start at the top, and a reader who finishes can
use the idea, defend it in a hard interview, and read the original paper with no help.

The old "one phone screen" rule is gone. A lesson is as long as the idea needs and no longer:
usually 2,200 to 4,000 words of prose (code, diagrams and tables not counted), and up to 4,500 for a topic that covers a whole lineage.
The interview and paper parts take about a third of it, so a reader who only wants the idea can stop before them.

`python ui/tools/check_lessons.py content/pages/NN.md` checks the shape. `--run` also runs the code and compares the printed output.

## The shape

```markdown
# <Task title, exactly as in content/todos.md>

## Start here
A hook of 2 to 4 short lines: a small everyday scene, or a thing that breaks. It must carry the idea.
Then one question to guess at, before any explanation.

**You need:** [Topic title](topic:228), [Topic title](topic:187)

**After this lesson you can:** three things, as actions ("compute...", "choose...", "explain why...").

## The core idea
Small numbers that the reader can check by hand. Then the name, the formula, and why it works. One diagram at least.

## <Your own headings, 2 to 6 of them>
The climb. Each part starts from what fails in the part before it, and repairs it.
Together these parts cover every subtopic that the syllabus lists for this topic.

## Hands-on
Light code (25 lines or less for each block) that runs as it is, with the real output under it.
Then 2 or 3 tasks: change one thing, guess first, then open the answer.

## In practice
What real systems use today, with numbers and dates. What goes wrong, how you notice it, what to do. A rule for choosing.

## Interview grind
8 to 10 questions from warm-up to hard, each with a full answer in a closed <details>.
At least one calculation, one "find the bug" or "what happens if", and one trade-off.
Then a 30-second spoken answer to "explain this topic".

## Paper level
The key paper or papers. For each: the main equation in symbols and then in plain words, how it is derived or why it
holds, what the experiments showed (with the real numbers and the setup), what to doubt, and what came after it.
Tell the reader which figure or section to open first.

## Remember
5 to 7 lines. Each one is a fact plus what to do with it.

## Sources
Links to primary sources (papers, official docs, source code), each with a few words on what it supports.
```

Notes:
- A question looks like this. Put a blank line after `</summary>` and before `</details>`. Plain text only inside `<summary>`.

```markdown
<details><summary>Medium: Why do we divide by the square root of d_k?</summary>

The answer, in full sentences.

</details>
```

- Topic title links use `topic:NN`. The build turns it into the lesson, or into its place on the part page while it is not written.
- Sections named in `FOLD_SECTIONS` (in `ui/tools/builder/text.py`) start closed on the site. It is empty now: everything is open.
- Everything a syllabus line names must be taught, not only named. If a subtopic belongs to a neighbour lesson, say it in one line and link to it.

## How to write

- **Easy words, whole sentences.** Follow Simplified Technical English: one idea in a sentence, 20 words or less for most
  sentences, active voice, present tense. Keep "the", "a" and "is". Never drop small words to save space.
- **Show the thing, then name it.** The reader meets the problem and the small numbers before the term. Explain each new term once, in the sentence where it first appears. Then use the same word every time.
- **Not wordy and not thin.** Every sentence teaches something new. No "in this lesson we will", no repeated summary, no praise of the topic. But never skip the step that a beginner needs.
- **The story is small.** Two to four lines at the start. It can return in one line later. It never replaces the numbers.
- **Depth is the point.** Give the reason behind every rule: where the formula comes from, what assumption it needs, when it fails.
- **Say how sure you are.** A number has a source or a calculation. A claim that can age has a date ("as of December 2026"). If experts disagree, say who says what.
- **Links.** Cite where the claim is made: ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)). Never copy text, figures or tables from a source. Write it in your own words and draw your own diagram.

## Maths

- Block: a fence with the language `math`. Inline: a dollar sign, a code span and a dollar sign, like $`d_k`$. Both hold LaTeX and are drawn by KaTeX.
- Under each block equation, say it in plain words and say what every symbol is, with its shape.
- Do not use a `|` character in maths inside a table (use `\mid` or `\lvert`).
- In diagrams use Unicode (√, Σ, ₖ, →), not LaTeX.

## Code

- A ```` ```python ```` block must run. Blocks on one page run in order and share variables. Use only the standard library, `numpy` and `torch`,
  no downloads, no GPU, under 30 seconds in total. Set a seed.
- A ```` ```text ```` block right after a python block is its exact printed output.
- Code that is only for reading (it needs a server, a key or a big model) uses ```` ```py ````, and the text says that it is a sketch.
- Light code. No long classes, no deep nesting. Comments say the shape or the reason.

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

Lessons (`content/pages/`): 4 to 7, each beside the words it explains. Book sections: 4 to 8 (about one for each main idea). Deep-dive sections: 3 to 6.

How to draw (inline SVG, checked by `python ui/tools/check_diagrams.py content`):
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
- No colors in the SVG. Use the classes in `ui/assets/diagrams.css` so the site theme and dark mode apply:
  boxes `bx` (plain) `bxa` (accent) `bxo` (good) `bxw` (warning); fills `fa fo fw fm fb`;
  lines `ln la lo lw gr` (+ `dash`); arrow heads `ah aha aho ahw`;
  text classes `s` (small) `l` (large) `h` (heading) `m` (muted) `ac ok wa` (colors) `mono`.
- Readable on a phone: viewBox width 360 to 520 (never over 600), text 12 px or more, short labels.
  Prefer tall layouts to wide ones.
- Ids (markers, gradients) must be unique on the page: prefix them, for example `p20a`, `ch07s3d2a`.
- Labels in plain words. Every number in a diagram must match the page text.
- Mermaid (```mermaid) also works on book and deep-dive pages (not lessons); use it for flowcharts
  and sequence diagrams, and keep labels in quotes.
