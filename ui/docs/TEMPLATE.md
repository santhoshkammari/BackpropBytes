# Lesson template (v4, four tabs)

Every topic and every long read has four tabs. Each tab is one markdown file:

| Tab | Topic file in `content/pages/` | Long read file in `content/book/chNN/` | Prose, about |
|---|---|---|---:|
| Concept | `NN.md` (NN = topic ID from `content/todos.md`) | `MM-slug.md` (the text of the book, it stays as it is) | 1,000 to 2,500 words |
| Technical | `NN.technical.md` | `MM-slug.technical.md` | 1,000 to 2,500 words |
| Hands-on | `NN.hands-on.md` | `MM-slug.hands-on.md` | 600 to 2,000 words |
| Interview | `NN.interview.md` | `MM-slug.interview.md` | 1,200 to 3,000 words |

The goal: a reader who knows only the linked "you need" topics can start at the top of Concept. A reader who finishes all four tabs can
use the idea, build it, defend it in a hard interview, and read the original paper with no help.
A tab is as long as the idea needs and no longer.

- Each file starts with the same `# title` line. The page shows it once, above the tabs.
- **One fact has one home.** The other tabs link to it: `[Concept](#tab-concept)`, `[Technical](#tab-technical)`, `[Hands-on](#tab-hands-on)`, `[Interview](#tab-interview)`.
- Each tab stands on its own: a reader who comes from a link can follow it after Concept, without the other two.
- A tab that is not written has **no file**. Do not add an empty file or a "coming soon". The page says "Not written yet."
- Lessons from before the tabs have Hands-on, In practice, Interview grind and Paper level in the Concept file. They are right as they are.
  The agent that writes the other tabs moves them: see "Move, then add" in [PLAN.md](../../PLAN.md).

`python ui/tools/check_lessons.py FILE` checks the shape of each kind of file. `--run` also runs the code and compares the printed output.

## Concept: understand it

Everything about the idea, in words, numbers and pictures. No code, no exercises, no questions and answers.

```markdown
# <Task title, exactly as in content/todos.md>

## Start here
A hook of 2 to 4 short lines: a small everyday scene, or a thing that breaks. It must carry the idea.
Then one question to guess at, before any explanation.

**You need:** [Topic title](topic:228), [Topic title](topic:187)

**After this lesson you can:** three things, as actions ("compute...", "choose...", "explain why...").

## The core idea
Small numbers that the reader can check by hand. Then the name, the formula, and why it works. One diagram at least.

## <Your own headings, 2 to 7 of them>
The climb. Each part starts from what fails in the part before it, and repairs it.
Together these parts cover every subtopic that the syllabus lists for this topic.
The last one says when to use the idea, when not, and what people use today.

## Remember
5 to 7 lines. Each one is a fact plus what to do with it.

## Sources
Links to primary sources (papers, official docs, source code), each with a few words on what it supports.
```

## Technical: build it

Code and everything technical. The reader knows the idea already, so start at once.

```markdown
# <The same title>

## Build it
The idea from scratch in light code (25 lines or less for each block) that runs as it is, with the real output under it.
Shapes at each step. Then the cost in time and memory, as a formula and as a number. One diagram at least: what flows where.

## In practice
What real systems use today, with numbers and dates: the library call or the source file, and the settings that matter.
What goes wrong, how you notice it, what to do.

## Paper level
The key paper or papers. For each: the main equation in symbols and then in plain words, how it is derived or why it
holds, what the experiments showed (with the real numbers and the setup), what to doubt, and what came after it.
Tell the reader which figure or section to open first.

## Sources
As in Concept, for the claims of this tab.
```

## Hands-on: try it

Simple examples, and a lot of them. Each one shows one thing and takes a few minutes.

```markdown
# <The same title>

## Examples
8 to 15 examples, each under a `### ` heading that says what it shows ("### A rejected word is repaired").
The first ones need only a pencil: three or four small numbers. Then a few lines of code each, with the real output under them.
The last ones are small real cases. One or two lines before each example say what to look at, one line after it says what we saw.

## Your turn
3 to 8 tasks: change one thing, guess first, then open the answer in a closed <details>. From easy to hard.
```

## Interview: defend it

```markdown
# <The same title>

## Interview grind
12 to 20 questions from warm-up to hard, each with a full answer in a closed <details>. At least four are hard.
At least two calculations, one "find the bug", one "what happens if", and two trade-offs. Say what a weak answer misses.
Then a 30-second answer to "explain this topic", to say out loud: **30-second answer.** "..."
```

Your own headings may follow it, for example "Traps" or "What they ask next".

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

- A ```` ```python ```` block must run. Blocks in one file run in order and share variables; another tab does not see them. Use only the standard library, `numpy` and `torch`,
  no downloads, no GPU, under 30 seconds in total. Set a seed.
- A ```` ```text ```` block right after a python block is its exact printed output.
- Code that is only for reading (it needs a server, a key or a big model) uses ```` ```py ````, and the text says that it is a sketch.
- Light code. No long classes, no deep nesting. Comments say the shape or the reason.

## Diagrams (every page: topics, long reads, deep dives)

Diagrams teach faster than words. Every page carries several, each placed right after the text it explains.

Pick the form that fits the idea:
- **Structure / architecture**: boxes and arrows for layers, modules, components.
- **Data flow**: what goes in, each step, what comes out (with shapes, like `(B, T, C)`).
- **Tensor-shape picture**: grids for matrices, how dims line up, broadcast, split or merge.
- **Before / after or compare**: two panels side by side (list vs array, SGD vs Adam).
- **Curve or bar sketch**: a loss curve, a function, a speed-up, with labelled axes.
- **Timeline or sequence**: who sends what to whom, in order.
- **Memory / state**: what sits where (cache blocks, KV pages, pointers).

Concept: 4 to 7, each beside the words it explains. Technical: 1 to 4. Hands-on and Interview: where a picture says it faster than words. Book sections: 4 to 8 (about one for each main idea). Deep-dive sections: 3 to 6.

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
  All four tabs are on one page, so add the tab in the other files: `p20ta` (Technical), `p20ha` (Hands-on), `p20ia` (Interview).
- Labels in plain words. Every number in a diagram must match the page text.
- Mermaid (```mermaid) also works on long reads and deep dives (not on topics); use it for flowcharts
  and sequence diagrams, and keep labels in quotes.
