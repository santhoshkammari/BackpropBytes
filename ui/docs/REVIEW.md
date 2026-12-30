# Review checklist for a tab

Each new or changed tab of a topic is reviewed. The reviewer did not write it. The reviewer's job is to find what is wrong or missing, not to approve.
Read all four tabs of the page once. Then read the new ones three times: as a **beginner**, as a **hard interviewer**, and as a **reader of the paper**.

A tab passes only when all its gates pass: 1 to 4 and 9 to 11 hold for every tab, 5 and 6 for Concept, 5 for Hands-on, 7 for Interview, 8 for Technical.
A lesson from before the tabs, with all sections in the Concept file, must pass all of them. "Mostly" is a fail. Each problem in the report has: the exact words on the page,
what is wrong, the proof (a link opened in this review, or a calculation that was run), and the fix.

1. **Facts.** Open the primary source for every number, date, name, version and claim of "first", "best" or "most used".
   Search results and memory are not proof. List each checked claim with its source. A claim with no source is cut or fixed.
2. **Maths.** Redo every worked example with code. Check every formula: symbols, shapes, signs, and the limits (0, 1, very large).
   Check that the plain-words line under an equation says the same thing as the equation.
3. **Code.** `python ui/tools/check_lessons.py PAGE --run` passes. The code does what the text says. The task answers are run too.
4. **Diagrams.** Render each one and look at it. Numbers, arrows and shapes agree with the text. Nothing is cut off, overlaps, or needs colour to be understood. `check_diagrams.py` passes.
5. **Beginner.** A reader who knows only the "You need" topics (and, for Hands-on, the Concept tab) can follow every step. Every term is explained where it first appears. No step is skipped.
6. **Coverage.** Every subtopic in the syllabus for this topic is taught. List them one by one with the heading that teaches each.
7. **Interviewer.** Write five hard follow-up questions that the tab does not list. The four tabs together must hold the answer to each. Check that every given answer is right and complete, and would impress a senior interviewer.
8. **Paper reader.** After Concept and Technical, can you open the paper and follow its main equation, its main result and its limits? Does the page say what is disputed or out of date? Is the state of the field right as of today?
9. **Language.** Whole, simple sentences. No filler, no repeats, no hype, no dropped small words. The hook is short and carries the idea. It does not bore and does not talk down.
10. **Clean.** Own words and own diagrams, nothing copied from a source. Links go to the thing they name. Links to other lessons are right, and the page does not teach again what a neighbour lesson owns. Nothing private or work-related.
11. **In the right tab.** The text is what `TEMPLATE.md` wants in this tab, and no tab teaches again what another tab teaches.
   If sections moved out of the Concept file, compare with the version before: every example, question, number, figure and link is still in one of the four files. Concept still reads well without them.

If the topic has deep-dive notes (`content/topics/.../report.md`), gates 1, 2 and 10 apply to them as well.

Verdict: `PASS`, or `FIX` with the list. After a fix, a reviewer checks the fixes **and** reads the whole page again, because fixes break things.
