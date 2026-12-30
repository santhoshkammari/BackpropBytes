# Review checklist for a lesson

The reviewer did not write the page. The reviewer's job is to find what is wrong or missing, not to approve.
Read the page three times: as a **beginner**, as a **hard interviewer**, and as a **reader of the paper**.

A lesson passes only when all ten gates pass. "Mostly" is a fail. Each problem in the report has: the exact words on the page,
what is wrong, the proof (a link opened in this review, or a calculation that was run), and the fix.

1. **Facts.** Open the primary source for every number, date, name, version and claim of "first", "best" or "most used".
   Search results and memory are not proof. List each checked claim with its source. A claim with no source is cut or fixed.
2. **Maths.** Redo every worked example with code. Check every formula: symbols, shapes, signs, and the limits (0, 1, very large).
   Check that the plain-words line under an equation says the same thing as the equation.
3. **Code.** `python ui/tools/check_lessons.py PAGE --run` passes. The code does what the text says. The task answers are run too.
4. **Diagrams.** Render each one and look at it. Numbers, arrows and shapes agree with the text. Nothing is cut off, overlaps, or needs colour to be understood. `check_diagrams.py` passes.
5. **Beginner.** A reader who knows only the "You need" topics can follow every step. Every term is explained where it first appears. No step is skipped.
6. **Coverage.** Every subtopic in the syllabus for this topic is taught. List them one by one with the heading that teaches each.
7. **Interviewer.** Write five hard follow-up questions that the page does not list. The page must hold the answer to each. Check that every given answer is right and complete, and would impress a senior interviewer.
8. **Paper reader.** After the page, can you open the paper and follow its main equation, its main result and its limits? Does the page say what is disputed or out of date? Is the state of the field right as of today?
9. **Language.** Whole, simple sentences. No filler, no repeats, no hype, no dropped small words. The hook is short and carries the idea. It does not bore and does not talk down.
10. **Clean.** Own words and own diagrams, nothing copied from a source. Links go to the thing they name. Links to other lessons are right, and the page does not teach again what a neighbour lesson owns. Nothing private or work-related.

If the topic has deep-dive notes (`content/topics/.../report.md`), gates 1, 2 and 10 apply to them as well.

Verdict: `PASS`, or `FIX` with the list. After a fix, a reviewer checks the fixes **and** reads the whole page again, because fixes break things.
