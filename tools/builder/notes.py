"""Deep-dive notes: take the author's working log out of the text before it becomes a page.

A deep dive is the author's own study note. The text is for the reader, the log around it is not: study_log() takes
the log out when the page is built, and the note in content/ stays as it is. Honest limits stay, in plain words.
"""
import re

LOG_LABEL = re.compile(r"^(?:- )?\*\*(?:Status|Started|Finished|Method|Part|Topic|Date|Written|Notes|Notes dir|Language|Sources read deeply)\b"
                       r"[^*\n]*:\*\*.*\n(?:(?!\s*$|\*\*|- |#|<).+\n)*", re.M)
LOG_SECTION = re.compile(r"(?:next targets|goldmines found|subtopic coverage(?: matrix)?|coverage (?:check|matrix)|not found(?= \(dead links))(?: \([^()]*\))?|"
                         r"next iteration if needed|(?:\d+\. )?next|direction for next session|final state|goal|.*notes index", re.I)  # the whole heading
LOG_RENAME = [  # what a heading says to a reader; every rule that fits is used, in this order
    (r"(.*?) *\([^()]*(?:\bnotes?\b|one-per-source|verified claims|deep-read)[^()]*\)", r"\1"),
    (r"What is (still )?missing|What's Out of Scope \(gaps\)|Gaps / Unresolved|Gaps \(unexplored\)", "Not covered on this page"),
    (r"What to (verify|double check) next\b.*|Readings left off the list\b.*|Blocked / unresolved", "Not checked for this page"),
    (r"Research log( — sources)?|Sources found this session.*", "Sources"),
    (r"Completed sources|Sources collected", "What was read"),
    (r"Relationship to the lane", "How it fits with the pages around it")]
LOG_TEXT = [
    (r"<!--.*?-->", ""),
    (r"^(\*\*URL:\*\*) *(?:https://\.\.\.\S*)? *(?:\(search-verified\))?[ \t]*(?=\(|$)", r"\1 not kept "),  # never filled in
    (r"^\*\*URL:\*\*.*", lambda m: re.sub(r"(https?://\S*(?:\.\.\.|…)\S*)( \(search-verified\))?", r"\1 (full address not kept)", m.group(0))),
    (r"[ \t]*(\[(checked|√ read)\]|\(search-verified\))", ""), (r", search-verified\)", ")"),
    (r"\**Goldmine score:? [\d.]+/10\.?\**[ \t]*", ""),
    (r"\*\*WEAK:\*\*", "**Weak point of this source:**"),
    (r" — `topics/[^`\n]*/notes/[^`\n]*`", ""),
    (r"\bThis leaf\b", "This page"), (r"\bleaf (?=\(?1\d\d\b)", "page "),
    (r"[ \t]*\bThis report (grew|grows|accumulates)\b[^.\n]*\.", ""),
    # in "Not covered on this page": which note comes next, and who would do the work
    (r"^- (The next (SQL )?(item|group|node)\b|The \w+ group is next\b).*$", ""),
    (r"[ \t]*(\((lab\b|next lane|cross-reference, not)[^()\n]*(\([^()\n]*\)[^()\n]*)*\)|(,| —| —[^—\n]* is) lab work(, not report text)?)(?=[.\s]|$)", ""),
    (r"^- *$\n?", "")]


def study_log(text):
    figure = {}  # drawings hold SVG text: keep them out of the way

    def away(m):
        figure[len(figure)] = m.group(0)
        return "<figure %d>" % (len(figure) - 1)
    text = re.sub(r"<figure.*?</figure>|^(```|~~~).*?^\1", away, text, flags=re.S | re.M)
    head, sep, rest = text.partition("\n## ")
    text = LOG_LABEL.sub("", head) + sep + rest
    for a, b in LOG_TEXT:
        text = re.sub(a, b, text, flags=re.S | re.M | re.I if a.startswith("<") else re.M | re.I)
    # The page in pieces: [heading level, heading, text below it]
    bits = re.split(r"^(#{1,6}) +(.+)$", text, flags=re.M)
    secs = [[len(h), t.strip(), b] for h, t, b in zip(bits[1::3], bits[2::3], bits[3::3])]
    keep, hide = [], 0  # hide: level of the section that is left out
    for n, t, b in secs:
        hide = 0 if n <= hide else hide
        if n > 1 and not hide and LOG_SECTION.fullmatch(t):
            hide = n
        if hide:  # a drawing in it is still worth showing
            b = "\n".join(re.findall(r"<figure \d+>", b))
            if b and keep:
                keep[-1][2] += "\n" + b + "\n"
            continue
        for a, new in LOG_RENAME:
            t = re.sub(r"^(?:%s)$" % a, new, t)
        keep.append([n, t, b])
    for i in range(len(keep) - 1, 0, -1):  # from the end: a heading with nothing below it goes
        n, t, b = keep[i]
        if not re.sub(r"^---+$", "", b, flags=re.M).strip() and (i + 1 == len(keep) or keep[i + 1][0] <= n):
            del keep[i]
    text = bits[0] + "".join("%s %s\n%s" % ("#" * n, t, b if b.startswith("\n") else "\n" + b) for n, t, b in keep)
    text = re.sub(r"(^---+$\s*)+(?=^---+$|^#|\Z)", "", text, flags=re.M)  # a line above a heading or at the end
    return re.sub(r"<figure (\d+)>", lambda m: figure[int(m.group(1))], text)
