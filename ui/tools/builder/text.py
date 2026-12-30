"""Markdown to HTML. The first functions repair what Python-Markdown reads differently from GitHub."""
import html, re, sys

import markdown
from markdown.extensions.toc import slugify, unique


def lift_fences(text):
    # Python-Markdown only sees ``` fences at the left edge, so a fence indented under a list item
    # came out as plain text. Move each indented fence block (and its lines) to the left edge.
    out, ind, top, after = [], None, False, False
    for ln in text.split("\n"):
        m = re.match(r"^( +)(```|~~~)", ln)
        if after:  # the rest of that list item follows the code as a plain paragraph
            if ln.strip() and ln[:1] == " " and not m:
                out.append(ln.strip())
                continue
            after = False
            if ln.strip():
                out.append("")
        if ind is None and not top and m:
            ind = len(m.group(1))
            out += ["", ln[ind:]]
            continue
        if ind is not None:
            out.append(ln[ind:] if ln[:ind].strip() == "" else ln.lstrip())
            if re.match(r"^ *(```|~~~)\s*$", ln):
                ind, after = None, True
                out.append("")
            continue
        if re.match(r"^(```|~~~)", ln):
            top = not top
        out.append(ln)
    return "\n".join(out)


LIST_ITEM = re.compile(r"^( *)([-*+]|\d+[.)]) +\S")


def list_breaks(text):
    """Python-Markdown needs a blank line before a list and 4 spaces for each level of a nested list. The notes often put
    "Inputs:" and the list right under it, and indent by 2 or 3 spaces: such a list came out as one run-on paragraph, or
    lost its levels. Add the blank line and set the indents. Code, drawings and lines without a list stay as they are."""
    # stack: (indent of the list item, is it numbered). own: the last line belongs to a second paragraph of an item.
    out, stack, fence, figure, blank, own = [], [], False, False, True, False
    for ln in text.split("\n"):
        if re.match(r"^ *(```|~~~)", ln):
            fence, stack, own = not fence, [], False
        elif fence or figure or not ln.strip():
            figure = figure and "</figure>" not in ln
        else:
            n, m = len(ln) - len(ln.lstrip(" ")), LIST_ITEM.match(ln)
            if m and (stack or n < 4):
                num = m.group(2)[0].isdigit()
                while stack and n < stack[-1][0]:
                    stack.pop()
                if not stack:  # a new list
                    split = not blank and out[-1][:1] not in " \t|<#>"
                elif n < stack[-1][0] + 2:  # the next item of the same list (one space more is a slip)
                    split = stack.pop()[1] != num or own  # bullets after numbers are a list of their own
                else:
                    split = own
                if split and not blank:
                    out.append("")
                stack.append((n, num))
                own = False
                ln = "    " * (len(stack) - 1) + ln[n:]
            elif stack and n:  # more text of an item
                while len(stack) > 1 and n <= stack[-1][0]:  # it belongs to the item above the nested list
                    stack.pop()
                    if not blank:
                        out.append("")
                        blank = True
                if blank:
                    own = True
                if own:  # a paragraph of its own must stand 4 spaces in, code in a list 4 more
                    ln = "    " * len(stack) + " " * (4 if n >= stack[-1][0] + 6 else 0) + ln[n:]
                elif len(stack) > 1:
                    ln = "    " * (len(stack) - 1) + "  " + ln[n:]
            elif blank or own or ln[0] in "#|<>":
                stack, own = [], False
            figure = ln.startswith("<figure") and "</figure>" not in ln
        blank = not ln.strip()
        out.append(ln)
    return "\n".join(out)


# What link_names() looks at: code, links and HTML (left alone), a bare address, a bare __name__.
WORDS = re.compile(r"""(?P<skip>(?P<q>`+)(?!`).+?(?<!`)(?P=q)(?!`)
    | !?\[(?:[^\[\]`]|`[^`]*`|\[[^\[\]]*\])*\]\((?:[^()\n]|\([^()\n]*\))*\)
    | <(?P<t>a|summary)\b.*?</(?P=t)> | <[^<>\n]*> )
  | (?P<url>https?://\w[\w.-]*\.[a-z]{2,}(?=[:/?#]|\b)[^\s<>"`|\\\]…—“”]*)
  | (?<![\w\\])(?P<name>__[a-zA-Z]\w*?__)(?!\w)""", re.S | re.X)


def link_names(text):
    """Python-Markdown leaves a bare https:// address as plain text and makes __init__ a bold "init".
    Write the first as <https://...>, which is a link, and the second as code."""
    def fix(m):
        if m.group("skip"):
            return m.group(0)
        if m.group("name"):
            return "`%s`" % m.group("name")
        u = m.group("url")
        if "..." in u or m.string[m.end():m.end() + 1] == "…" or "://example.com" in u:
            return u  # not a whole address
        end = u.rstrip(".,;:!?'*_)")
        while end.count("(") > end.count(")") and u[len(end):len(end) + 1] == ")":
            end += ")"  # .../wiki/Kernel_(statistics)
        return "<%s>%s" % (end, u[len(end):])
    # Fences (always at the left edge here: see lift_fences) and drawings stay as they are.
    bits = re.split(r"(^(?:```|~~~).*?^(?:```|~~~)[ ]*$|^<figure.*?</figure>)", text, flags=re.S | re.M)
    for i in range(0, len(bits), 2):
        bits[i] = "".join(WORDS.sub(fix, b) for b in re.split(r"(\n\s*\n)", bits[i]))
    return "".join(bits)


# Lesson sections that start closed (the reader taps to open them). Use the exact "## " titles from ui/docs/TEMPLATE.md,
# for example {"Interview grind", "Paper level"}. Empty = every section is open.
FOLD_SECTIONS = set()


def fold_sections(h):
    if not FOLD_SECTIONS:
        return h
    bits = re.split(r"(?=<h2 )", h)
    for i, b in enumerate(bits):
        m = re.match(r"<h2 [^>]*>(.*?)</h2>", b, re.S)
        if m and html.unescape(re.sub(r"<[^>]+>", "", m.group(1))) in FOLD_SECTIONS:
            bits[i] = m.group(0) + "<details class='sect'><summary>Open this section</summary>" + b[m.end():] + "</details>"
    return "".join(bits)


def topic_href(site, m):
    # [text](topic:228) -> the page of topic 228, or its row on the part page while it is not written yet.
    # Only used on pages one folder deep (learn/, notes/, topics/).
    t = site.by_id.get(int(m.group(1)))
    if not t:
        sys.exit("link to unknown topic:%s" % m.group(1))
    return 'href="../%s"' % (t["url"] or "%s#t%d" % (site.part_url[t["part"]], t["id"]))


def md_html(site, text, taken=()):
    """Markdown -> HTML, with the clean-up above, maths, topic links and Mermaid drawings. taken: ids that the page has already."""
    taken = set(taken)
    text = link_names(list_breaks(lift_fences(text))).replace("<details>", '<details markdown="1">')
    h = markdown.markdown(text, extensions=["fenced_code", "tables", "sane_lists", "md_in_html", "toc"],
                          extension_configs={"toc": {"permalink": False, "slugify": lambda s, sep: unique(slugify(s, sep), taken)}})
    # Math (drawn in the browser by assets/katex): a ```math fence is a block, $`x`$ is inline.
    # Both sit in code, so markdown leaves _ * and \\ alone. GitHub shows the same syntax.
    h = re.sub(r'<pre><code class="language-math">(.*?)</code></pre>', r'<div class="math">\1</div>', h, flags=re.S)
    h = re.sub(r'\$<code>(.*?)</code>\$', r'<span class="math">\1</span>', h, flags=re.S)
    h = re.sub(r'href="topic:(\d+)"', lambda m: topic_href(site, m), h)
    # ```mermaid fences -> <pre class="mermaid"> (drawn in the browser by assets/mermaid.min.js)
    return re.sub(r'<pre><code class="language-mermaid">(.*?)</code></pre>', r'<pre class="mermaid">\1</pre>', h, flags=re.S)
