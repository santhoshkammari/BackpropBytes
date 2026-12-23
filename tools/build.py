"""Build the BackpropBytes static site.

Usage: python tools/build.py content OUT_DIR

Inputs (all under content/):
  todos.md           every topic: | ID | Part | Section | Task | Status |
  pages/NN.md        the lesson for topic ID NN, in TEMPLATE.md shape
  map.json           topic ID -> list of deep-dive folders in topics/
  topics/<folder>/   long deep-dive notes (report.md or report/README.md)
  syllabus/NN.md     full syllabus outline for part NN
  book/chNN/*.md     long reads, shown under their curriculum section as notes/<slug>.html
  deepdives/<name>/  guides (e.g. vLLM), shown under their section as <name>/...
  placement.json     which section each long read and guide belongs to
The map of every page (parts > sections > topics, long reads, guides; reading order; redirects)
comes from tools/tree.py and is written to content/tree.json and to the site as tree.json.
"""
import html, json, os, re, sys, unicodedata
import markdown
import time
from urllib.parse import quote, urlencode
# Version tag added to our CSS/JS links so browsers fetch new files after each deploy.
V = (os.environ.get('GITHUB_SHA') or str(int(time.time())))[:10]

SRC, OUT = sys.argv[1], sys.argv[2]
esc = html.escape


def slug(s):
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower() or "x"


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


# Lesson sections that start closed (the reader taps to open them). Use the exact "## " titles from TEMPLATE.md,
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


def topic_href(m):
    # [text](topic:228) -> the page of topic 228, or its row on the part page while it is not written yet.
    # Only used on pages one folder deep (learn/, notes/, topics/).
    t = by_id.get(int(m.group(1)))
    if not t:
        sys.exit("link to unknown topic:%s" % m.group(1))
    return 'href="../%s"' % (t["url"] or "%s#t%d" % (part_url[t["part"]], t["id"]))


def md_html(text):
    text = link_names(list_breaks(lift_fences(text))).replace("<details>", '<details markdown="1">')
    h = markdown.markdown(text, extensions=["fenced_code", "tables", "sane_lists", "md_in_html", "toc"],
                          extension_configs={"toc": {"permalink": False}})
    # Math (drawn in the browser by assets/katex): a ```math fence is a block, $`x`$ is inline.
    # Both sit in code, so markdown leaves _ * and \\ alone. GitHub shows the same syntax.
    h = re.sub(r'<pre><code class="language-math">(.*?)</code></pre>', r'<div class="math">\1</div>', h, flags=re.S)
    h = re.sub(r'\$<code>(.*?)</code>\$', r'<span class="math">\1</span>', h, flags=re.S)
    h = re.sub(r'href="topic:(\d+)"', topic_href, h)
    # ```mermaid fences -> <pre class="mermaid"> (drawn in the browser by assets/mermaid.min.js)
    return re.sub(r'<pre><code class="language-mermaid">(.*?)</code></pre>', r'<pre class="mermaid">\1</pre>', h, flags=re.S)


MERMAID = ('<script src="{up}assets/mermaid.min.js"></script><script>(function(){{if(!window.mermaid)return;'
           "var c=window.BBMERMAID?window.BBMERMAID():{{securityLevel:'strict'}};c.startOnLoad=false;mermaid.initialize(c);"
           "mermaid.run({{querySelector:'pre.mermaid'}}).then(bbNameMermaid).then(bbFitMermaid);addEventListener('resize',bbFitMermaid)}})();"
           # a screen reader hears "Diagram: " and the heading above it
           "function bbNameMermaid(){{var hs=[].slice.call(document.querySelectorAll('main h1,main h2,main h3,main h4'));"
           "document.querySelectorAll('pre.mermaid svg').forEach(function(g){{var t='';hs.forEach(function(h){{if(h.compareDocumentPosition(g)&4)t=h.textContent}});"
           "g.setAttribute('aria-label','Diagram: '+t)}})}}"
           # fit wide diagrams to the column, but never shrink below 75% so labels stay readable (wider ones scroll)
           "function bbFitMermaid(){{document.querySelectorAll('pre.mermaid svg').forEach(function(g){{var vb=g.viewBox&&g.viewBox.baseVal;"
           "if(!vb||!vb.width)return;var c=g.parentNode.clientWidth||vb.width,k=Math.max(Math.min(1,c/vb.width),.75);"
           "g.removeAttribute('height');g.style.width=Math.round(vb.width*k)+'px';g.style.height='auto';g.style.maxWidth='none'}});if(window.bbScroll)bbScroll()}}</script>")


MATH = ('<script src="{up}assets/katex/katex.min.js"></script><script>document.querySelectorAll(".math").forEach(function(m){{'
        'katex.render(m.textContent,m,{{displayMode:m.tagName==="DIV",throwOnError:false}})}})</script>')


def write(rel, content):
    p = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)


# ---------------- load data (one tree: see tools/tree.py and content/tree.json) ----------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tree as treemod
T = treemod.load(SRC)
treemod.dump(T, SRC)  # keep content/tree.json in step with what is built
topics, by_id, parts, part_slug, part_url = T["topics"], T["by_id"], T["parts"], T["part_slug"], T["part_url"]
sections_of, sec_url, dives, dives_of, syllabus = T["sections_of"], T["sec_url"], T["dives"], T["dives_of"], T["syllabus"]
reads, guides, order = T["reads"], T["guides"], T["order"]
done_pages = [t for t in topics if t["page"]]
reads_in = lambda p, s: [r for r in reads if r["part"] == p and r["section"] == s]
guides_in = lambda p, s: [g for g in guides if g["part"] == p and g["section"] == s]
topics_in = lambda p, s, written: [t for t in topics if t["part"] == p and t["section"] == s and bool(t["page"]) == written]
pos = {u: i for i, (_, u) in enumerate(order)}
SITE = T["tree"]["site"]
REPO = "https://github.com/santhoshkammari/BackpropBytes"
published = []  # every page that page() gets a url for; becomes sitemap.xml
bodies = {}  # url -> the HTML of the page; the search index is made from it


def prev_next(url):
    i = pos.get(url)
    if i is None:
        return None, None
    return (order[i - 1] if i else None), (order[i + 1] if i + 1 < len(order) else None)


# ---------------- client data ----------------
# NAV: parts -> sections -> items: first what the reader can open, in the order of Previous / Next, then the upcoming topics. Item: [id, title, url, kind] with kind done|wip|up (topics), read, or
# guide (then a 5th field lists the guide's pages as [title, url]).
nav = []
for p in parts:
    secs = []
    for s in sections_of[p]:
        row = lambda t: [t["id"], t["task"], t["url"] or "", t["status"]]
        it = [row(t) for t in topics_in(p, s, True)]
        it += [[r["id"], r["title"], r["url"], "read"] for r in reads_in(p, s)]
        it += [[g["id"], g["title"], g["url"], "guide", [[x["title"], x["url"]] for x in g["sections"]] + [["Whole guide on one page", g["all_url"]]]]
               for g in guides_in(p, s)]
        it += [row(t) for t in topics_in(p, s, False)]
        secs.append([s, it])
    nav.append(dict(t=p, u=part_url[p], y=syllabus.get(p, {}).get("url", ""), s=secs))

# Rows of the search: [title, where it sits, url, kind] with kind 0 upcoming, 1 deep dive, 2 guide page, 3 long read, 4 lesson.
# On the site they live in search.js with the words of each page (see "search" below).
idx = [[t["task"], t["part"] + " › " + t["section"], t["url"] or "%s#t%d" % (part_url[t["part"]], t["id"]), 4 if t["page"] else 0]
       for t in topics]
idx += [[r["title"], r["part"] + " › " + r["section"] + " · long read", r["url"], 3] for r in reads]
for g in guides:
    idx += [[g["title"], g["part"] + " › " + g["section"] + " · guide", g["url"], 2]]
    idx += [[x["title"], g["title"].split(":")[0] + " · guide", x["url"], 2] for x in g["sections"]]
idx += [[dv["title"], dv["part"] + " › deep dive", dv["url"], 1] for dv in dives]

# graph: root -> parts -> sections -> topics, long reads and guides, plus "next" links inside a section
gn, gl = [dict(id="root", n="BackpropBytes", g=0, k=0, u="index.html")], []
for pi, p in enumerate(parts, 1):
    gn.append(dict(id="p%d" % pi, n=p, g=pi, k=1, u=part_url[p]))
    gl.append(["root", "p%d" % pi])
    for si, s in enumerate(sections_of[p]):
        sid = "s%d_%d" % (pi, si)
        gn.append(dict(id=sid, n=s, g=pi, k=2, u=sec_url(p, s)))
        gl.append(["p%d" % pi, sid])
        prev = None
        for t in [x for x in topics if x["part"] == p and x["section"] == s]:
            tid = "t%d" % t["id"]
            gn.append(dict(id=tid, n=t["task"], g=pi, k=3, d=1 if t["page"] else 0, u=t["url"] or "%s#t%d" % (part_url[p], t["id"])))
            gl.append([sid, tid])
            if prev:
                gl.append([prev, tid, 1])
            prev = tid
        for r in reads_in(p, s):
            gn.append(dict(id=r["id"], n=r["title"], g=pi, k=3, d=1, r="long read", u=r["url"]))
            gl.append([sid, r["id"]])
        for g in guides_in(p, s):
            gn.append(dict(id=g["id"], n=g["title"], g=pi, k=3, d=1, r="guide", u=g["url"]))
            gl.append([sid, g["id"]])

# ---------------- layout ----------------
CSS = r"""
/* BackpropBytes theme: adapted from the Reflet design direction (editorial serif + technical mono, warm palette, coral rules).
   Fonts: Instrument Serif and IBM Plex Mono, SIL OFL 1.1, bundled in assets/fonts with their licenses. */
@font-face{font-family:"Instrument Serif";src:url(assets/fonts/instrument-serif-latin-400-normal.woff2) format("woff2");font-weight:400;font-style:normal;font-display:swap}
@font-face{font-family:"Instrument Serif";src:url(assets/fonts/instrument-serif-latin-400-italic.woff2) format("woff2");font-weight:400;font-style:italic;font-display:swap}
@font-face{font-family:"IBM Plex Mono";src:url(assets/fonts/ibm-plex-mono-latin-400-normal.woff2) format("woff2");font-weight:400;font-style:normal;font-display:swap}
@font-face{font-family:"IBM Plex Mono";src:url(assets/fonts/ibm-plex-mono-latin-400-italic.woff2) format("woff2");font-weight:400;font-style:italic;font-display:swap}
@font-face{font-family:"IBM Plex Mono";src:url(assets/fonts/ibm-plex-mono-latin-500-normal.woff2) format("woff2");font-weight:500 600;font-style:normal;font-display:swap}
:root{--serif:"Instrument Serif","Iowan Old Style","Palatino Linotype",Georgia,serif;--mono:"IBM Plex Mono",ui-monospace,"SF Mono",Menlo,Consolas,monospace;
 --gutter:clamp(16px,3.5vw,48px);--measure:118ch;--rule:#f87f4a;--accent:#fe8719;--on-accent:#140504;
 --bg:#0c0e12;--fg:#ebdbb2;--mut:#928374;--faint:#1a1e24;--band:#13161c;--mark:#2c323c;--ink:#f87f4a;--ok:#b8bb26;
 --selection:rgba(196,111,230,.28);--dot:#7c6f64;--dots:rgba(255,255,255,.04);--glow1:rgba(254,135,25,.06);--glow2:rgba(69,133,136,.05);
 --line:var(--faint);--card:var(--band);--side:var(--bg);--acc:var(--ink);--accbg:rgba(248,127,74,.08);--up:var(--mut);--code:var(--band);color-scheme:dark}
:root[data-theme="light"]{--bg:#f4eee2;--fg:#282828;--mut:#5b534b;--faint:#e3dbc9;--band:#ded5c2;--mark:#bdae93;--ink:#9d3c13;--ok:#5f5c0b;
 --selection:rgba(120,90,255,.28);--dot:#8f816c;--dots:rgba(0,0,0,.05);--glow1:rgba(254,135,25,.04);--glow2:rgba(69,133,136,.04);--accbg:rgba(248,127,74,.12);color-scheme:light}
*,*::before,*::after{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:76px}
body{margin:0;background:var(--bg);color:var(--fg);font:400 15px/1.6 var(--mono);-webkit-font-smoothing:antialiased;-webkit-text-size-adjust:100%;transition:background-color .3s,color .3s}
body::before{content:"";position:fixed;inset:0;z-index:-1;pointer-events:none;
 background:radial-gradient(900px circle at 75% 25%,var(--glow1),transparent 70%),radial-gradient(800px circle at 25% 75%,var(--glow2),transparent 70%),radial-gradient(var(--dots) 1px,transparent 1px) 0 0/24px 24px}
::selection{background:var(--selection);color:var(--fg)}
:focus-visible{outline:2px solid var(--ink);outline-offset:3px;border-radius:2px}
a{color:inherit;text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:.22em;transition:color .18s,text-decoration-color .18s}
a:hover{color:var(--ink);text-decoration-color:var(--rule)}
.skip{position:absolute;left:-999px;top:8px;z-index:50;background:var(--accent);color:var(--on-accent);padding:6px 12px;border-radius:999px}.skip:focus{left:12px}
.vh{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
/* header */
header.top{position:sticky;top:0;z-index:30;background:color-mix(in srgb,var(--bg) 82%,transparent);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);border-bottom:1px solid var(--faint)}
header.top .in{height:60px;padding:0 var(--gutter);display:flex;gap:20px;align-items:center}
.brand{font:400 28px/1 var(--serif);letter-spacing:-.02em;color:var(--fg);white-space:nowrap;text-decoration:none}.brand span{color:var(--ink)}.brand:hover{color:var(--fg)}
.tlinks{display:flex;gap:18px;text-transform:lowercase;font-size:14px}.tlinks a{color:var(--fg)}
.menu{display:none;background:none;border:1px solid var(--mark);color:var(--fg);border-radius:6px;padding:4px 10px;font:inherit;cursor:pointer}
.sbox{position:relative;margin-left:auto;width:320px;max-width:44vw}
.sbox input{width:100%;padding:8px 14px;border:1px solid var(--mut);border-radius:999px;background:var(--band);color:var(--fg);font:400 13px var(--mono)}
.sbox input::placeholder{color:var(--mut)}
.sres{position:absolute;right:0;left:0;top:44px;background:var(--bg);border:1px solid var(--mark);border-radius:8px;max-height:65vh;overflow:auto;display:none;box-shadow:0 12px 36px rgba(0,0,0,.45)}
.sres a{display:block;padding:9px 14px;border-bottom:1px solid var(--faint);color:var(--fg);text-decoration:none;font-size:13px}.sres a:hover{background:var(--band);color:var(--ink)}
.sres a small{display:block;color:var(--mut);font-size:11.5px}.sres a.up,.sres p{color:var(--mut)}.sres p{margin:0;padding:9px 14px;font-size:13px}
.theme{flex:0 0 34px;width:34px;height:34px;border-radius:50%;border:1px solid var(--fg);background:none;cursor:pointer;display:grid;place-items:center;padding:0}
.theme i{width:14px;height:14px;border-radius:50%;border:1px solid var(--fg);background:linear-gradient(90deg,var(--fg) 50%,transparent 50%);transition:transform .5s cubic-bezier(.6,0,.2,1)}
:root[data-theme="dark"] .theme i{transform:rotate(180deg)}
/* layout */
.layout{display:grid;grid-template-columns:290px minmax(0,1fr) 240px;min-height:calc(100vh - 60px)}
#side{position:sticky;top:60px;height:calc(100vh - 60px);overflow:auto;border-right:1px solid var(--faint);padding:16px 10px 48px 14px;font-size:13px}
#side .tools{display:flex;gap:6px;padding:0 4px 12px;flex-wrap:wrap}
#side .tools a,#side .tools label{font-size:11.5px;border:1px solid var(--mark);border-radius:999px;padding:3px 10px;color:var(--fg);cursor:pointer;user-select:none;text-decoration:none;text-transform:lowercase}
#side .tools a:hover{border-color:var(--rule);color:var(--ink)}#side .tools input{vertical-align:-2px;margin:0 5px 0 0;accent-color:var(--rule)}
#side .grp{margin:16px 6px 6px;font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--mut)}
#side .grp::before{content:"";display:inline-block;width:18px;height:3px;background:var(--rule);vertical-align:middle;margin-right:10px}
#side details{margin:1px 0}#side summary{list-style:none;cursor:pointer;padding:5px 8px;border-radius:4px;display:flex;gap:6px;align-items:baseline}
#side summary::-webkit-details-marker{display:none}#side summary:hover{background:var(--band)}
#side summary::before{content:"+";color:var(--ink);display:inline-block;width:12px;flex:0 0 12px}#side details[open]>summary::before{content:"−"}
#side .pt{font-weight:500}#side .cnt{margin-left:auto;white-space:nowrap;font-size:11px;color:var(--mut);font-variant-numeric:tabular-nums}
#side .sec{margin-left:12px;border-left:1px solid var(--faint);padding-left:4px}
#side .sec summary{color:var(--mut);font-size:12.5px}
#side ul{list-style:none;margin:0 0 4px 14px;padding:0;border-left:1px solid var(--faint)}
#side li a,#side li span,#side a.lk{display:block;padding:3px 8px 3px 10px;border-radius:4px;color:var(--fg);font-size:12.5px;line-height:1.45;text-decoration:none}
#side li span{color:var(--mut)}#side li a:hover,#side a.lk:hover{background:var(--band);color:var(--ink)}
#side .cur{background:var(--accbg)!important;color:var(--ink)!important;box-shadow:inset 2px 0 0 var(--rule)}
#side .kd{font-style:normal;font-size:9.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--ink);border:1px solid var(--mark);border-radius:2px;padding:0 4px;vertical-align:1px}
#side li.gd details{margin:0}#side li.gd summary{padding:3px 8px 3px 10px;color:var(--fg);line-height:1.45}#side li.gd .gt{display:inline;padding:0;color:inherit}
#side .dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--ok);margin-right:7px;vertical-align:1px}
#side.doneonly li.up,#side.doneonly .none{display:none}
main{padding:28px clamp(18px,3vw,52px) 88px;min-width:0;width:100%}
main.home{max-width:none;padding:0 0 88px}
#toc{position:sticky;top:60px;height:calc(100vh - 60px);overflow:auto;padding:30px 16px;font-size:12px}
#toc b{display:block;color:var(--mut);font-size:11px;font-weight:400;text-transform:uppercase;letter-spacing:.06em;margin-bottom:10px}
#toc b::before{content:"";display:inline-block;width:18px;height:3px;background:var(--rule);vertical-align:middle;margin-right:10px}
#toc a{display:block;color:var(--mut);padding:3px 0 3px 12px;border-left:1px solid var(--faint);text-decoration:none;line-height:1.45}#toc a.l3{padding-left:22px}
#toc a:hover{color:var(--fg)}#toc a.on{color:var(--ink);border-left:2px solid var(--rule)}
.layout.notoc{grid-template-columns:290px minmax(0,1fr)}
@media (max-width:1150px){.layout,.layout.notoc{grid-template-columns:270px minmax(0,1fr)}#toc{display:none}}
@media (max-width:860px){.layout{display:block}.menu{display:block}.tlinks{display:none}.sbox{max-width:none;flex:1}
 #side{position:fixed;left:0;top:60px;width:86vw;max-width:330px;z-index:25;background:var(--bg);transform:translateX(-105%);visibility:hidden;transition:transform .2s,visibility .2s;box-shadow:0 0 40px rgba(0,0,0,.45)}
 body.navopen #side{transform:none;visibility:visible}main{padding:20px 16px 72px}}
@media (max-width:860px){.sbox input{font-size:16px}} /* under 16px an iPhone zooms the page when you tap the box */
@media (max-width:520px){header.top .in{height:54px;gap:12px}.brand{font-size:22px}.theme{flex-basis:30px;width:30px;height:30px}
 /* the search box is narrow here: it takes the place of the name while you type, and the results use the full width */
 header.top .in:has(.sbox:focus-within) .brand{display:none}
 .sbox{position:static;min-width:0}.sres{left:var(--gutter);right:var(--gutter);top:50px}#side{top:54px;height:calc(100vh - 54px)}
 ul.rows .b{white-space:normal;flex:0 0 auto;max-width:45%;overflow-wrap:anywhere}ul.rows li span:not(.n):not(.b){min-width:0;overflow-wrap:anywhere}
 nav.pn{flex-direction:column}nav.pn a.nx{text-align:left}}
/* type */
.crumb{font-size:12px;color:var(--mut);margin-bottom:10px;text-transform:lowercase}.crumb a{color:var(--mut)}
h1{font:400 clamp(36px,4.4vw,58px)/1.05 var(--serif);letter-spacing:-.025em;margin:.1em 0 .35em;overflow-wrap:anywhere}
h2{font:400 clamp(26px,2.8vw,36px)/1.1 var(--serif);letter-spacing:-.02em;margin:1.6em 0 .5em;overflow-wrap:anywhere}
h2::before{content:"";display:block;width:18px;height:3px;background:var(--rule);margin-bottom:14px}
h3{font:500 13px/1.4 var(--mono);text-transform:uppercase;letter-spacing:.05em;color:var(--ink);margin:1.9em 0 .6em}
h4,h5,h6{font:500 14px/1.4 var(--mono);margin:1.5em 0 .5em}
h1 em,h2 em{color:var(--mut)}
p,li,dd,blockquote{max-width:var(--measure)}
.muted,.dd-note{color:var(--mut)}
hr{border:0;height:1px;background:var(--faint);margin:40px 0}
/* panels & lists */
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,240px),1fr));gap:16px;margin-top:8px}
.card{border:1px solid var(--faint);border-radius:6px;padding:16px 18px;background:var(--band);color:var(--fg);display:flex;flex-direction:column;gap:6px;text-decoration:none;transition:border-color .2s,transform .4s cubic-bezier(.2,.7,.2,1)}
.card:hover{border-color:var(--mark);color:var(--fg);transform:translateY(-2px);box-shadow:0 0 0 1px rgba(254,128,25,.15)}
.card h3{margin:0;font:400 24px/1.15 var(--serif);letter-spacing:-.01em;text-transform:none;color:var(--fg)}
.card .ix{font-size:12px;color:var(--ink);font-variant-numeric:tabular-nums}.card .muted{font-size:12.5px;line-height:1.5}
.card:hover h3{color:var(--ink)}
.bar{height:2px;background:var(--faint);overflow:hidden;margin-top:8px}.bar i{display:block;height:100%;background:var(--rule)}
ul.rows{list-style:none;padding:0;margin:0;border-top:1px solid var(--faint)}ul.rows li{border-bottom:1px solid var(--faint);max-width:none}
ul.rows li>a,ul.rows li>span{display:flex;gap:12px;align-items:baseline;padding:10px 4px;color:var(--fg);text-decoration:none;font-size:14px}
ul.rows li>a:hover{background:var(--band);color:var(--ink)}ul.rows li.up>span{color:var(--mut)}
.n{color:var(--ink);font-variant-numeric:tabular-nums;min-width:2.4em;font-size:12px}
.b{font-size:10px;padding:2px 7px;border-radius:2px;border:1px solid var(--mark);white-space:nowrap;margin-left:auto;text-transform:uppercase;letter-spacing:.06em;color:var(--mut)}
.b.done{color:var(--ok);border-color:var(--ok)}.b.up{background:var(--faint);border-color:var(--faint)}.b.wip{color:var(--ink);border-color:var(--rule)}
.chips{display:flex;gap:10px 20px;flex-wrap:wrap;align-items:center;margin:18px 0 4px;font-size:14px}
.chips a{color:var(--fg)}
.btn,.chips a.pri{display:inline-flex;align-items:center;gap:.5em;font:500 14px/1 var(--mono);padding:11px 16px 12px;border-radius:999px;border:1px solid var(--accent);background:var(--accent);color:var(--on-accent);text-decoration:none;transition:background-color .2s,color .2s,border-color .2s}
.btn:hover,.chips a.pri:hover{background:var(--fg);border-color:var(--fg);color:var(--bg)}
.note{border:1px solid var(--faint);border-left:3px solid var(--rule);border-radius:6px;padding:12px 16px;background:var(--band);font-size:13px}
/* article */
article{font-size:15px;line-height:1.7;overflow-wrap:break-word}
article pre{background:var(--band);border:1px solid var(--faint);border-radius:6px;padding:14px 16px;overflow-x:auto;font-size:13px;line-height:1.5}
article code{font-family:var(--mono);font-size:.92em}article :not(pre)>code{background:var(--faint);padding:1px 5px;border-radius:3px;overflow-wrap:anywhere}
/* copy button (added by site.js). On a touch screen it is always there, so the code starts under it. */
.codewrap{position:relative;margin:13px 0}.codewrap pre{margin:0}
.copy{position:absolute;top:7px;right:7px;z-index:1;min-height:26px;padding:0 10px;font:400 12px/1 var(--mono);border:1px solid var(--mut);border-radius:6px;background:var(--bg);color:var(--fg);cursor:pointer;opacity:0;transition:opacity .15s}
.codewrap:hover .copy,.copy:focus-visible,.copy.on{opacity:1}.copy:hover{color:var(--ink);border-color:var(--ink)}
@media (hover:none){.copy{opacity:1}.codewrap pre{padding-top:40px}}
article table{border-collapse:collapse;display:block;overflow-x:auto;font-size:13px}article th,article td{border:1px solid var(--faint);padding:7px 11px;text-align:left}
article th{background:var(--band);font-weight:500;color:var(--ink);text-transform:uppercase;font-size:11.5px;letter-spacing:.05em}
article blockquote{border-left:3px solid var(--rule);margin:0;padding:2px 16px;color:var(--mut)}article img{max-width:100%;border-radius:6px}
article.syl ul{padding-left:20px}article.syl li{margin:2px 0}
article details,details.ans{background:var(--band);border:1px solid var(--faint);border-radius:6px;padding:0 18px;margin:12px 0}
article details[open],details.ans[open]{border-color:var(--mark);padding-bottom:12px}
article summary,details.ans summary{cursor:pointer;font-weight:500;list-style:none;display:flex;justify-content:space-between;gap:12px;padding:14px 0;font-size:14px}
summary{cursor:pointer}
article summary::-webkit-details-marker{display:none}
article summary::after,details.ans summary::after{content:"+";color:var(--ink);font-size:16px}
article details[open]>summary::after,details.ans[open]>summary::after{content:"−"}
article details[open]>summary{border-bottom:1px solid var(--faint);margin-bottom:10px}
.pn{display:flex;gap:16px;margin-top:48px}.pn a{flex:1;min-width:0;overflow-wrap:anywhere;border:1px solid var(--faint);border-radius:6px;padding:12px 16px;color:var(--fg);background:var(--band);text-decoration:none;font-size:14px}
article summary{overflow-wrap:anywhere}
.pn a small{display:block;color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px}.pn a.nx{text-align:right}.pn a:hover{border-color:var(--mark);color:var(--ink)}
div.math{overflow-x:auto;overflow-y:hidden;padding:6px 0;margin:1.1em 0}span.math{white-space:nowrap}
@media (max-width:860px){span.math{white-space:normal}} /* KaTeX can break a line after = or + */
span.math.wide{display:inline-block;max-width:100%;overflow-x:auto;overflow-y:hidden;vertical-align:middle} /* set by site.js when one piece is wider than the text */
.katex{font-size:1.12em}
article details.sect{background:none;border:0;padding:0}article details.sect>summary{border:1px solid var(--faint);border-radius:6px;padding:12px 16px}
.mermaid,pre.mermaid{background:none!important;border:0!important;padding:8px 0!important;margin:1.4em 0;overflow-x:auto;text-align:center}
.mermaid svg,pre.mermaid svg{max-width:none!important;height:auto}
article svg,article .dg{max-width:100%}
.inset{margin:40px 0 0}.inset h2{margin-top:0}
/* home */
.mast{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:clamp(20px,3vw,48px);padding:clamp(18px,3vw,40px) var(--gutter) 28px}
.mast>*{min-width:0}.mast .l{display:flex;flex-direction:column;container-type:inline-size}
.wordmark{margin:0 0 0 -.04em;font:400 clamp(56px,7vw,116px)/.85 var(--serif);letter-spacing:-.035em;font-size:clamp(44px,17cqi,116px);white-space:nowrap}
.wordmark span{font-style:italic;color:var(--ink)}
.wordmark::before{display:none}
.tagline{margin:.8em 0 0;font-size:clamp(15px,1.6vw,20px);line-height:1.35;color:var(--mut);max-width:34ch}
.start{margin-top:auto;padding-top:36px}.start b{display:block;font-weight:500;font-size:clamp(15px,1.3vw,18px);margin-bottom:8px}
.start ol{list-style:none;margin:0;padding:0 0 0 20px;font-size:clamp(14px,1.2vw,17px);line-height:1.7}
.start ol a{color:var(--fg)}.start .k{color:var(--ink);font-size:.8em;margin-right:8px;font-variant-numeric:tabular-nums}
.win{display:flex;flex-direction:column;align-self:start;border:1px solid var(--mark);border-radius:8px;overflow:hidden;background:var(--band);box-shadow:0 16px 24px rgba(0,0,0,.12),0 0 0 1px rgba(254,128,25,.15);transition:box-shadow .4s}
.win:hover{box-shadow:0 20px 32px rgba(0,0,0,.22),0 0 12px rgba(254,128,25,.22)}
.win .tb{height:28px;padding:0 10px;display:flex;align-items:center;gap:5px;background:var(--rule);color:var(--on-accent);font:500 11px var(--mono);letter-spacing:.02em}
.win .tb i{width:8px;height:8px;border-radius:50%;background:#fb4934}.win .tb i:nth-child(2){background:#fabd2f}.win .tb i:nth-child(3){background:#b8bb26}
.win .tb span{margin:0 auto;padding-right:39px}
.win .cv{position:relative;height:clamp(280px,34vw,460px)}.win canvas{position:absolute;inset:0;width:100%;height:100%}
.win .cap{position:absolute;right:10px;bottom:10px;font-size:11px;background:rgba(12,14,18,.72);color:#ebdbb2;padding:3px 8px;border-radius:4px;text-decoration:none}
.coral{border:0;height:2px;margin:0 var(--gutter);background:var(--rule)}
.band{display:flex;gap:10px 28px;flex-wrap:wrap;align-items:center;margin:28px var(--gutter) 0;padding:10px 14px;background:var(--band);border:1px solid var(--faint);border-radius:6px;font-size:13px;color:var(--mut)}
.band b{color:var(--ink);font-weight:500;font-variant-numeric:tabular-nums;margin-right:6px}.band .bar{flex:1 1 160px;margin:0}
.hsec{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,9fr);column-gap:clamp(20px,4vw,56px);padding:clamp(40px,5vw,72px) var(--gutter);border-top:1px solid var(--faint);margin-top:40px}
.hsec>*{min-width:0}.hsec+.hsec{margin-top:0}
.hsec .lab{margin:0;padding-top:.6em;font-size:13px;color:var(--mut)}
.hsec .lab::before{content:"";display:inline-block;width:18px;height:3px;background:var(--rule);vertical-align:middle;margin-right:10px}
.hsec h2{margin:0 0 24px;font-size:clamp(30px,3.6vw,50px)}.hsec h2::before{display:none}
@media (max-width:860px){.mast,.hsec{grid-template-columns:minmax(0,1fr)}.start{padding-top:24px}.hsec .lab{margin-bottom:10px}}
@media (max-width:640px){.btn,.chips a.pri{font-size:13px;padding:8px 14px 9px}}
/* graph page */
#graph{width:100%;height:calc(100vh - 60px)}.gwrap{position:relative}
.glegend{position:absolute;left:var(--gutter);top:16px;z-index:2;background:color-mix(in srgb,var(--bg) 86%,transparent);backdrop-filter:blur(14px);border:1px solid var(--mark);border-radius:8px;padding:12px 16px;font-size:12.5px;max-width:320px;color:var(--mut)}
.glegend h1{font:400 26px/1.1 var(--serif);letter-spacing:normal;color:var(--fg);margin:0 0 6px}
footer{margin-top:64px;color:var(--mut);font-size:13px;border-top:1px solid var(--faint);padding-top:14px}
main.home footer{margin:64px var(--gutter) 0}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:1ms!important;animation-delay:0ms!important;transition-duration:1ms!important;scroll-behavior:auto!important}}
"""

JS = r"""
(function(){
var root=document.documentElement.getAttribute('data-root')||'';
/* ---- theme ---- */
function th(){return document.documentElement.getAttribute('data-theme')==='light'?'light':'dark'}
var tb=document.getElementById('theme');
function lab(){if(tb)tb.setAttribute('aria-label',th()==='dark'?'Switch to light theme':'Switch to dark theme')}lab();
if(tb)tb.addEventListener('click',function(){var n=th()==='dark'?'light':'dark';document.documentElement.setAttribute('data-theme',n);
 try{localStorage.setItem('bb-theme',n)}catch(e){}lab();document.dispatchEvent(new CustomEvent('bb-theme',{detail:n}));
 if(document.querySelector('.mermaid,pre.mermaid'))location.reload()});
window.BBMERMAID=function(){var d=th()==='dark';return {startOnLoad:false,securityLevel:'strict',theme:'base',flowchart:{useMaxWidth:false,htmlLabels:true},sequence:{useMaxWidth:false},class:{useMaxWidth:false},state:{useMaxWidth:false},er:{useMaxWidth:false},gantt:{useMaxWidth:false},journey:{useMaxWidth:false},mindmap:{useMaxWidth:false},timeline:{useMaxWidth:false},
 themeVariables:{fontFamily:'"IBM Plex Mono",ui-monospace,monospace',fontSize:'13px',darkMode:d,background:d?'#0c0e12':'#f4eee2',
 primaryColor:d?'#13161c':'#ded5c2',primaryTextColor:d?'#ebdbb2':'#282828',primaryBorderColor:d?'#2c323c':'#bdae93',
 secondaryColor:d?'#1a1e24':'#e3dbc9',tertiaryColor:d?'#13161c':'#ece4d4',lineColor:d?'#928374':'#665c54',textColor:d?'#ebdbb2':'#282828',
 mainBkg:d?'#13161c':'#ded5c2',nodeBorder:d?'#2c323c':'#bdae93',clusterBkg:d?'#101318':'#ece4d4',clusterBorder:d?'#2c323c':'#bdae93',
 edgeLabelBackground:d?'#0c0e12':'#f4eee2',actorBkg:d?'#13161c':'#ded5c2',actorBorder:'#f87f4a',noteBkgColor:d?'#1a1e24':'#e3dbc9',noteTextColor:d?'#ebdbb2':'#282828'}}};
/* a page that is not in the sidebar (a deep dive) names the place it belongs to */
var at=document.documentElement.getAttribute('data-nav'),here=at?abs(at):location.pathname.replace(/\/index\.html$/,'/');
function abs(u){var a=document.createElement('a');a.href=root+u;return a.pathname.replace(/\/index\.html$/,'/')}
function e(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;')}
/* ---- sidebar ---- */
var side=document.getElementById('side');
if(side){
 var h='<div class="tools"><a href="'+root+'index.html">Home</a><a href="'+root+'graph.html">Knowledge graph</a><a href="'+root+'library.html">Deep dives</a>'+
  '<label><input type="checkbox" id="donly">Done only</label></div><div class="grp">Curriculum</div>';
 NAV.forEach(function(p){var tot=0,cur=abs(p.u)===here||(p.y&&abs(p.y)===here),secs='';
  p.s.forEach(function(s){var items='',open=false,n=0; /* n: pages to read in this section */
   s[1].forEach(function(t){var k=t[3];if(t[2])n+=k==='guide'?t[4].length:1; /* the overview counts, "whole guide" does not */
    if(k==='guide'){var gc=abs(t[2])===here,gl='';t[4].forEach(function(x){var c=abs(x[1])===here;if(c)gc=true;
      gl+='<li><a href="'+root+x[1]+'"'+(c?' class="cur" aria-current="page"':'')+'>'+e(x[0])+'</a></li>'});
     if(gc){open=true;cur=true}
     items+='<li class="gd"><details'+(gc?' open':'')+'><summary><i class="kd">guide</i><span class="gt">'+e(t[1])+'</span></summary><ul><li><a href="'+root+t[2]+'"'+(abs(t[2])===here?' class="cur" aria-current="page"':'')+'>Overview</a></li>'+gl+'</ul></details></li>';return}
    if(k==='read'){var rc=abs(t[2])===here;if(rc){open=true;cur=true}
     items+='<li class="rd"><a href="'+root+t[2]+'"'+(rc?' class="cur" aria-current="page"':'')+'><i class="kd">read</i> '+e(t[1])+'</a></li>';return}
    if(t[2]){var c=abs(t[2])===here;if(c){open=true;cur=true}
     items+='<li><a href="'+root+t[2]+'"'+(c?' class="cur" aria-current="page"':'')+'><i class="dot"></i>'+e(t[1])+'</a></li>'}
    else items+='<li class="up"><span>'+e(t[1])+'</span></li>'});
   tot+=n;secs+='<details class="sec'+(n?'':' none')+'"'+(open?' open':'')+'><summary><span>'+e(s[0])+'</span> <span class="cnt">'+(n||'soon')+'</span></summary><ul>'+items+'</ul></details>'});
  h+='<details'+(cur?' open':'')+'><summary><span class="pt">'+e(p.t)+'</span> <span class="cnt">'+tot+(tot===1?' page':' pages')+'</span></summary>'+
   '<div class="sec"><a class="lk'+(abs(p.u)===here?' cur" aria-current="page':'')+'" href="'+root+p.u+'">Overview</a>'+(p.y?'<a class="lk'+(abs(p.y)===here?' cur" aria-current="page':'')+'" href="'+root+p.y+'">Full syllabus</a>':'')+'</div>'+secs+'</details>'});
 side.innerHTML=h;
 var d=document.getElementById('donly');try{d.checked=localStorage.getItem('bb-donly')==='1'}catch(x){}side.classList.toggle('doneonly',d.checked);
 d.addEventListener('change',function(){try{localStorage.setItem('bb-donly',d.checked?'1':'0')}catch(x){}side.classList.toggle('doneonly',d.checked)});
 var c=side.querySelector('.cur');if(c){if(at)c.setAttribute('aria-current','true');c.scrollIntoView({block:'center'})}
 var m=document.getElementById('menu'),isOpen=function(){return document.body.classList.contains('navopen')};
 var nav=function(o){document.body.classList.toggle('navopen',o);m.setAttribute('aria-expanded',o)};
 m.addEventListener('click',function(){nav(!isOpen())});
 document.addEventListener('keydown',function(ev){if(ev.key==='Escape'&&isOpen()){nav(false);m.focus()}});
 side.addEventListener('click',function(ev){if(ev.target.closest('a'))nav(false)});
}
/* ---- on this page ---- */
var toc=document.getElementById('toc');
if(toc){var hs=[].slice.call(document.querySelectorAll('main h2[id], main h3[id]'));
 if(hs.length<2){var ly=document.querySelector('.layout');if(ly)ly.classList.add('notoc');toc.remove()}
 else{toc.innerHTML='<b>On this page</b>'+hs.map(function(x){return '<a class="'+(x.tagName==='H3'?'l3':'')+'" href="#'+x.id+'">'+e(x.textContent)+'</a>'}).join('');
  var ls=toc.querySelectorAll('a');addEventListener('scroll',function(){var k=0;hs.forEach(function(x,i){if(x.getBoundingClientRect().top<120)k=i});
   ls.forEach(function(a,i){a.classList.toggle('on',i===k)})},{passive:true})}}
/* ---- say a short message to a screen reader ---- */
var live=document.createElement('div');live.className='vh';live.setAttribute('role','status');document.body.appendChild(live);
/* ---- copy button on code ---- */
document.querySelectorAll('article pre>code').forEach(function(c){
 var p=c.parentNode,w=document.createElement('div'),b=document.createElement('button');
 w.className='codewrap';b.className='copy';b.type='button';b.textContent='copy';b.setAttribute('aria-label','Copy code');
 p.parentNode.insertBefore(w,p);w.appendChild(b);w.appendChild(p);
 function said(t){b.textContent=t;b.classList.add('on');live.textContent=t;setTimeout(function(){b.textContent='copy';b.classList.remove('on');live.textContent=''},1800)}
 function byHand(){ /* no clipboard access: select the code, so that the reader can still copy it */
  var g=getSelection(),x=document.createRange(),ok=false;x.selectNodeContents(c);g.removeAllRanges();g.addRange(x);
  try{ok=document.execCommand('copy')}catch(err){}if(ok)g.removeAllRanges();said(ok?'copied':'selected')}
 b.addEventListener('click',function(){var t=c.textContent.replace(/\n$/,'');
  if(navigator.clipboard&&navigator.clipboard.writeText)navigator.clipboard.writeText(t).then(function(){said('copied')},byHand);else byHand()})});
/* ---- wide things scroll in their own box, also with the arrow keys ---- */
window.bbScroll=function(){
 document.querySelectorAll('span.math').forEach(function(m){var b=m.closest('p,li,dd,summary,h2,h3,h4,figcaption');
  if(b&&b.clientWidth)m.classList.toggle('wide',[].some.call(m.querySelectorAll('.katex-base'),function(x){return x.offsetWidth>b.clientWidth}))});
 document.querySelectorAll('article pre,article table,figure.dg,div.math,span.math.wide').forEach(function(x){
  if(x.scrollWidth>x.clientWidth+1)x.tabIndex=0;else x.removeAttribute('tabindex')})};
addEventListener('load',bbScroll);addEventListener('resize',bbScroll);document.addEventListener('toggle',bbScroll,true);
/* ---- search: search.js (the words of every page and bbFind) is loaded when the reader opens the search box ---- */
var q=document.getElementById('q'),box=document.getElementById('sres'),asked=false;
function load(){if(asked)return;asked=true;var s=document.createElement('script');s.src=root+'search.js?v=BUILD';
 s.onload=function(){if(box.style.display==='block')run()};
 s.onerror=function(){asked=false;s.remove();if(q.value.trim())say('The search did not load. Type again to retry.')};
 document.head.appendChild(s)}
function say(t){box.innerHTML='<p>'+t+'</p>';box.style.display='block';live.textContent=t}
function run(){if(!q.value.trim()){box.style.display='none';live.textContent='';return}
 if(!window.bbFind){say('Loading the search…');return load()}
 var f=bbFind(q.value),n=f.rows.length;if(!n)return say('No match');
 box.innerHTML=f.rows.map(function(x){return '<a href="'+root+x[2]+'"'+(x[3]?'':' class="up"')+'>'+e(x[0])+'<small>'+e(x[1])+(x[3]?x[4]?' · in the text':'':' · upcoming')+'</small></a>'}).join('')+
  (f.total>n?'<p>'+(f.total-n)+' more. Add a word to narrow the list.</p>':'');
 box.scrollTop=0;box.style.display='block';live.textContent=f.total+(f.total===1?' result':' results')}
if(q){q.addEventListener('input',run);q.addEventListener('focus',function(){load();run()});
 q.addEventListener('keydown',function(ev){if(ev.key==='Enter'){var a=box.querySelector('a[href]');if(a)location.href=a.href}});
 document.addEventListener('click',function(ev){if(!ev.target.closest('.sbox'))box.style.display='none'});
 document.addEventListener('keydown',function(ev){if(ev.key==='/'&&document.activeElement!==q){ev.preventDefault();q.focus()}if(ev.key==='Escape'){box.style.display='none';q.blur()}})}
/* ---- hero background graph ---- */
var cv=document.getElementById('bg');
var cx0=cv&&cv.getContext&&cv.getContext('2d');
if(cx0&&window.GRAPH){var cx=cx0,W,H,dpr=window.devicePixelRatio||1,P=[],L=[];
 var nodes=GRAPH.nodes.filter(function(n){return n.k<3||n.d});var ix={};nodes.forEach(function(n,i){ix[n.id]=i});
 GRAPH.links.forEach(function(l){if(l[0] in ix&&l[1] in ix)L.push([ix[l[0]],ix[l[1]]])});
 var K=1;function size(){W=cv.clientWidth;H=cv.clientHeight;K=Math.min(1,Math.sqrt(W*H)/520);cv.width=W*dpr;cv.height=H*dpr;cx.setTransform(dpr,0,0,dpr,0,0)}size();addEventListener('resize',function(){var w=W||1,h=H||1;size();P.forEach(function(p){p.x*=W/w;p.y*=H/h});if(still)step()});
 nodes.forEach(function(n,i){P.push({x:Math.random()*W,y:Math.random()*H,vx:0,vy:0,k:n.k,g:n.g})});
 var col,fgc,t=0;function cols(){var cs=getComputedStyle(document.documentElement);col=cs.getPropertyValue('--rule').trim()||'#f87f4a';fgc=cs.getPropertyValue('--fg').trim()||'#ebdbb2'}cols();
 document.addEventListener('bb-theme',function(){cols();if(still)step()});
 function step(){t++;var cxm=W/2,cym=H/2;
  for(var i=0;i<P.length;i++){var a=P[i];for(var j=i+1;j<P.length;j++){var b=P[j],dx=a.x-b.x,dy=a.y-b.y,d2=dx*dx+dy*dy+.01;if(d2<9000){var f=14*K*K/d2;a.vx+=dx*f;a.vy+=dy*f;b.vx-=dx*f;b.vy-=dy*f}}
   a.vx+=(cxm-a.x)*.006;a.vy+=(cym-a.y)*.008}
  L.forEach(function(l){var a=P[l[0]],b=P[l[1]],dx=b.x-a.x,dy=b.y-a.y,d=Math.sqrt(dx*dx+dy*dy)||1,f=(d-(a.k===0?90:a.k===1?55:28)*K)*.004;a.vx+=dx/d*f*d*.1;a.vy+=dy/d*f*d*.1;b.vx-=dx/d*f*d*.1;b.vy-=dy/d*f*d*.1});
  P.forEach(function(p,i){p.vx*=.82;p.vy*=.82;p.x+=p.vx+Math.sin(t/90+i)*.08;p.y+=p.vy+Math.cos(t/110+i)*.08;p.x=Math.max(10,Math.min(W-10,p.x));p.y=Math.max(10,Math.min(H-10,p.y))});
  cx.clearRect(0,0,W,H);cx.strokeStyle=fgc;cx.globalAlpha=.16;cx.lineWidth=1;cx.beginPath();
  L.forEach(function(l){var a=P[l[0]],b=P[l[1]];cx.moveTo(a.x,a.y);cx.lineTo(b.x,b.y)});cx.stroke();
  P.forEach(function(p){cx.globalAlpha=p.k<2?.95:.7;cx.fillStyle=p.k<2?col:fgc;cx.beginPath();cx.arc(p.x,p.y,p.k===0?5:p.k===1?3.6:p.k===2?2.2:1.7,0,7);cx.fill()});cx.globalAlpha=1;
  if(t>=240)still=true; /* about 4 seconds, then the picture stands still */
  if(!still)requestAnimationFrame(step)}
 var still=matchMedia('(prefers-reduced-motion: reduce)').matches;if(still){for(var s=0;s<300;s++)step()}else step()}
})();
"""

# ---------------- search ----------------
def words(text):
    """The words of a text for the search, and the words with a hyphen again as one word: "k-means" -> [k, means], [kmeans].
    SEARCH_JS splits what the reader types in the same way."""
    text = re.sub("[\u0300-\u036f]", "", unicodedata.normalize("NFKD", text.lower()))
    single, joined = [], []
    for run in re.findall("[a-z0-9]+(?:[-\u2010-\u2013'\u2019][a-z0-9]+)*", text):
        bits = re.findall("[a-z0-9]+", run)
        single += bits
        joined += ["".join(bits)] if len(bits) > 1 else []
    return single, joined


# Too common to say anything about a page: not in the index, and left out of what the reader types.
STOP = set("a an and are as at be by can do does for from how if in is it its not of on or so that the this to vs we what when why with you".split())
CODE = [chr(c) for c in range(35, 126) if c != 92]  # 90 signs that need no escape in a JSON string


def text_words(body):
    """word -> level of the <article> text of a page: 0, 1, 2 for a word that is used 1 or 2, 3 to 9, or 10 times and more,
    plus 3 if it is in a heading. And the set of words that are there only as a joined word."""
    art = " ".join(re.findall(r"<article[^>]*>(.*?)</article>", body, re.S))
    art = re.sub(r'<(script|style)\b.*?</\1>|<pre class="mermaid">.*?</pre>|<(div|span) class="math">.*?</\2>', " ", art, flags=re.S)
    plain = lambda h: html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"</?(a|b|i|em|strong|code|span|tspan|sub|sup)\b[^>]*>", "", h)))
    heads = set(sum(words(" ".join(plain(h) for h in re.findall(r"<h[1-6]\b[^>]*>(.*?)</h[1-6]>", art, re.S))), []))
    single, joined = words(plain(art))
    count = {}
    for w in single + joined:
        if 2 <= len(w) <= 20 and w not in STOP and not w.isdigit():
            count[w] = count.get(w, 0) + 1
    return {w: (n > 2) + (n > 9) + 3 * (w in heads) for w, n in count.items()}, set(joined) - set(single)


def search_index(rows, bodies):
    """The data of search.js. `words` holds all words in order. `at` holds for each word the rows that have it: one number
    for each row, (step from the row before) * 6 + level, written with CODE: the last sign of a number is one of the first 45,
    the signs before it are from the last 45. Most numbers take one sign."""
    at, only_joined = {}, {}
    for i, r in enumerate(rows):
        levels, joined = text_words(bodies.get(r[2], "") if r[3] else "")
        for w, level in levels.items():
            at.setdefault(w, []).append((i, level))
            only_joined[w] = only_joined.get(w, True) and w in joined

    def pack(hits):
        out, last = "", 0
        for i, level in hits:
            n, last = (i - last) * 6 + level, i
            sign = CODE[n % 45]
            while n >= 45:
                n //= 45
                sign = CODE[45 + n % 45] + sign
            out += sign
        return out
    # a joined word that one page has is left out: bbFind then looks for its parts
    order = sorted(w for w in at if len(at[w]) > 1 or not only_joined[w])
    return dict(rows=rows, stop=sorted(STOP), words=" ".join(order), at=" ".join(pack(at[w]) for w in order))


SEARCH_JS = r"""
/* bbFind(text): the pages for what the reader typed, best first. BBI is made by search_index() in tools/build.py. */
(function(){
var W=BBI.words.split(' '),AT=BBI.at.split(' '),R,STOP=Object.create(null);BBI.stop.forEach(function(w){STOP[w]=1});
function runs(s){return s.toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g,'').match(/[a-z0-9]+(?:[-\u2010-\u2013'\u2019][a-z0-9]+)*/g)||[]}
function whole(run){return run.replace(/[^a-z0-9]/g,'')}
function words(s){var o=[];runs(s).forEach(function(x){var b=x.match(/[a-z0-9]+/g);o=o.concat(b);if(b.length>1)o.push(whole(x))});return o}
function level(w,part){ /* row -> [level, is the whole word] for the words that are w, or (part) start with w */
 var lo=0,hi=W.length,got={};while(lo<hi){var m=(lo+hi)>>1;if(W[m]<w)lo=m+1;else hi=m}
 for(;lo<W.length&&(W[lo]===w||part&&W[lo].indexOf(w)===0);lo++){var full=W[lo]===w,n=0,row=0;
  for(var i=0;i<AT[lo].length;i++){var c=AT[lo].charCodeAt(i);c-=c>92?36:35;
   if(c>44){n=n*45+c-45;continue}
   n=n*45+c;row+=Math.floor(n/6);var v=n%6;n=0;
   if(!got[row]||!got[row][1]&&(full||v>got[row][0]))got[row]=[v,full]}}
 return got}
function best(list,w){var b=0;list.forEach(function(x){if(x===w)b=2;else if(!b&&x.indexOf(w)===0)b=1});return b}
function find(want){ /* row number -> {s: points, t: only in the text, m: only in the middle of a word} for rows with every word */
 var hard=want.filter(function(w){return w.length>1&&!/^\d+$/.test(w)}),out={};if(!hard.length)hard=want;
 var text=want.map(function(w){return level(w,w.length>2)});
 R.forEach(function(r,i){var s=0,t=true,m=false;
  for(var k=0;k<want.length;k++){var w=want[k],small=hard.indexOf(w)<0,b=best(r.t,w),p=b===2?100:b&&(w.length>1||want.length<2)?60:0,x=text[k][i];
   if(p){t=false;if(small&&want.length>1)p=30}
   if(x)p+=(4+x[0]%3*4+(x[0]>2?20:0))/(x[1]?1:2);
   if(best(r.c,w))p+=10;
   if(!p&&w.length>2&&r.l.indexOf(w)>=0){p=1;m=true;t=false}
   if(!p&&!small)return;
   s+=p}
  if(!t)s+=20*Math.min(1,want.length/r.n);  /* a title with little else in it */
  out[i]={s:s+2*r.k,t:t,m:m}});
 return out}
window.bbFind=function(text){
 R=R||BBI.rows.map(function(r){return {t:words(r[0]),c:words(r[1].split(' · ')[0]),l:r[0].toLowerCase(),n:runs(r[0]).length||1,k:r[3]}});
 var all=runs(text).map(whole),want=all.filter(function(w){return !STOP[w]});if(!want.length)want=all;if(!want.length)return {rows:[],total:0};
 var got=find(want);if(!Object.keys(got).length)got=find(want=runs(text).join(' ').match(/[a-z0-9]+/g));
 if(want.length>1&&want.length<4){var one=find([want.join('')]);for(var i in one){one[i].s*=want.length;if(!one[i].m&&(!got[i]||one[i].s>got[i].s))got[i]=one[i]}} /* "k means" finds k-means */
 /* written pages, then upcoming ones; after both, the titles that have a word only in the middle of another word */
 var rank=function(i){return (got[i].m?2:0)+(R[i].k?0:1)};
 var ids=Object.keys(got).map(Number).sort(function(a,b){return rank(a)-rank(b)||got[b].s-got[a].s||a-b});
 var up=ids.filter(function(i){return !R[i].k&&!got[i].m}),n=0; up=up.slice(0,Math.max(8,40-(ids.length-up.length))); /* keep places for upcoming lessons in a long list */
 var show=ids.filter(function(i){return up.indexOf(i)>=0||(R[i].k||got[i].m)&&n++<40-up.length});
 return {rows:show.map(function(i){return BBI.rows[i].concat(got[i].t?1:0)}),total:ids.length}}
})();
"""

GRAPH_PAGE_JS = r"""
function bbGraphErr(m){var l=document.querySelector('.glegend');if(l&&!l.querySelector('.gerr')){var p=document.createElement('p');p.className='gerr';p.style.color='var(--ink)';p.textContent='The graph could not load: '+m;l.appendChild(p)}}
window.addEventListener('error',function(e){bbGraphErr(e.message||'script error')});
if(typeof ForceGraph==='undefined')bbGraphErr('graph library missing');
function bbGraphStart(){
var root=document.documentElement.getAttribute('data-root')||'';
function dark(){return document.documentElement.getAttribute('data-theme')!=='light'}
var PD=['#f87f4a','#fabd2f','#b8bb26','#8ec07c','#83a598','#d3869b','#fe8019','#fb4934','#ebdbb2','#689d6a','#d79921','#458588','#b16286'];
var PL=['#9d3c13','#b57614','#79740e','#427b58','#076678','#8f3f71','#af3a03','#9d0006','#3c3836','#427b58','#b57614','#076678','#8f3f71'];
var el=document.getElementById('graph');
var data={nodes:GRAPH.nodes.map(function(n){return Object.assign({},n)}),links:GRAPH.links.map(function(l){return {source:l[0],target:l[1],seq:!!l[2]}})};
/* start each page beside its section, each section beside its part and the parts on a circle: then few lines cross and the picture is the same on each visit */
var STEP=[200,55,18],kids={},by={};data.nodes.forEach(function(n){by[n.id]=n});
data.links.forEach(function(l){if(!l.seq)(kids[l.source]=kids[l.source]||[]).push(by[l.target])});
(function place(n,x,y,a,open){n.x=x;n.y=y;var ks=kids[n.id]||[];ks.forEach(function(c,i){
 var b=a+open*((i+.5)/ks.length-.5);place(c,x+STEP[n.k]*Math.cos(b),y+STEP[n.k]*Math.sin(b),b,Math.PI*(n.k?.7:1.1))})})(by.root,0,0,Math.PI/2,2*Math.PI);
var css={};function cols(){var c=getComputedStyle(document.documentElement);['fg','bg','dot'].forEach(function(k){css[k]=c.getPropertyValue('--'+k).trim()})}cols();
var calm=matchMedia('(prefers-reduced-motion: reduce)').matches; /* then work out the layout first and draw it once */
var G=ForceGraph()(el).warmupTicks(calm?300:0).cooldownTicks(calm?0:Infinity).cooldownTime(5000).graphData(data).backgroundColor('rgba(0,0,0,0)')
 .nodeRelSize(3).nodeVal(function(n){return [14,7,3,1][n.k]})
 .nodeColor(function(n){var d=dark(),pal=d?PD:PL,c=pal[(n.g||0)%pal.length];return n.k===3&&!n.d?css.dot:c})
 .nodeLabel(function(n){return n.n+(n.k===3?(n.r?' · '+n.r:n.d?'':' · upcoming'):'')})
 .linkColor(function(l){var d=dark();return l.seq?(d?'rgba(235,219,178,.06)':'rgba(40,40,40,.07)'):(d?'rgba(248,127,74,.20)':'rgba(157,60,19,.20)')})
 .onNodeClick(function(n){location.href=root+n.u})
 .onRenderFramePost(names);
/* names of the dots, parts first: below the dot, else above it, else not at all, so that no name lies on another one */
var big=data.nodes.slice().sort(function(a,b){return a.k-b.k});
function names(ctx,s){var used=[],small=el.clientWidth<500?.8:1;ctx.textAlign='center';ctx.lineJoin='round';ctx.lineWidth=4/s;ctx.strokeStyle=css.bg;ctx.fillStyle=css.fg;
 big.forEach(function(n){if(n.x===undefined||n.k===2&&s<2.2||n.k===3&&s<4)return;
  var f=[20*small,15*small,11,10][n.k]/s,t=n.n.length>34?n.n.slice(0,32)+'…':n.n,gap=[11,8,5,3][n.k]+3/s; /* the size of the dot, and 3 px */
  ctx.font=f+(n.k<2?'px "Instrument Serif", Georgia, serif':'px "IBM Plex Mono", ui-monospace, monospace');
  var w=ctx.measureText(t).width/2;
  [n.y+gap+f,n.y-gap].some(function(y){
   if(used.some(function(u){return n.x-w<u[2]&&n.x+w>u[0]&&y-f<u[3]&&y+f/4>u[1]}))return false;
   used.push([n.x-w,y-f,n.x+w,y+f/4]);ctx.globalAlpha=n.k===3&&!n.d?.75:1;ctx.strokeText(t,n.x,y);ctx.fillText(t,n.x,y);return true})});
 ctx.globalAlpha=1}
/* dots push only what is near: a push over the whole picture would spread it until the dots are too small to see */
G.d3Force('charge').strength(function(n){return [-60,-60,-26,-12][n.k]}).distanceMax(120);G.d3Force('link').distance(function(l){return STEP[l.source.k]||18});
function fit(){G.width(el.clientWidth).height(el.clientHeight)}fit();addEventListener('resize',fit);
document.addEventListener('bb-theme',function(){cols();G.nodeColor(G.nodeColor()).linkColor(G.linkColor())});
setTimeout(function(){G.zoomToFit(calm?0:600,40)},1800);
}
if(typeof GRAPH!=='undefined')bbGraphStart();else document.addEventListener('DOMContentLoaded',bbGraphStart);
"""


def size_svgs(h):
    # Hand-drawn SVG diagrams have only a viewBox, so the browser would stretch them to the
    # full column width (text gets huge). Give each one its natural size (x1.1, so its 14px
    # text is about body size), never larger; it shrinks to fit the column but not below
    # 75%, and narrower screens scroll sideways.
    def fix(m):
        tag = m.group(0)
        if re.search(r'\s(width|style)=', tag):
            return tag
        w = float(m.group(1))
        return tag[:-1] + ' style="width:%dpx;min-width:%dpx">' % (round(w * 1.1), round(w * .75))
    return re.sub(r'<svg\s[^>]*?viewBox="0 0 ([0-9.]+) [0-9.]+"[^>]*>', fix, h)


def first_text(h):
    # The words a reader sees in a piece of HTML. Maths is LaTeX here, so it goes out.
    h = re.sub(r'<(svg|script|pre)\b.*?</\1>|<(span|div) class="math">.*?</\2>', " ", h, flags=re.S)
    return re.sub(r"\s+([.,;:!?)])(?=\s|$)", r"\1", " ".join(re.sub(r" ?\([^()]*https?://[^()]*\)|https?://\S+", "", html.unescape(re.sub(r"<[^>]+>", "", h))).split()))


def short(text):
    if len(text) <= 180:
        return text
    cut = text[:180]
    end = max(cut.rfind(x) for x in (". ", "; ", "? "))  # stop after a whole sentence if that leaves enough
    return cut[:end].rstrip(".;") + "." if end > 80 else cut[:177].rsplit(" ", 1)[0].rstrip(" ,.;:(") + "…"


def describe(title, body):
    """The page in one or two sentences, for search results and link previews: what a lesson teaches,
    else the first paragraph of the text that is not a note about the page itself."""
    art = body[body.find("<article"):] if "<article" in body else body
    m = re.search(r"<strong>After this lesson you can:?</strong>:?(.*?)</(?:p|ul)>(?:\s*<ul>(.*?)</ul>)?", art, re.S)
    if m:
        what = m.group(1) if first_text(m.group(1)) else m.group(2) or ""
        text = "Learn to " + first_text(what)
    else:
        ps = [x for x in re.findall(r"<p>(.*?)</p>", art, re.S) if 'class="math"' not in x] or [""]
        ps = [first_text(x) for x in ps if not re.match(r"\s*<em>[^<]*</em>\s*$", x)]  # an italic line is the subtitle
        ps = [x for x in ps if len(x) > 50 and not re.match(r"(Part|Topic|Scope|URL|Source|Status|Date)s?:", x)]
        text = ps[0] if ps else title + ", on BackpropBytes: AI from zero to hero, one topic at a time."
    return short(text)


def head_meta(title, desc, url, home):
    published.append(url)
    full = SITE + ("" if home else url)
    tags = [("og:type", "website" if home else "article"), ("og:site_name", "BackpropBytes"), ("og:title", title),
            ("og:description", desc), ("og:url", full), ("og:image", SITE + "assets/card.png"),
            ("og:image:width", "1200"), ("og:image:height", "630"), ("og:image:alt", "backpropbytes: AI from zero to hero")]
    return (f'<link rel="canonical" href="{esc(full)}">\n' + "".join(f'<meta property="{k}" content="{esc(v)}">' for k, v in tags)
            + '<meta name="twitter:card" content="summary_large_image">\n')


def report_link(title, url, source):
    # Opens the issue form .github/ISSUE_TEMPLATE/mistake.yml with the page and its source file filled in.
    q = dict(template="mistake.yml", title="Mistake: " + title, page=url or "", source=source)
    return f'<a class="report" href="{esc(REPO + "/issues/new?" + urlencode({k: v for k, v in q.items() if v}, quote_via=quote))}">report a mistake on this page</a>'


def page(title, body, depth, crumbs=None, toc=True, wide=False, home=False, url=None, desc=None, source="", nav=None):
    # url: the address of the page from the site root. A page without one (404) stays out of the sitemap.
    # source: the file in the repo that holds its text (for the "report a mistake" link).
    # nav: for a page that is not in the sidebar, the address there that it belongs to (the "you are here" mark).
    up = "../" * depth
    desc = desc or describe(title, body)
    meta = f'<meta name="description" content="{esc(desc)}">\n' + (head_meta("BackpropBytes" if home else title, desc, url, home) if url else "")
    body = size_svgs(body)
    cls = ' class="home"' if home else ""
    cr = ""
    if crumbs:
        cr = '<div class="crumb">' + " › ".join(
            '<a href="%s%s">%s</a>' % (up, u, esc(n)) if u else esc(n) for n, u in crumbs) + "</div>"
    if url:
        bodies[url] = body
    main = f'<main id="main" style="max-width:none;padding:0">{body}</main>' if wide else \
        f'<main id="main"{cls}>{cr}{body}<footer>backpropbytes · ai from zero to hero, one topic at a time.<br>{report_link(title, url, source)} (on GitHub)</footer></main>'
    return f"""<!doctype html><html lang="en" data-root="{up}"{f' data-nav="{esc(nav)}"' if nav else ""}><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='6' fill='%230c0e12'/%3E%3Ctext x='16' y='22' font-family='monospace' font-size='15' text-anchor='middle' fill='%23f87f4a'%3Ebb%3C/text%3E%3C/svg%3E">
<title>{"BackpropBytes · AI from zero to hero" if home else esc(title) + " · BackpropBytes"}</title>
{meta}<script>(function(){{var t='dark';try{{if(localStorage.getItem('bb-theme')==='light')t='light'}}catch(e){{}}document.documentElement.setAttribute('data-theme',t)}})();</script>
<link rel="preload" href="{up}assets/fonts/ibm-plex-mono-latin-400-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="{up}assets/fonts/instrument-serif-latin-400-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="{up}style.css?v={V}"><link rel="stylesheet" href="{up}assets/diagrams.css?v={V}">{f'<link rel="stylesheet" href="{up}assets/katex/katex.min.css">' if 'class="math"' in body else ''}</head>
<body><a class="skip" href="#main">skip to content</a><header class="top"><div class="in"><button class="menu" id="menu" aria-controls="side" aria-expanded="false">menu</button>
<a class="brand" href="{up}index.html">backprop<span>bytes</span></a>
<span class="tlinks"><a href="{up}index.html#parts">Parts</a><a href="{up}graph.html">Graph</a><a href="{up}library.html">Deep dives</a></span>
<div class="sbox"><input id="q" maxlength="200" placeholder="search 500+ topics  ( / )" aria-label="Search" autocomplete="off"><div class="sres" id="sres"></div></div>
<button class="theme" id="theme" aria-label="Switch to light theme"><i></i></button></div></header>
<div class="layout{' notoc' if wide or not toc else ''}"><nav id="side" aria-label="Curriculum"></nav>{main}{'' if wide or not toc else '<nav id="toc" aria-label="On this page"></nav>'}</div>
<script src="{up}data.js?v={V}"></script><script src="{up}site.js?v={V}"></script>{MERMAID.format(up=up) if 'class="mermaid"' in body else ''}{MATH.format(up=up) if 'class="math"' in body else ''}</body></html>"""


def pn(prev, nxt, depth):
    up = "../" * depth
    a = f'<a href="{up}{prev[1]}"><small>← Previous</small>{esc(prev[0])}</a>' if prev else "<span style='flex:1'></span>"
    a += f'<a class="nx" href="{up}{nxt[1]}"><small>Next →</small>{esc(nxt[0])}</a>' if nxt else "<span style='flex:1'></span>"
    return f'<nav class="pn" aria-label="Previous and next page">{a}</nav>'


def crumbs_for(p, s, *more):
    return [("Home", "index.html"), (p, part_url[p]), (s, sec_url(p, s))] + list(more)


def section_box(p, s, here, depth=1):
    """'In this section' list on topic, long-read and guide pages: the other pages that sit beside this one."""
    up = "../" * depth
    rows = [(t["task"], t["url"], "topic") for t in topics if t["part"] == p and t["section"] == s and t["url"]]
    rows += [(r["title"], r["url"], "long read") for r in reads_in(p, s)]
    rows += [(g["title"], g["url"], "guide") for g in guides_in(p, s)]
    rows = [r for r in rows if r[1] != here]
    if not rows:
        return ""
    li = "".join(f"<li><a href='{up}{u}'><span>{esc(n)}</span><span class='b up'>{k}</span></a></li>" for n, u, k in rows)
    return f"<section class='inset'><h2 id='in-this-section'>In this section</h2><ul class='rows'>{li}</ul></section>"


def pn_for(url, depth=1):
    pv, nx = prev_next(url)
    return pn(pv, nx, depth)


# ---------------- topic pages ----------------
for t in done_pages:
    body_md = re.sub(r"^#\s+.+\n", "", t["page"], count=1)
    p, s = t["part"], t["section"]
    b = [f"<h1>{esc(t['task'])}</h1><p class='muted'>Topic {t['id']} · {esc(s)}</p>",
         "<article>" + fold_sections(md_html(body_md)) + "</article>"]
    ds = dives_of.get(t["id"], [])
    if ds:
        b.append("<h2 id='go-deeper'>Go deeper</h2><p class='muted'>Full study notes behind this page.</p><ul class='rows'>")
        b += [f"<li><a href='../{d['url']}'>{esc(d['title'])}</a></li>" for d in ds]
        b.append("</ul>")
    b.append(section_box(p, s, t["url"]))
    b.append(pn_for(t["url"]))
    write(t["url"], page(t["task"], "".join(b), 1, crumbs_for(p, s), url=t["url"], source="content/pages/%02d.md" % t["id"]))

# ---------------- long reads (content/book -> notes/) ----------------
for r in reads:
    p, s = r["part"], r["section"]
    body = re.sub(r"^#\s+.+\n", "", r["text"], count=1)
    b = [f"<h1>{esc(r['title'])}</h1><p class='muted'>Long read · {esc(p)} › {esc(s)}</p>",
         "<article>" + md_html(body) + "</article>", section_box(p, s, r["url"]), pn_for(r["url"])]
    write(r["url"], page(r["title"], "".join(b), 1, crumbs_for(p, s), url=r["url"], source=r["source"]))

# ---------------- guides (content/deepdives/<name> -> <name>/) ----------------
def link_refs(h, href):
    """'§05' -> link to section 05, but not inside <pre> blocks or diagrams (a screen reader reads an SVG as one picture)."""
    bits = re.split(r"(<pre.*?</pre>|<svg\b.*?</svg>)", h, flags=re.S)
    for i in range(0, len(bits), 2):
        bits[i] = re.sub(r"§(\d{2})", lambda m: f'<a href="{href(m.group(1))}">§{m.group(1)}</a>'
                         if href(m.group(1)) else m.group(0), bits[i])
    return "".join(bits)


for g in guides:
    p, s = g["part"], g["section"]
    by_num = {x["num"]: x for x in g["sections"]}
    page_href = lambda n: (by_num[n]["slug"] + ".html") if n in by_num else None
    anchor_href = lambda n: ("#s" + n) if n in by_num else None
    gc = crumbs_for(p, s, (g["title"], g["url"]))
    rows = "".join(f"<li><a href='{x['slug']}.html'><span class='n'>{x['num']}</span><span>{esc(x['title'])}</span></a></li>" for x in g["sections"])
    body = (f"<p class='muted'>Guide · {esc(p)} › {esc(s)}</p>"
            + "<article>" + link_refs(md_html(g["overview"]["text"]), page_href) + "</article>"
            + "<h2 id='sections'>All sections</h2><ul class='rows'>" + rows
            + "<li><a href='all.html'><span class='n'>all</span><span>The whole guide on one page</span></a></li></ul>"
            + section_box(p, s, g["url"]) + pn_for(g["url"]))
    write(g["url"], page(g["title"], body, 1, crumbs_for(p, s), url=g["url"], source=g["overview"]["source"]))
    for x in g["sections"]:
        art = link_refs(md_html(x["text"]), page_href)
        write(x["url"], page(x["title"], "<article>" + art + "</article>" + pn_for(x["url"]), 1, gc, url=x["url"], source=x["source"]))
    out = [f"<h1>{esc(g['title'])}: the whole guide</h1>",
           "<p class='muted'>Every section below is the full text, stitched in reading order.</p>"]
    for x in [g["overview"]] + g["sections"]:
        h = md_html(x["text"])
        h = re.sub(r"<(/?)h([1-5])", lambda m: f"<{m.group(1)}h{int(m.group(2)) + 1}", h)
        h = re.sub(r'<h([3-6]) id="[^"]*"', r"<h\1", h)  # keep only section titles in the toc
        h = re.sub(r'<h2 id="[^"]*"', f'<h2 id="s{x["num"]}"', h, count=1)
        out.append("<article>" + link_refs(h, anchor_href) + "</article><hr>")
    write(g["all_url"], page(g["title"] + ": whole guide", "".join(out), 1, gc + [("Whole guide", None)], url=g["all_url"], source=g["source"],
                              desc=f"All {len(g['sections']) + 1} sections of the guide on one page. {g['title']}."))

# ---------------- redirects (old URLs keep working) ----------------
for old, new in T["redirects"].items():
    rel = "../" * old.count("/") + new
    write(old, f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Moved · BackpropBytes</title>
<link rel="canonical" href="{rel}"><meta http-equiv="refresh" content="0;url={rel}">
<script>location.replace("{rel}"+(location.hash&&"{rel}".indexOf("#")<0?location.hash:""))</script></head>
<body><p>This page moved to <a href="{rel}">{esc(new)}</a>.</p></body></html>""")

# ---------------- deep-dive pages ----------------
# A deep dive is the author's own study note. The text is for the reader, the log around it is not: study_log() takes
# the log out when the page is built, and the note in content/ stays as it is. Honest limits stay, in plain words.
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


for dv in dives:
    crumbs = [("Home", "index.html"), (dv["part"], part_url[dv["part"]])]
    head = ""
    if dv["topic"] and by_id[dv["topic"]]["url"]:
        tt = by_id[dv["topic"]]
        crumbs.append((tt["task"], tt["url"]))
        head = f"<p class='note'>Deep-dive notes for <a href='../{tt['url']}'>{esc(tt['task'])}</a>. Start there for the lesson.</p>"
    crumbs.append(("Deep dive", None))
    sib = dives_of.get(dv["topic"], []) if dv["topic"] else [x for x in dives if x["part"] == dv["part"] and not x["topic"]]
    j = sib.index(dv)
    prev = (sib[j - 1]["title"], sib[j - 1]["url"]) if j else None
    nxt = (sib[j + 1]["title"], sib[j + 1]["url"]) if j + 1 < len(sib) else None
    art = re.sub(r'<a href="(?!https?:)[^"]*\.md">(.*?)</a>', r"\1", md_html(study_log(dv["text"])))  # source notes are not published
    write(dv["url"], page(dv["title"], head + "<article>" + art + "</article>" + pn(prev, nxt, 1), 1, crumbs, url=dv["url"], source=dv["source"],
                          nav=by_id[dv["topic"]]["url"] if dv["topic"] and by_id[dv["topic"]]["url"] else part_url[dv["part"]]))

# ---------------- syllabus pages ----------------
plain_part = lambda p: re.sub(r"^\d+\s+", "", p)  # "05 Deep Learning" -> "Deep Learning"
for p, sy in syllabus.items():
    write(sy["url"], page(p + " · Full syllabus", "<p class='note'>The full outline for this part, every subtopic. "
                          f"The <a href='../{part_url[p]}'>overview</a> shows which topics are done.</p>"
                          "<article class='syl'>" + md_html(sy["text"]) + "</article>", 1,
                          [("Home", "index.html"), (p, part_url[p]), ("Full syllabus", None)], url=sy["url"],
                          source="content/syllabus/%s.md" % p[:2],
                          desc=f"Every subtopic of {plain_part(p)}, in order: the full outline of this part of the BackpropBytes curriculum."))

# ---------------- part pages ----------------
count = lambda n, what: "%d %s%s" % (n, what, "" if n == 1 else "s")
cards = []
for pi, p in enumerate(parts):
    ts = [t for t in topics if t["part"] == p]
    dn = sum(t["status"] == "done" for t in ts)
    pct = 100 * dn // max(len(ts), 1)
    more = "".join(" · " + count(len(x), what) for x, what in (([r for r in reads if r["part"] == p], "long read"),
                                                               ([g for g in guides if g["part"] == p], "guide")) if x)
    b = [f"<h1>{esc(p)}</h1><p class='muted'>{dn} of {len(ts)} lessons written{more}"
         + (f" · <a href='../{syllabus[p]['url']}'>full syllabus ({syllabus[p]['count']} subtopics)</a>" if p in syllabus else "")
         + f"</p><div class='bar'><i style='width:{pct}%'></i></div>"]
    for s in sections_of[p]:
        b.append(f"<h2 id='{slug(s)}'>{esc(s)}</h2><ul class='rows'>")
        def topic_row(t):
            lab = {"done": "Done", "wip": "In progress", "up": "Upcoming"}[t["status"]]
            inner = f"<span class='n'>{t['id']}</span><span>{esc(t['task'])}</span><span class='b {t['status']}'>{lab}</span>"
            return (f"<li id='t{t['id']}'><a href='../{t['url']}'>{inner}</a></li>" if t["url"]
                    else f"<li id='t{t['id']}' class='up'><span>{inner}</span></li>")
        b += [topic_row(t) for t in topics_in(p, s, True)]  # first what the reader can open, then what is upcoming
        for r in reads_in(p, s):
            b.append(f"<li id='{r['id']}'><a href='../{r['url']}'><span class='n'>read</span><span>{esc(r['title'])}</span><span class='b'>Long read</span></a></li>")
        for g in guides_in(p, s):
            b.append(f"<li id='{g['id']}'><a href='../{g['url']}'><span class='n'>guide</span><span>{esc(g['title'])}</span><span class='b wip'>{len(g['sections'])} sections</span></a></li>")
        b += [topic_row(t) for t in topics_in(p, s, False)]
        b.append("</ul>")
    ex = [d for d in dives if d["part"] == p and not d["topic"]]
    if ex:
        b.append("<h2 id='deep-dives'>Deep dives</h2><ul class='rows'>")
        b += [f"<li><a href='../{d['url']}'>{esc(d['title'])}</a></li>" for d in ex]
        b.append("</ul>")
    prev = (parts[pi - 1], part_url[parts[pi - 1]]) if pi else None
    nxt = (parts[pi + 1], part_url[parts[pi + 1]]) if pi + 1 < len(parts) else None
    b.append(pn(prev, nxt, 1))
    write(part_url[p], page(p, "".join(b), 1, [("Home", "index.html"), (p, None)], url=part_url[p], source="content/todos.md",
                            desc=short(f"{plain_part(p)}: {len(ts)} topics in {len(sections_of[p])} sections. " + "; ".join(sections_of[p]))))
    cards.append(f"<a class='card' href='{part_url[p]}'><span class='ix'>part {pi + 1:02d}</span><h3>{esc(plain_part(p))}</h3>"
                 f"<div class='muted'>{dn} of {len(ts)} lessons written{more}</div><div class='bar'><i style='width:{pct}%'></i></div></a>")

# ---------------- home ----------------
tot, dn = len(topics), sum(t["status"] == "done" for t in topics)
# "Latest" is the lesson that was merged last (content/progress.json). On one day, the highest pull request is the newest;
# a lesson that is merged but has no number yet is newer still.
progress = json.load(open(os.path.join(SRC, "progress.json"), encoding="utf-8"))["topics"]


def merged_at(t):
    step = progress.get(str(t["id"]), {})
    return (step["merged"], step.get("pr") or 10 ** 9, t["id"]) if step.get("merged") else ("", 0, t["id"])


latest = max(done_pages, key=merged_at, default=None)
nxt_up = next((t for t in topics if t["status"] != "done"), None)
subs = sum(s["count"] for s in syllabus.values())
nx_link = f"{part_url[nxt_up['part']]}#t{nxt_up['id']}" if nxt_up else None
start = []
if done_pages:
    start.append(("Start at topic 1", done_pages[0]["url"]))
    start.append(("Latest: " + latest["task"], latest["url"]))
if nxt_up:
    start.append(("Up next: " + nxt_up["task"], nx_link))
start.append(("The knowledge graph", "graph.html"))
for g in guides:
    start.append((g["title"].split(":")[0] + " guide", g["url"]))
home = ["<section class='mast'><div class='l'>",
        "<h1 class='wordmark'>backprop<span>bytes</span></h1>",
        "<p class='tagline'>AI from zero to hero, one topic at a time. Each lesson climbs from a small example to interview questions and the research paper.</p>",
        "<div class='start'><b>getting started</b><ol>"
        + "".join(f"<li><span class='k'>{i + 1:02d}</span><a href='{u}'>{esc(n)}</a></li>" for i, (n, u) in enumerate(start))
        + "</ol></div></div>",
        f"<div class='win'><div class='tb'><i></i><i></i><i></i><span>curriculum — {tot} topics · {len(parts)} parts</span></div>"
        "<div class='cv'><canvas id='bg' aria-hidden='true'></canvas><a class='cap' href='graph.html'>fig. 00 — the curriculum as a graph ↗</a></div></div>",
        "</section><hr class='coral'>",
        f"<div class='band'><span><b>{len(parts)}</b>parts</span><span><b>{tot}</b>topics</span><span><b>{dn}</b>lessons written</span>"
        f"<span><b>{len(reads)}</b>long reads</span><span><b>{len(dives)}</b>deep dives</span>" + (f"<span><b>{subs:,}</b>subtopics</span>" if subs else "")
        + "<div class='bar'><i style='width:%d%%'></i></div></div>" % (100 * dn // max(tot, 1))]
if done_pages:
    home.append(f"<div class='chips' style='margin:18px var(--gutter) 0'><a class='pri' href='{done_pages[0]['url']}'>start learning</a>"
                "<a href='graph.html'>open the graph ↗</a></div>")
home.append("<section class='hsec' id='parts'><p class='lab'>01 / parts</p><div><h2>Twelve parts, <em>from Python to production.</em></h2>"
            f"<div class='grid'>{''.join(cards)}</div></div></section><script src='graph-data.js?v={V}'></script>")
write("index.html", page("Home", "".join(home), 0, toc=False, home=True, url="index.html",
                         desc=f"Learn AI from zero to hero, one topic at a time: {tot} topics in {len(parts)} parts, from Python to LLMs, agents "
                              "and MLOps. Each lesson climbs from a small example to the research paper."))

# ---------------- graph ----------------
gbody = ("<div class='gwrap'><div class='glegend'><h1>Knowledge graph</h1>Every part, section and page. Coloured dots are pages to read, grey dots are upcoming. "
         "Scroll to zoom, drag to move, click a dot to open it.<br>" + report_link("Knowledge graph", "graph.html", "tools/build.py") + "</div><div id='graph' role='img' aria-label='The curriculum as a graph. The curriculum list beside it holds the same pages as links.'></div></div>"
         f"<script src='graph-data.js?v={V}'></script><script src='assets/force-graph.min.js'></script><script src='graph.js?v={V}'></script>")
write("graph.html", page("Knowledge graph", gbody, 0, wide=True, url="graph.html",
                         desc="The whole BackpropBytes curriculum as one graph: every part, section and topic, and how they connect. Click a dot to open it."))

# ---------------- library ----------------
lib = ["<h1>Deep dives</h1><p class='muted'>The full study notes behind the lessons.</p>"]
for p in parts:
    ds = [d for d in dives if d["part"] == p]
    if not ds:
        continue
    lib.append(f"<h2 id='{part_slug[p]}'>{esc(p)}</h2><ul class='rows'>")
    for d in ds:
        tt = by_id[d["topic"]]["task"] if d["topic"] else ""
        lib.append(f"<li><a href='{d['url']}'><span>{esc(d['title'])}</span>" + (f"<span class='b up'>{esc(tt)}</span>" if tt else "") + "</a></li>")
    lib.append("</ul>")
write("library.html", page("Deep dives", "".join(lib), 0, [("Home", "index.html"), ("Deep dives", None)], url="library.html",
                           desc=f"{len(dives)} sets of full study notes behind the BackpropBytes lessons, sorted by part."))
write("reports.html", "<!doctype html><meta http-equiv='refresh' content='0;url=library.html'>")

# 404 page: GitHub Pages serves it at any missing address, so every link is pinned to the site root with <base>.
base = re.sub(r"^https?://[^/]+", "", json.load(open(os.path.join(SRC, "tree.json")))["site"]) or "/"
nf = page("Page not found", "<h1>Page not found</h1><p class='muted'>This address is not on the site. It may have moved when the "
          "curriculum was reorganised.</p><p>Try the search box at the top, or go to the <a href='index.html'>home page</a>, the "
          "<a href='index.html#parts'>twelve parts</a> or the <a href='library.html'>deep dives</a>.</p>",
          0, [("Home", "index.html"), ("Not found", None)], toc=False)
nf = nf.replace('<a class="skip" href="#main">skip to content</a>', "")  # "#main" would point at the home page under <base>
write("404.html", nf.replace('<meta charset="utf-8">', f'<meta charset="utf-8"><base href="{base}"><meta name="robots" content="noindex">', 1))

# ---------------- for search engines ----------------
write("sitemap.xml", '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
      + "".join("<url><loc>%s</loc></url>\n" % esc(SITE + ("" if u == "index.html" else u)) for u in published) + "</urlset>\n")
write("robots.txt", "User-agent: *\nAllow: /\n\nSitemap: %ssitemap.xml\n" % SITE)

write("style.css", CSS)
write("site.js", JS.replace("?v=BUILD", "?v=" + V))
write("graph.js", GRAPH_PAGE_JS)
pack_json = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"))
write("data.js", "var NAV=%s;" % pack_json(nav))  # every page loads this one, so it holds only the sidebar
write("graph-data.js", "var GRAPH=%s;" % pack_json(dict(nodes=gn, links=gl)))  # home page and graph.html
write("search.js", "var BBI=%s;" % pack_json(search_index(idx, bodies)) + SEARCH_JS)  # loaded when the reader starts to search
write("tree.json", json.dumps(T["tree"], ensure_ascii=False, indent=1))
write(".nojekyll", "")
import shutil
adir = os.path.join(os.path.dirname(os.path.abspath(SRC)), "assets")
if os.path.isdir(adir):
    shutil.copytree(adir, os.path.join(OUT, "assets"), dirs_exist_ok=True)
print(json.dumps({"parts": len(parts), "topics": tot, "done": dn, "topic_pages": len(done_pages),
                  "deep_dives": len(dives), "syllabus_parts": len(syllabus), "syllabus_subtopics": subs}))
