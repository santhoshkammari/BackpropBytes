"""Build the repo deep dives (e.g. the vLLM architecture guide) into the site.

Usage: python tools/build_deepdives.py content OUT_DIR   (run AFTER tools/build.py)

Input:  content/deepdives/<name>/NN-slug.md   (00-*.md is the overview page)
Output: OUT_DIR/<name>/index.html             overview + list of sections
        OUT_DIR/<name>/NN-slug.html           one page per section, with prev/next
        OUT_DIR/<name>/all.html               every section stitched whole on one page

The page shell (header, sidebar, styles, scripts) is copied from a page that
tools/build.py already made, so deep dives always match the site layout.
```mermaid blocks are drawn in the browser by assets/mermaid.min.js (bundled, MIT).
"""
import glob, html, os, re, sys
import markdown

SRC, OUT = sys.argv[1], sys.argv[2]
esc = html.escape


def md_html(text):
    return markdown.markdown(text, extensions=["fenced_code", "tables", "sane_lists", "md_in_html", "toc"],
                             extension_configs={"toc": {"permalink": False}})


def find_shell():
    """Return (head, tail) around <main>...</main> from a depth-1 page with an on-this-page box."""
    for p in sorted(glob.glob(os.path.join(OUT, "learn", "*.html"))) + sorted(glob.glob(os.path.join(OUT, "*", "*.html"))):
        t = open(p, encoding="utf-8").read()
        m = re.search(r"<main[^>]*>", t)
        if 'data-root="../"' in t and '<aside id="toc">' in t and m:
            a, b = m.start(), t.index("</main>") + len("</main>")
            return t[:a], t[b:]
    sys.exit("build_deepdives: run tools/build.py first (no depth-1 page with a toc found)")


HEAD, TAIL = find_shell()
MERMAID = """<style>pre.mermaid{background:none;border:0;text-align:center;overflow-x:auto}
.dd-note{color:var(--mut);font-size:.85rem}</style>
<script src="../assets/mermaid.min.js"></script>
<script>(function(){var c=window.BBMERMAID?window.BBMERMAID():{securityLevel:'strict'};c.startOnLoad=true;mermaid.initialize(c)})();</script>"""


def mermaid_blocks(h):
    # fenced ```mermaid -> <pre class="mermaid"> (text stays escaped; mermaid reads textContent)
    return re.sub(r'<pre><code class="language-mermaid">(.*?)</code></pre>',
                  r'<pre class="mermaid">\1</pre>', h, flags=re.S)


def link_refs(h, href):
    # "§05" -> link to section 05, but not inside <pre> blocks
    parts = re.split(r"(<pre.*?</pre>)", h, flags=re.S)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"§(\d{2})", lambda m: f'<a href="{href(m.group(1))}">§{m.group(1)}</a>'
                          if href(m.group(1)) else m.group(0), parts[i])
    return "".join(parts)


def shell(title, body):
    head = re.sub(r"<title>.*?</title>", f"<title>{esc(title)} · BackpropBytes</title>", HEAD, count=1)
    tail = TAIL.replace("</body>", MERMAID + "</body>", 1)
    return head + '<main id="main">' + body + "<footer>backpropbytes · ai from zero to hero, one topic at a time.</footer></main>" + tail


def write(rel, content):
    p = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w", encoding="utf-8").write(content)


built = []
for ddir in sorted(glob.glob(os.path.join(SRC, "deepdives", "*"))):
    name = os.path.basename(ddir)
    files = sorted(glob.glob(os.path.join(ddir, "[0-9][0-9]-*.md")))
    if not files:
        continue
    secs = []
    for f in files:
        text = open(f, encoding="utf-8").read()
        num = os.path.basename(f)[:2]
        m = re.search(r"^#\s+(.+)$", text, re.M)
        secs.append(dict(num=num, slug=os.path.basename(f)[:-3], title=m.group(1).strip() if m else num, text=text))
    overview, sections = secs[0], secs[1:]
    guide = overview["title"]
    by_num = {s["num"]: s for s in sections}
    page_href = lambda n: (by_num[n]["slug"] + ".html") if n in by_num else None
    anchor_href = lambda n: ("#s" + n) if n in by_num else None
    crumb = lambda last: (f'<div class="crumb"><a href="../index.html">Home</a> › '
                          f'<a href="index.html">{esc(guide)}</a> › {esc(last)}</div>')

    # overview page
    rows = "".join(f"<li><a href='{s['slug']}.html'><span>{esc(s['title'])}</span></a></li>" for s in sections)
    body = (f'<div class="crumb"><a href="../index.html">Home</a> › {esc(guide)}</div>'
            + "<article>" + link_refs(mermaid_blocks(md_html(overview["text"])), page_href) + "</article>"
            + "<h2 id='sections'>All sections</h2><ul class='rows'>" + rows
            + "<li><a href='all.html'><span>The whole guide on one page</span></a></li></ul>")
    write(f"{name}/index.html", shell(guide, body))

    # one page per section
    for i, s in enumerate(sections):
        prev = (sections[i - 1]["title"], sections[i - 1]["slug"] + ".html") if i else (guide, "index.html")
        nxt = (sections[i + 1]["title"], sections[i + 1]["slug"] + ".html") if i + 1 < len(sections) else None
        pn = f'<nav class="pn"><a href="{prev[1]}"><small>← Previous</small>{esc(prev[0])}</a>'
        pn += (f'<a class="nx" href="{nxt[1]}"><small>Next →</small>{esc(nxt[0])}</a>' if nxt
               else "<span style='flex:1'></span>") + "</nav>"
        art = link_refs(mermaid_blocks(md_html(s["text"])), page_href)
        write(f"{name}/{s['slug']}.html", shell(s["title"], crumb(s["title"]) + "<article>" + art + "</article>" + pn))

    # everything stitched whole on one page: section titles become h2, their headings shift down one level
    out = [crumb("Whole guide"), f"<h1>{esc(guide)}: the whole guide</h1>",
           "<p class='dd-note'>Every section below is the full text, stitched in reading order.</p>"]
    for s in secs:
        h = mermaid_blocks(md_html(s["text"]))
        h = re.sub(r"<(/?)h([1-5])", lambda m: f"<{m.group(1)}h{int(m.group(2)) + 1}", h)
        h = re.sub(r"<h([3-6]) id=\"[^\"]*\"", r"<h\1", h)          # keep only section titles in the toc
        h = re.sub(r"<h2 id=\"[^\"]*\"", f'<h2 id="s{s["num"]}"', h, count=1)
        out.append("<article>" + link_refs(h, anchor_href) + "</article><hr>")
    write(f"{name}/all.html", shell(guide + ": whole guide", "".join(out)))
    built.append(dict(name=name, sections=len(sections)))

print({"deepdives": built})
