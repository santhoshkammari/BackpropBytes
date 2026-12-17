"""Build the "Zero to Hero AI" book pages into an already built site.

Usage: python tools/build_book.py content OUT_DIR   (run after tools/build.py)

Input:  content/book/chNN/_chapter.md   chapter intro + map
        content/book/chNN/MM-slug.md    one section page each
Output: OUT_DIR/book/index.html, book/chNN.html, book/chNN-MM-slug.html
It reuses the layout of a built depth-1 page (header, sidebar, search), adds the
book sections to search, and loads Mermaid (assets/mermaid.min.js) on book pages only.
"""
import glob, html, json, os, re, sys
import markdown

SRC, OUT = sys.argv[1], sys.argv[2]
BOOK = os.path.join(SRC, "book")
esc = html.escape

PARTS = [
    ("Foundations", [1, 2, 3]),
    ("Classical Machine Learning", [4, 5, 6]),
    ("Deep Learning", [7, 8, 9, 10]),
    ("Language & LLMs", [11, 12]),
    ("Probabilistic & Generative AI", [13, 14]),
    ("Production & Responsibility", [15, 16]),
]


def md_html(text):
    text = text.replace("<details>", '<details markdown="1">')
    return markdown.markdown(text, extensions=["fenced_code", "tables", "sane_lists", "md_in_html"])


# ---------- load chapters ----------
chapters = []
for d in sorted(glob.glob(os.path.join(BOOK, "ch[0-9][0-9]"))):
    n = int(os.path.basename(d)[2:])
    intro = open(os.path.join(d, "_chapter.md"), encoding="utf-8").read()
    m = re.search(r"^#\s+(.+)$", intro, re.M)
    full = m.group(1).strip() if m else "Chapter %d" % n
    short = re.sub(r"^Chapter\s+\d+:\s*", "", full)
    secs = []
    for f in sorted(glob.glob(os.path.join(d, "[0-9][0-9]-*.md"))):
        text = open(f, encoding="utf-8").read()
        t = re.search(r"^#\s+(.+)$", text, re.M)
        name = os.path.basename(f)[:-3]
        secs.append(dict(title=t.group(1).strip() if t else name, text=text,
                         url="book/ch%02d-%s.html" % (n, name)))
    chapters.append(dict(n=n, full=full, short=short, intro=intro, secs=secs, url="book/ch%02d.html" % n))
by_n = {c["n"]: c for c in chapters}

# ---------- page shell from a built depth-1 page ----------
shell_src = sorted(glob.glob(os.path.join(OUT, "learn", "*.html")))[0]
shell = open(shell_src, encoding="utf-8").read()
head, rest = shell.split("<main", 1)
tail = rest.split("</main>", 1)[1]
foot = re.search(r"<footer>.*?</footer>", rest, re.S)
footer = foot.group(0) if foot else ""

MERMAID = """<script src="../assets/mermaid.min.js"></script><script>(function(){
var b=document.querySelectorAll('pre > code.language-mermaid');if(!b.length||!window.mermaid)return;
b.forEach(function(c){var d=document.createElement('div');d.className='mermaid';d.textContent=c.textContent;c.parentNode.replaceWith(d)});
mermaid.initialize(window.BBMERMAID?window.BBMERMAID():{startOnLoad:false,securityLevel:'strict'});
mermaid.run({querySelector:'.mermaid'});})();</script>
<style>.mermaid{margin:1.2em 0;text-align:center;overflow-x:auto}.mermaid svg{max-width:100%;height:auto}
.bookgrid{list-style:none;padding:0;counter-reset:bg}.bookgrid li{margin:.45em 0;counter-increment:bg}.bookgrid li::before{content:counter(bg,decimal-leading-zero);color:var(--ink);font-size:12px;margin-right:12px}.bookgrid small{opacity:.7}</style>"""


def page(title, crumbs, body):
    h = re.sub(r"<title>.*?</title>", "<title>%s · BackpropBytes</title>" % esc(title), head, flags=re.S)
    cr = '<div class="crumb">' + " › ".join(
        '<a href="../%s">%s</a>' % (u, esc(n)) if u else esc(n) for n, u in crumbs) + "</div>"
    t = tail.replace("</body>", MERMAID + "</body>")
    return '%s<main id="main">%s%s%s</main>%s' % (h, cr, body, footer, t)


def pn(prev, nxt):
    a = '<a href="../%s"><small>← Previous</small>%s</a>' % (prev[1], esc(prev[0])) if prev else "<span style='flex:1'></span>"
    a += '<a class="nx" href="../%s"><small>Next →</small>%s</a>' % (nxt[1], esc(nxt[0])) if nxt else "<span style='flex:1'></span>"
    return '<nav class="pn">%s</nav>' % a


def write(rel, content):
    p = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)


NOTE = ("<p class='note'>From the <b>Zero to Hero AI</b> study book "
        "(<a href='https://github.com/santhoshkammari/zero-to-hero-ai'>zero-to-hero-ai</a>).</p>")

# ---------- book index ----------
b = ["<h1>Zero to Hero AI: the book</h1>",
     "<p>The full book, chapter by chapter: Python to LLMs and production. "
     "Every section page has an Idea, a Picture, the full notes, Recall questions and links to related topics.</p>"]
for pname, nums in PARTS:
    cs = [by_n[i] for i in nums if i in by_n]
    if not cs:
        continue
    b.append("<h2 id='%s'>%s</h2><ul class='rows'>" % (re.sub(r"[^a-z0-9]+", "-", pname.lower()).strip("-"), esc(pname)))
    for c in cs:
        b.append("<li><a href='../%s'><span>%s</span><span class='b up'>%d sections</span></a></li>"
                 % (c["url"], esc(c["full"]), len(c["secs"])))
    b.append("</ul>")
write("book/index.html", page("Zero to Hero AI book", [("Home", "index.html"), ("Book", None)], "".join(b)))

# ---------- chapter + section pages ----------
flat = [(s["title"], s["url"], c) for c in chapters for s in c["secs"]]
for ci, c in enumerate(chapters):
    body = re.sub(r"^#\s+.+\n", "", c["intro"], count=1)
    b = ["<h1>%s</h1>" % esc(c["full"]), NOTE, "<article>", md_html(body), "</article>",
         "<h2 id='sections'>Sections</h2><ol class='bookgrid'>"]
    b += ["<li><a href='../%s'>%s</a></li>" % (s["url"], esc(s["title"])) for s in c["secs"]]
    b.append("</ol>")
    prev = (chapters[ci - 1]["full"], chapters[ci - 1]["url"]) if ci else None
    nxt = (chapters[ci + 1]["full"], chapters[ci + 1]["url"]) if ci + 1 < len(chapters) else None
    b.append(pn(prev, nxt))
    write(c["url"], page(c["full"], [("Home", "index.html"), ("Book", "book/index.html"), (c["full"], None)], "".join(b)))

for i, (title, url, c) in enumerate(flat):
    s = next(x for x in c["secs"] if x["url"] == url)
    body = re.sub(r"^#\s+.+\n", "", s["text"], count=1)
    k = c["secs"].index(s) + 1
    b = ["<h1>%s</h1>" % esc(title),
         "<p class='muted'>%s · Section %d of %d</p>" % (esc(c["full"]), k, len(c["secs"])),
         "<article>", md_html(body), "</article>"]
    prev = (flat[i - 1][0], flat[i - 1][1]) if i else None
    nxt = (flat[i + 1][0], flat[i + 1][1]) if i + 1 < len(flat) else None
    b.append(pn(prev, nxt))
    write(url, page(title, [("Home", "index.html"), ("Book", "book/index.html"), (c["full"], c["url"]), (title, None)], "".join(b)))

# ---------- search: add book chapters and sections ----------
extra_idx = [[c["full"], "Book", c["url"], ""] for c in chapters]
extra_idx += [[t, "Book › " + c["short"], u, ""] for t, u, c in flat]
with open(os.path.join(OUT, "data.js"), "a", encoding="utf-8") as f:
    f.write("\nif(typeof IDX!=='undefined')IDX.push.apply(IDX,%s);" % json.dumps(extra_idx, ensure_ascii=False, separators=(",", ":")))

# ---------- top bar link to the book on every page ----------
n_links = 0
for p in glob.glob(os.path.join(OUT, "**", "*.html"), recursive=True):
    t = open(p, encoding="utf-8").read()
    if re.search(r'library\.html">[^<]*</a><a href="(?:\.\./)*book/index\.html">Book</a>', t):
        continue
    t2 = re.sub(r'(<a href="((?:\.\./)*)library\.html">[^<]*</a>)', r'\1<a href="\2book/index.html">Book</a>', t, count=1)
    if t2 != t:
        n_links += 1
        open(p, "w", encoding="utf-8").write(t2)

print(json.dumps({"book_chapters": len(chapters), "book_sections": len(flat), "pages_with_book_link": n_links}))
