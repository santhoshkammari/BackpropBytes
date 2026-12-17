"""Build a static site from the zero-to-hero-ai study repo.

Usage: python3 -I build.py SRC_REPO OUT_DIR
Includes: todos.md curriculum (all parts, sections, tasks with status) and
each topic's report.md. Leaves out PDFs, notes/, saved HTML, interview files.
"""
import html, json, os, re, shutil, sys
import markdown

SRC, OUT = sys.argv[1], sys.argv[2]
REPO_URL = "https://github.com/santhoshkammari/backpropbytes"

def slug(s):
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s or "x"

CSS = """
:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#e5e5e5;--card:#fafafa;--acc:#2563eb;--ok:#16a34a;--up:#9ca3af}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--fg:#e6e6e6;--mut:#9aa0a6;--line:#2a2e36;--card:#161a20;--acc:#60a5fa;--ok:#4ade80;--up:#6b7280}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:860px;margin:0 auto;padding:20px 16px 60px}
header.top{border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg);z-index:5}
header.top div{max-width:860px;margin:0 auto;padding:10px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
header.top a{color:var(--fg);text-decoration:none;font-weight:600}
header.top input{margin-left:auto;padding:6px 10px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg);min-width:180px}
a{color:var(--acc)}h1{line-height:1.25}
.muted{color:var(--mut)}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px}
.card{border:1px solid var(--line);border-radius:12px;padding:14px;background:var(--card);text-decoration:none;color:var(--fg);display:block}
.card:hover{border-color:var(--acc)}.card h3{margin:0 0 6px;font-size:1.02rem}
.bar{height:6px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:8px}.bar i{display:block;height:100%;background:var(--ok)}
ul.tasks{list-style:none;padding:0;margin:0}ul.tasks li{padding:7px 0;border-bottom:1px solid var(--line);display:flex;gap:10px;align-items:baseline}
.b{font-size:.72rem;padding:1px 8px;border-radius:999px;white-space:nowrap;border:1px solid}
.b.done{color:var(--ok);border-color:var(--ok)}.b.up{color:var(--up);border-color:var(--up)}.b.wip{color:#d97706;border-color:#d97706}
article img{max-width:100%}article pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;overflow-x:auto;font-size:.88rem}
article code{font-size:.9em}article table{border-collapse:collapse;display:block;overflow-x:auto}
article th,article td{border:1px solid var(--line);padding:6px 10px}
article blockquote{border-left:3px solid var(--line);margin:0;padding:0 14px;color:var(--mut)}
.hidden{display:none!important}footer{margin-top:40px;color:var(--mut);font-size:.85rem}
"""

SEARCH_JS = """
<script>
(function(){var q=document.getElementById('q');if(!q)return;q.addEventListener('input',function(){
var v=q.value.toLowerCase();document.querySelectorAll('[data-s]').forEach(function(e){
e.classList.toggle('hidden',v&&e.getAttribute('data-s').indexOf(v)<0)})})})();
</script>"""

def page(title, body, depth=0, search=False):
    up = "../" * depth
    s = '<input id="q" placeholder="Filter this page…" aria-label="Filter">' if search else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} · BackpropBytes</title><link rel="stylesheet" href="{up}style.css"></head>
<body><header class="top"><div><a href="{up}index.html">BackpropBytes</a><a href="{up}reports.html" style="font-weight:400">All reports</a>{s}</div></header>
<main>{body}<footer>BackpropBytes · AI from zero to hero, one topic at a time.</footer></main>{SEARCH_JS if search else ""}</body></html>"""

# ---------- curriculum from todos.md ----------
parts = {}  # chapter -> section -> [(id, task, status)]
for line in open(os.path.join(SRC, "todos.md"), encoding="utf-8"):
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cells) != 5 or not cells[0].isdigit():
        continue
    tid, ch, sec, task, st = cells
    st = "done" if "Done" in st else ("wip" if "progress" in st.lower() else "up")
    parts.setdefault(ch, {}).setdefault(sec, []).append((int(tid), task, st))

# ---------- topic reports ----------
md = markdown.Markdown(extensions=["fenced_code", "tables", "toc", "sane_lists"])
PART_NAMES = {re.sub(r"^\d+\s+", "", ch): ch for ch in parts}
reports = []  # (chapter, folder, title, slug)
tdir = os.path.join(SRC, "topics")
for d in sorted(os.listdir(tdir)):
    p = os.path.join(tdir, d, "report.md")
    if not os.path.isfile(p):
        p = os.path.join(tdir, d, "report", "README.md")
    if not os.path.isfile(p):
        continue
    text = open(p, encoding="utf-8").read()
    m = re.search(r"^\*\*Part:\*\*\s*(.+)$", text, re.M | re.I)
    part = m.group(1).split(">")[0].strip() if m else ""
    if not part:
        part = ("Data Structures & Algorithms (Coding Interviews)" if "dsa" in d.lower()
                else "Large Language Models" if "vllm" in d.lower()
                else "Python & Scientific Computing")
    ch = PART_NAMES.get(part) or next((c for n, c in PART_NAMES.items() if part.lower() in n.lower()), list(parts)[0])
    t = re.search(r"^#\s+(.+)$", text, re.M)
    title = t.group(1).strip() if t else d
    s = slug(d)
    md.reset()
    body_html = md.convert(text)
    reports.append((ch, d, title, s))
    os.makedirs(os.path.join(OUT, "topics"), exist_ok=True)
    nav = f'<p class="muted"><a href="../parts/{slug(ch)}.html">← {html.escape(ch)}</a></p>'
    with open(os.path.join(OUT, "topics", s + ".html"), "w", encoding="utf-8") as f:
        f.write(page(title, nav + "<article>" + body_html + "</article>", 1))

# ---------- part pages ----------
os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
cards = []
tot_all = done_all = 0
for ch, secs in parts.items():
    rows = [r for v in secs.values() for r in v]
    tot, dn = len(rows), sum(r[2] == "done" for r in rows)
    tot_all += tot; done_all += dn
    reps = [r for r in reports if r[0] == ch]
    b = [f"<h1>{html.escape(ch)}</h1><p class='muted'>{dn} of {tot} topics done · {len(reps)} written reports</p>"]
    for sec, items in secs.items():
        b.append(f"<h2>{html.escape(sec)}</h2><ul class='tasks'>")
        for tid, task, st in items:
            lab = {"done": "Done", "wip": "In progress", "up": "Upcoming"}[st]
            b.append(f"<li data-s='{html.escape(task.lower())}'><span class='b {st}'>{lab}</span><span>{html.escape(task)}</span></li>")
        b.append("</ul>")
    if reps:
        b.append("<h2>Written reports</h2><ul class='tasks'>")
        for _, d, title, s in reps:
            b.append(f"<li data-s='{html.escape(title.lower())}'><a href='../topics/{s}.html'>{html.escape(title)}</a></li>")
        b.append("</ul>")
    with open(os.path.join(OUT, "parts", slug(ch) + ".html"), "w", encoding="utf-8") as f:
        f.write(page(ch, "".join(b), 1, search=True))
    pct = round(100 * dn / tot) if tot else 0
    cards.append(f"<a class='card' href='parts/{slug(ch)}.html' data-s='{html.escape(ch.lower())}'><h3>{html.escape(ch)}</h3>"
                 f"<div class='muted'>{dn}/{tot} done · {len(reps)} reports</div><div class='bar'><i style='width:{pct}%'></i></div></a>")

home = (f"<h1>BackpropBytes</h1><p class='muted'>A study map for AI, from Python internals to MLOps. "
        f"{done_all} of {tot_all} topics done, {len(reports)} written reports. Upcoming topics are shown as Upcoming.</p>"
        f"<div class='grid'>{''.join(cards)}</div>")
with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
    f.write(page("Home", home, 0, search=True))

allr = ["<h1>All written reports</h1><ul class='tasks'>"]
for ch, d, title, s in reports:
    allr.append(f"<li data-s='{html.escape((title + ' ' + ch).lower())}'><a href='topics/{s}.html'>{html.escape(title)}</a> <span class='muted'>· {html.escape(ch)}</span></li>")
allr.append("</ul>")
with open(os.path.join(OUT, "reports.html"), "w", encoding="utf-8") as f:
    f.write(page("All reports", "".join(allr), 0, search=True))
with open(os.path.join(OUT, "style.css"), "w") as f:
    f.write(CSS)
open(os.path.join(OUT, ".nojekyll"), "w").close()
print(json.dumps({"parts": len(parts), "tasks": tot_all, "done": done_all, "reports": len(reports)}))
