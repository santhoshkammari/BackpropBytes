"""Build the BackpropBytes static site.

Usage: python tools/build.py content OUT_DIR

Inputs (all under content/):
  todos.md          every topic: | ID | Part | Section | Task | Status |
  pages/NN.md       short topic page for topic ID NN, in TEMPLATE.md shape
  map.json          topic ID -> list of deep-dive folders in topics/
  topics/<folder>/  long deep-dive notes (report.md or report/README.md)
"""
import html, json, os, re, sys
import markdown

SRC, OUT = sys.argv[1], sys.argv[2]
esc = html.escape


def slug(s):
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower() or "x"


def md_html(text):
    text = text.replace("<details>", "<details markdown=\"1\">")
    return markdown.markdown(text, extensions=["fenced_code", "tables", "sane_lists", "md_in_html"])


def write(rel, content):
    p = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)


# ---------------- load data ----------------
topics = []  # dicts: id, part, section, task, status
for line in open(os.path.join(SRC, "todos.md"), encoding="utf-8"):
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) != 5 or not c[0].isdigit():
        continue
    st = "done" if "Done" in c[4] else ("wip" if "progress" in c[4].lower() else "up")
    topics.append(dict(id=int(c[0]), part=c[1], section=c[2], task=c[3], status=st))
by_id = {t["id"]: t for t in topics}
parts = []
for t in topics:
    if t["part"] not in parts:
        parts.append(t["part"])
part_slug = {p: slug(p) for p in parts}

mp = {}
mpath = os.path.join(SRC, "map.json")
if os.path.isfile(mpath):
    mp = {int(k): v for k, v in json.load(open(mpath)).items()}
folder_topic = {f: k for k, v in mp.items() for f in v}

# short topic pages
for t in topics:
    p = os.path.join(SRC, "pages", "%02d.md" % t["id"])
    t["page"] = open(p, encoding="utf-8").read() if os.path.isfile(p) else None
    t["url"] = "learn/%02d-%s.html" % (t["id"], slug(t["task"])) if t["page"] else None

# deep dives
dives = []  # dicts: folder, title, part, topic(id or None), url
tdir = os.path.join(SRC, "topics")
for d in sorted(os.listdir(tdir)):
    p = os.path.join(tdir, d, "report.md")
    if not os.path.isfile(p):
        p = os.path.join(tdir, d, "report", "README.md")
    if not os.path.isfile(p):
        continue
    text = open(p, encoding="utf-8").read()
    if len(text) < 500:
        continue  # empty placeholder, nothing to show yet
    m = re.search(r"^#\s+(.+)$", text, re.M)
    title = m.group(1).strip() if m else d
    tid = folder_topic.get(d)
    if tid:
        part = by_id[tid]["part"]
    else:
        pm = re.search(r"^\*\*Part:\*\*\s*(.+)$", text, re.M | re.I)
        name = pm.group(1).split(">")[0].strip().lower() if pm else ("large language models" if "vllm" in d else "")
        part = next((x for x in parts if name and name in x.lower()), parts[0])
    dives.append(dict(folder=d, title=title, part=part, topic=tid, text=text, url="topics/%s.html" % slug(d)))
dives_of = {}
for dv in dives:
    dives_of.setdefault(dv["topic"], []).append(dv)

done_pages = [t for t in topics if t["page"]]

# ---------------- layout ----------------
CSS = r"""
:root{--bg:#fff;--fg:#1c1c1e;--mut:#6b6b70;--line:#e6e6ea;--card:#f7f7f9;--acc:#2563eb;--ok:#16a34a;--up:#a1a1aa;--code:#f4f4f6}
@media (prefers-color-scheme:dark){:root{--bg:#0e1014;--fg:#e8e8ea;--mut:#9a9aa3;--line:#262a33;--card:#151820;--acc:#7aa7ff;--ok:#4ade80;--up:#5b5b66;--code:#141821}}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-text-size-adjust:100%}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
main{max-width:820px;margin:0 auto;padding:18px 16px 80px}
header.top{position:sticky;top:0;z-index:10;background:var(--bg);border-bottom:1px solid var(--line)}
header.top .in{max-width:820px;margin:0 auto;padding:10px 16px;display:flex;gap:14px;align-items:center}
header.top .brand{font-weight:700;color:var(--fg);white-space:nowrap}
header.top .links a{color:var(--mut);font-size:.92rem;margin-right:12px}
.sbox{position:relative;margin-left:auto;flex:1;max-width:320px}
.sbox input{width:100%;padding:7px 11px;border:1px solid var(--line);border-radius:10px;background:var(--card);color:var(--fg);font-size:.95rem}
.sres{position:absolute;right:0;left:0;top:40px;background:var(--bg);border:1px solid var(--line);border-radius:10px;max-height:60vh;overflow:auto;display:none;box-shadow:0 8px 24px rgba(0,0,0,.15)}
.sres a{display:block;padding:8px 12px;border-bottom:1px solid var(--line);color:var(--fg)}
.sres a small{display:block;color:var(--mut)}.sres a.up{opacity:.55}
@media (max-width:600px){header.top .links{display:none}.sbox{max-width:none}}
.crumb{font-size:.88rem;color:var(--mut);margin-bottom:6px}.crumb a{color:var(--mut)}
h1{line-height:1.25;margin:.2em 0 .4em}h2{margin-top:1.6em;font-size:1.2rem}
.muted{color:var(--mut)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}
.card{border:1px solid var(--line);border-radius:14px;padding:14px;background:var(--card);color:var(--fg);display:block}
.card:hover{border-color:var(--acc);text-decoration:none}.card h3{margin:0 0 4px;font-size:1rem}
.bar{height:6px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:8px}.bar i{display:block;height:100%;background:var(--ok)}
ul.rows{list-style:none;padding:0;margin:0}
ul.rows li{border-bottom:1px solid var(--line)}
ul.rows li>a,ul.rows li>span{display:flex;gap:10px;align-items:baseline;padding:9px 2px;color:var(--fg)}
ul.rows li>a:hover{background:var(--card);text-decoration:none}
ul.rows li.up>span{color:var(--mut)}
.n{color:var(--mut);font-variant-numeric:tabular-nums;min-width:2.2em;font-size:.85rem}
.b{font-size:.7rem;padding:1px 8px;border-radius:999px;border:1px solid;white-space:nowrap;margin-left:auto}
.b.done{color:var(--ok);border-color:var(--ok)}.b.up{color:var(--up);border-color:var(--up)}.b.wip{color:#d97706;border-color:#d97706}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 4px}.chips a{font-size:.85rem;border:1px solid var(--line);border-radius:999px;padding:3px 10px;color:var(--fg)}
article pre{background:var(--code);border:1px solid var(--line);border-radius:10px;padding:12px;overflow-x:auto;font-size:.86rem;line-height:1.45}
article code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.9em}
article table{border-collapse:collapse;display:block;overflow-x:auto}article th,article td{border:1px solid var(--line);padding:6px 10px}
article blockquote{border-left:3px solid var(--line);margin:0;padding:0 14px;color:var(--mut)}
article img{max-width:100%}
details{border:1px solid var(--line);border-radius:10px;padding:8px 12px;background:var(--card)}summary{cursor:pointer;font-weight:600}
.pn{display:flex;gap:10px;margin-top:34px}.pn a{flex:1;border:1px solid var(--line);border-radius:12px;padding:10px 12px;color:var(--fg)}
.pn a small{display:block;color:var(--mut)}.pn a.nx{text-align:right}.pn a:hover{border-color:var(--acc);text-decoration:none}
.note{border:1px solid var(--line);border-radius:12px;padding:10px 14px;background:var(--card);font-size:.92rem}
.hidden{display:none!important}
footer{margin-top:48px;color:var(--mut);font-size:.85rem;border-top:1px solid var(--line);padding-top:12px}
"""

JS = r"""
(function(){
var root=document.documentElement.getAttribute('data-root')||'';
var q=document.getElementById('q'),box=document.getElementById('sres');
function run(){var v=q.value.trim().toLowerCase();if(!v){box.style.display='none';return}
 var w=v.split(/\s+/),out=[];
 for(var i=0;i<IDX.length&&out.length<40;i++){var e=IDX[i],h=(e[0]+' '+e[1]).toLowerCase();
  if(w.every(function(x){return h.indexOf(x)>=0}))out.push(e)}
 box.innerHTML=out.length?out.map(function(e){var u=e[2]?root+e[2]:'';
  return (u?'<a href="'+u+'"':'<a class="up"')+'>'+e[0].replace(/</g,'&lt;')+'<small>'+e[1].replace(/</g,'&lt;')+(e[3]?' · '+e[3]:'')+'</small></a>'}).join('')
 :'<a class="up">No match</a>';box.style.display='block'}
q.addEventListener('input',run);q.addEventListener('focus',run);
document.addEventListener('click',function(ev){if(!ev.target.closest('.sbox'))box.style.display='none'});
document.addEventListener('keydown',function(ev){if(ev.key==='/'&&document.activeElement!==q){ev.preventDefault();q.focus()}
 if(ev.key==='Escape'){box.style.display='none';q.blur()}});
})();
"""

idx = []
for t in topics:
    idx.append([t["task"], t["part"] + " › " + t["section"], t["url"] or "parts/%s.html#t%d" % (part_slug[t["part"]], t["id"]),
                "" if t["page"] else "upcoming"])
for dv in dives:
    idx.append([dv["title"], dv["part"] + " › deep dive", dv["url"], ""])


def page(title, body, depth, crumbs=None):
    up = "../" * depth
    cr = ""
    if crumbs:
        cr = '<div class="crumb">' + " › ".join(
            '<a href="%s%s">%s</a>' % (up, u, esc(n)) if u else esc(n) for n, u in crumbs) + "</div>"
    return f"""<!doctype html><html lang="en" data-root="{up}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)} · BackpropBytes</title><link rel="stylesheet" href="{up}style.css"></head>
<body><header class="top"><div class="in"><a class="brand" href="{up}index.html">BackpropBytes</a>
<span class="links"><a href="{up}index.html#parts">Parts</a><a href="{up}library.html">Deep dives</a></span>
<div class="sbox"><input id="q" placeholder="Search topics  ( / )" aria-label="Search" autocomplete="off"><div class="sres" id="sres"></div></div></div></header>
<main>{cr}{body}<footer>BackpropBytes · AI from zero to hero, one topic at a time.</footer></main>
<script src="{up}search-index.js"></script><script src="{up}site.js"></script></body></html>"""


def pn(prev, nxt, depth):
    up = "../" * depth
    a = ""
    a += f'<a href="{up}{prev[1]}"><small>← Previous</small>{esc(prev[0])}</a>' if prev else "<span style='flex:1'></span>"
    a += f'<a class="nx" href="{up}{nxt[1]}"><small>Next →</small>{esc(nxt[0])}</a>' if nxt else "<span style='flex:1'></span>"
    return f'<nav class="pn">{a}</nav>'


# ---------------- topic pages ----------------
for i, t in enumerate(done_pages):
    body_md = re.sub(r"^#\s+.+\n", "", t["page"], count=1)
    ps = part_slug[t["part"]]
    b = [f"<h1>{esc(t['task'])}</h1><p class='muted'>Topic {t['id']} · {esc(t['section'])}</p>",
         "<article>" + md_html(body_md) + "</article>"]
    ds = dives_of.get(t["id"], [])
    if ds:
        b.append("<h2>Go deeper</h2><p class='muted'>Full study notes behind this page.</p><ul class='rows'>")
        b += [f"<li><a href='../{d['url']}'>{esc(d['title'])}</a></li>" for d in ds]
        b.append("</ul>")
    prev = (done_pages[i - 1]["task"], done_pages[i - 1]["url"]) if i else None
    nxt = (done_pages[i + 1]["task"], done_pages[i + 1]["url"]) if i + 1 < len(done_pages) else None
    b.append(pn(prev, nxt, 1))
    write(t["url"], page(t["task"], "".join(b), 1,
                         [("Home", "index.html"), (t["part"], "parts/%s.html" % ps), (t["section"], "parts/%s.html#%s" % (ps, slug(t["section"])))]))

# ---------------- deep-dive pages ----------------
for i, dv in enumerate(dives):
    crumbs = [("Home", "index.html"), (dv["part"], "parts/%s.html" % part_slug[dv["part"]])]
    head = ""
    if dv["topic"] and by_id[dv["topic"]]["url"]:
        tt = by_id[dv["topic"]]
        crumbs.append((tt["task"], tt["url"]))
        head = f"<p class='note'>Deep-dive notes for <a href='../{tt['url']}'>{esc(tt['task'])}</a>. Start there for the short version.</p>"
    sib = dives_of.get(dv["topic"], []) if dv["topic"] else [x for x in dives if x["part"] == dv["part"] and not x["topic"]]
    j = sib.index(dv)
    prev = (sib[j - 1]["title"], sib[j - 1]["url"]) if j else None
    nxt = (sib[j + 1]["title"], sib[j + 1]["url"]) if j + 1 < len(sib) else None
    write(dv["url"], page(dv["title"], head + "<article>" + md_html(dv["text"]) + "</article>" + pn(prev, nxt, 1), 1, crumbs))

# ---------------- part pages ----------------
cards = []
for pi, p in enumerate(parts):
    ts = [t for t in topics if t["part"] == p]
    dn = sum(t["status"] == "done" for t in ts)
    secs = []
    for t in ts:
        if t["section"] not in secs:
            secs.append(t["section"])
    b = [f"<h1>{esc(p)}</h1><p class='muted'>{dn} of {len(ts)} topics done</p>",
         "<div class='bar'><i style='width:%d%%'></i></div>" % (100 * dn // max(len(ts), 1))]
    b.append("<div class='chips'>" + "".join(f"<a href='#{slug(s)}'>{esc(s)}</a>" for s in secs) + "</div>")
    for s in secs:
        b.append(f"<h2 id='{slug(s)}'>{esc(s)}</h2><ul class='rows'>")
        for t in [x for x in ts if x["section"] == s]:
            lab = {"done": "Done", "wip": "In progress", "up": "Upcoming"}[t["status"]]
            inner = f"<span class='n'>{t['id']}</span><span>{esc(t['task'])}</span><span class='b {t['status']}'>{lab}</span>"
            if t["url"]:
                b.append(f"<li id='t{t['id']}'><a href='../{t['url']}'>{inner}</a></li>")
            else:
                b.append(f"<li id='t{t['id']}' class='up'><span>{inner}</span></li>")
        b.append("</ul>")
    extra = [d for d in dives if d["part"] == p and not d["topic"]]
    if extra:
        b.append("<h2 id='deep-dives'>Deep dives</h2><ul class='rows'>")
        b += [f"<li><a href='../{d['url']}'>{esc(d['title'])}</a></li>" for d in extra]
        b.append("</ul>")
    prev = (parts[pi - 1], "parts/%s.html" % part_slug[parts[pi - 1]]) if pi else None
    nxt = (parts[pi + 1], "parts/%s.html" % part_slug[parts[pi + 1]]) if pi + 1 < len(parts) else None
    b.append(pn(prev, nxt, 1))
    write("parts/%s.html" % part_slug[p], page(p, "".join(b), 1, [("Home", "index.html"), (p, None)]))
    first = next((t for t in ts if t["url"]), None)
    cards.append(f"<a class='card' href='parts/{part_slug[p]}.html'><h3>{esc(p)}</h3>"
                 f"<div class='muted'>{dn}/{len(ts)} done</div><div class='bar'><i style='width:{100 * dn // max(len(ts), 1)}%'></i></div></a>")

# ---------------- home ----------------
tot, dn = len(topics), sum(t["status"] == "done" for t in topics)
latest = done_pages[-1] if done_pages else None
nxt_up = next((t for t in topics if t["status"] != "done"), None)
home = [f"<h1>BackpropBytes</h1><p>AI from zero to hero, one topic at a time. Each topic is one short page: "
        f"the idea, a picture, a little code and three recall questions, with full notes behind it.</p>",
        f"<p class='muted'>{dn} of {tot} topics done across {len(parts)} parts.</p>",
        "<div class='bar'><i style='width:%d%%'></i></div>" % (100 * dn // max(tot, 1))]
if done_pages:
    home.append(f"<div class='chips'><a href='{done_pages[0]['url']}'>Start at topic 1</a>"
                f"<a href='{latest['url']}'>Latest: {esc(latest['task'])}</a>"
                + (f"<a href='parts/{part_slug[nxt_up['part']]}.html#t{nxt_up['id']}'>Up next: {esc(nxt_up['task'])}</a>" if nxt_up else "")
                + "</div>")
home.append(f"<h2 id='parts'>Parts</h2><div class='grid'>{''.join(cards)}</div>")
write("index.html", page("Home", "".join(home), 0))

# ---------------- library ----------------
lib = ["<h1>Deep dives</h1><p class='muted'>The full study notes behind the short topic pages.</p>"]
for p in parts:
    ds = [d for d in dives if d["part"] == p]
    if not ds:
        continue
    lib.append(f"<h2>{esc(p)}</h2><ul class='rows'>")
    for d in ds:
        tt = by_id[d["topic"]]["task"] if d["topic"] else ""
        lib.append(f"<li><a href='{d['url']}'><span>{esc(d['title'])}</span>"
                   + (f"<span class='b up'>{esc(tt)}</span>" if tt else "") + "</a></li>")
    lib.append("</ul>")
write("library.html", page("Deep dives", "".join(lib), 0, [("Home", "index.html"), ("Deep dives", None)]))
write("reports.html", "<!doctype html><meta http-equiv='refresh' content='0;url=library.html'>")

write("style.css", CSS)
write("site.js", JS)
write("search-index.js", "var IDX=" + json.dumps(idx, ensure_ascii=False, separators=(",", ":")) + ";")
write(".nojekyll", "")
print(json.dumps({"parts": len(parts), "topics": tot, "done": dn, "topic_pages": len(done_pages), "deep_dives": len(dives)}))
