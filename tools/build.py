"""Build the BackpropBytes static site.

Usage: python tools/build.py content OUT_DIR

Inputs (all under content/):
  todos.md           every topic: | ID | Part | Section | Task | Status |
  pages/NN.md        short topic page for topic ID NN, in TEMPLATE.md shape
  map.json           topic ID -> list of deep-dive folders in topics/
  topics/<folder>/   long deep-dive notes (report.md or report/README.md)
  syllabus/NN.md     full syllabus outline for part NN
  nav-extra.json     optional: extra sidebar sections, list of
                     {"title": str, "url": str, "items": [{"title": str, "url": str}]}
                     (urls relative to the site root)
"""
import html, json, os, re, sys
import markdown
import time
# Version tag added to our CSS/JS links so browsers fetch new files after each deploy.
V = (os.environ.get('GITHUB_SHA') or str(int(time.time())))[:10]

SRC, OUT = sys.argv[1], sys.argv[2]
esc = html.escape


def slug(s):
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower() or "x"


def md_html(text):
    text = text.replace("<details>", '<details markdown="1">')
    return markdown.markdown(text, extensions=["fenced_code", "tables", "sane_lists", "md_in_html", "toc"],
                             extension_configs={"toc": {"permalink": False}})


def write(rel, content):
    p = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)


# ---------------- load data ----------------
topics = []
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
part_url = {p: "parts/%s.html" % part_slug[p] for p in parts}
sections_of = {p: [] for p in parts}
for t in topics:
    if t["section"] not in sections_of[t["part"]]:
        sections_of[t["part"]].append(t["section"])

mp = {}
if os.path.isfile(os.path.join(SRC, "map.json")):
    mp = {int(k): v for k, v in json.load(open(os.path.join(SRC, "map.json"))).items()}
folder_topic = {f: k for k, v in mp.items() for f in v}

for t in topics:
    p = os.path.join(SRC, "pages", "%02d.md" % t["id"])
    t["page"] = open(p, encoding="utf-8").read() if os.path.isfile(p) else None
    t["url"] = "learn/%02d-%s.html" % (t["id"], slug(t["task"])) if t["page"] else None
done_pages = [t for t in topics if t["page"]]

dives = []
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

syllabus = {}
for p in parts:
    f = os.path.join(SRC, "syllabus", p[:2] + ".md")
    if os.path.isfile(f):
        txt = open(f, encoding="utf-8").read()
        n = re.search(r"^(\d+) topics", txt, re.M)
        syllabus[p] = dict(text=txt, count=int(n.group(1)) if n else 0, url="syllabus/%s.html" % part_slug[p])

extra = []
if os.path.isfile(os.path.join(SRC, "nav-extra.json")):
    extra = json.load(open(os.path.join(SRC, "nav-extra.json")))

# ---------------- client data ----------------
nav = []
for p in parts:
    secs = []
    for s in sections_of[p]:
        secs.append([s, [[t["id"], t["task"], t["url"] or "", t["status"]] for t in topics if t["part"] == p and t["section"] == s]])
    nav.append(dict(t=p, u=part_url[p], y=syllabus.get(p, {}).get("url", ""), s=secs))
nav_extra = [dict(t=e.get("title", ""), u=e.get("url", ""), i=[[x.get("title", ""), x.get("url", "")] for x in e.get("items", [])]) for e in extra]

idx = [[t["task"], t["part"] + " › " + t["section"], t["url"] or "%s#t%d" % (part_url[t["part"]], t["id"]),
        "" if t["page"] else "upcoming"] for t in topics]
idx += [[dv["title"], dv["part"] + " › deep dive", dv["url"], ""] for dv in dives]
for e in extra:
    idx += [[x.get("title", ""), e.get("title", ""), x.get("url", ""), ""] for x in e.get("items", [])]

# graph: root -> parts -> sections -> topics, plus "next topic" links inside a section
gn, gl = [dict(id="root", n="BackpropBytes", g=0, k=0, u="index.html")], []
for pi, p in enumerate(parts, 1):
    gn.append(dict(id="p%d" % pi, n=p, g=pi, k=1, u=part_url[p]))
    gl.append(["root", "p%d" % pi])
    for si, s in enumerate(sections_of[p]):
        sid = "s%d_%d" % (pi, si)
        gn.append(dict(id=sid, n=s, g=pi, k=2, u="%s#%s" % (part_url[p], slug(s))))
        gl.append(["p%d" % pi, sid])
        prev = None
        for t in [x for x in topics if x["part"] == p and x["section"] == s]:
            tid = "t%d" % t["id"]
            gn.append(dict(id=tid, n=t["task"], g=pi, k=3, d=1 if t["page"] else 0, u=t["url"] or "%s#t%d" % (part_url[p], t["id"])))
            gl.append([sid, tid])
            if prev:
                gl.append([prev, tid, 1])
            prev = tid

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
 --gutter:clamp(16px,3.5vw,48px);--rule:#f87f4a;--accent:#fe8719;--on-accent:#140504;
 --bg:#0c0e12;--fg:#ebdbb2;--mut:#928374;--faint:#1a1e24;--band:#13161c;--mark:#2c323c;--ink:#f87f4a;--ok:#b8bb26;
 --selection:rgba(196,111,230,.28);--dots:rgba(255,255,255,.04);--glow1:rgba(254,135,25,.06);--glow2:rgba(69,133,136,.05);
 --line:var(--faint);--card:var(--band);--side:var(--bg);--acc:var(--ink);--accbg:rgba(248,127,74,.08);--up:var(--mut);--code:var(--band);color-scheme:dark}
:root[data-theme="light"]{--bg:#f4eee2;--fg:#282828;--mut:#665c54;--faint:#e3dbc9;--band:#ded5c2;--mark:#bdae93;--ink:#9d3c13;--ok:#5f5c0b;
 --selection:rgba(120,90,255,.28);--dots:rgba(0,0,0,.05);--glow1:rgba(254,135,25,.04);--glow2:rgba(69,133,136,.04);--accbg:rgba(248,127,74,.12);color-scheme:light}
*,*::before,*::after{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:76px}
body{margin:0;background:var(--bg);color:var(--fg);font:400 15px/1.6 var(--mono);-webkit-font-smoothing:antialiased;-webkit-text-size-adjust:100%;transition:background-color .3s,color .3s}
body::before{content:"";position:fixed;inset:0;z-index:-1;pointer-events:none;
 background:radial-gradient(900px circle at 75% 25%,var(--glow1),transparent 70%),radial-gradient(800px circle at 25% 75%,var(--glow2),transparent 70%),radial-gradient(var(--dots) 1px,transparent 1px) 0 0/24px 24px}
::selection{background:var(--selection);color:var(--fg)}
:focus-visible{outline:2px solid var(--rule);outline-offset:3px;border-radius:2px}
a{color:inherit;text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:.22em;transition:color .18s,text-decoration-color .18s}
a:hover{color:var(--ink);text-decoration-color:var(--rule)}
.skip{position:absolute;left:-999px;top:8px;z-index:50;background:var(--accent);color:var(--on-accent);padding:6px 12px;border-radius:999px}.skip:focus{left:12px}
/* header */
header.top{position:sticky;top:0;z-index:30;background:color-mix(in srgb,var(--bg) 82%,transparent);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);border-bottom:1px solid var(--faint)}
header.top .in{height:60px;padding:0 var(--gutter);display:flex;gap:20px;align-items:center}
.brand{font:400 28px/1 var(--serif);letter-spacing:-.02em;color:var(--fg);white-space:nowrap;text-decoration:none}.brand span{color:var(--rule)}.brand:hover{color:var(--fg)}
.tlinks{display:flex;gap:18px;text-transform:lowercase;font-size:14px}.tlinks a{color:var(--fg)}
.menu{display:none;background:none;border:1px solid var(--mark);color:var(--fg);border-radius:6px;padding:4px 10px;font:inherit;cursor:pointer}
.sbox{position:relative;margin-left:auto;width:320px;max-width:44vw}
.sbox input{width:100%;padding:8px 14px;border:1px solid var(--mark);border-radius:999px;background:var(--band);color:var(--fg);font:400 13px var(--mono)}
.sbox input::placeholder{color:var(--mut)}
.sres{position:absolute;right:0;left:0;top:44px;background:var(--bg);border:1px solid var(--mark);border-radius:8px;max-height:65vh;overflow:auto;display:none;box-shadow:0 12px 36px rgba(0,0,0,.45)}
.sres a{display:block;padding:9px 14px;border-bottom:1px solid var(--faint);color:var(--fg);text-decoration:none;font-size:13px}.sres a:hover{background:var(--band);color:var(--ink)}
.sres a small{display:block;color:var(--mut);font-size:11.5px}.sres a.up{opacity:.6}
.theme{flex:0 0 34px;width:34px;height:34px;border-radius:50%;border:1px solid var(--fg);background:none;cursor:pointer;display:grid;place-items:center;padding:0}
.theme i{width:14px;height:14px;border-radius:50%;border:1px solid var(--fg);background:linear-gradient(90deg,var(--fg) 50%,transparent 50%);transition:transform .5s cubic-bezier(.6,0,.2,1)}
:root[data-theme="dark"] .theme i{transform:rotate(180deg)}
/* layout */
.layout{display:grid;grid-template-columns:290px minmax(0,1fr) 220px;min-height:calc(100vh - 60px)}
#side{position:sticky;top:60px;height:calc(100vh - 60px);overflow:auto;border-right:1px solid var(--faint);padding:16px 10px 48px 14px;font-size:13px}
#side .tools{display:flex;gap:6px;padding:0 4px 12px;flex-wrap:wrap}
#side .tools a,#side .tools label{font-size:11.5px;border:1px solid var(--mark);border-radius:999px;padding:3px 10px;color:var(--fg);cursor:pointer;user-select:none;text-decoration:none;text-transform:lowercase}
#side .tools a:hover{border-color:var(--rule);color:var(--ink)}#side .tools input{vertical-align:-2px;margin:0 5px 0 0;accent-color:var(--rule)}
#side .grp{margin:16px 6px 6px;font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--mut)}
#side .grp::before{content:"";display:inline-block;width:18px;height:3px;background:var(--rule);vertical-align:middle;margin-right:10px}
#side details{margin:1px 0}#side summary{list-style:none;cursor:pointer;padding:5px 8px;border-radius:4px;display:flex;gap:6px;align-items:baseline}
#side summary::-webkit-details-marker{display:none}#side summary:hover{background:var(--band)}
#side summary::before{content:"+";color:var(--rule);display:inline-block;width:12px;flex:0 0 12px}#side details[open]>summary::before{content:"−"}
#side .pt{font-weight:500}#side .cnt{margin-left:auto;font-size:11px;color:var(--mut);font-variant-numeric:tabular-nums}
#side .sec{margin-left:12px;border-left:1px solid var(--faint);padding-left:4px}
#side .sec summary{color:var(--mut);font-size:12.5px}
#side ul{list-style:none;margin:0 0 4px 14px;padding:0;border-left:1px solid var(--faint)}
#side li a,#side li span,#side a.lk{display:block;padding:3px 8px 3px 10px;border-radius:4px;color:var(--fg);font-size:12.5px;line-height:1.45;text-decoration:none}
#side li span{color:var(--mut)}#side li a:hover,#side a.lk:hover{background:var(--band);color:var(--ink)}
#side .cur{background:var(--accbg)!important;color:var(--ink)!important;box-shadow:inset 2px 0 0 var(--rule)}
#side .dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--ok);margin-right:7px;vertical-align:1px}
#side.doneonly li.up{display:none}
main{padding:28px clamp(18px,3vw,44px) 88px;min-width:0;max-width:900px;width:100%;justify-self:center}
main.home{max-width:none;padding:0 0 88px}
#toc{position:sticky;top:60px;height:calc(100vh - 60px);overflow:auto;padding:30px 16px;font-size:12px}
#toc b{display:block;color:var(--mut);font-size:11px;font-weight:400;text-transform:uppercase;letter-spacing:.06em;margin-bottom:10px}
#toc b::before{content:"";display:inline-block;width:18px;height:3px;background:var(--rule);vertical-align:middle;margin-right:10px}
#toc a{display:block;color:var(--mut);padding:3px 0 3px 12px;border-left:1px solid var(--faint);text-decoration:none;line-height:1.45}#toc a.l3{padding-left:22px}
#toc a:hover{color:var(--fg)}#toc a.on{color:var(--ink);border-left:2px solid var(--rule)}
.layout.notoc{grid-template-columns:290px minmax(0,1fr)}
@media (max-width:1150px){.layout,.layout.notoc{grid-template-columns:270px minmax(0,1fr)}#toc{display:none}}
@media (max-width:860px){.layout{display:block}.menu{display:block}.tlinks{display:none}.sbox{max-width:none;flex:1}
 #side{position:fixed;left:0;top:60px;width:86vw;max-width:330px;z-index:25;background:var(--bg);transform:translateX(-105%);transition:transform .2s;box-shadow:0 0 40px rgba(0,0,0,.45)}
 body.navopen #side{transform:none}main{padding:20px 16px 72px}}
@media (max-width:520px){header.top .in{height:54px;gap:12px}.brand{font-size:22px}.theme{flex-basis:30px;width:30px;height:30px}}
/* type */
.crumb{font-size:12px;color:var(--mut);margin-bottom:10px;text-transform:lowercase}.crumb a{color:var(--mut)}
h1{font:400 clamp(36px,4.4vw,58px)/1.05 var(--serif);letter-spacing:-.025em;margin:.1em 0 .35em;overflow-wrap:anywhere}
h2{font:400 clamp(26px,2.8vw,36px)/1.1 var(--serif);letter-spacing:-.02em;margin:1.6em 0 .5em;overflow-wrap:anywhere}
h2::before{content:"";display:block;width:18px;height:3px;background:var(--rule);margin-bottom:14px}
h3{font:500 13px/1.4 var(--mono);text-transform:uppercase;letter-spacing:.05em;color:var(--ink);margin:1.9em 0 .6em}
h4,h5,h6{font:500 14px/1.4 var(--mono);margin:1.5em 0 .5em}
h1 em,h2 em{color:var(--mut)}
p,li{max-width:76ch}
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
article{font-size:15px;line-height:1.7}
article pre{background:var(--band);border:1px solid var(--faint);border-radius:6px;padding:14px 16px;overflow-x:auto;font-size:13px;line-height:1.5}
article code{font-family:var(--mono);font-size:.92em}article :not(pre)>code{background:var(--faint);padding:1px 5px;border-radius:3px}
article table{border-collapse:collapse;display:block;overflow-x:auto;font-size:13px}article th,article td{border:1px solid var(--faint);padding:7px 11px;text-align:left}
article th{background:var(--band);font-weight:500;color:var(--ink);text-transform:uppercase;font-size:11.5px;letter-spacing:.05em}
article blockquote{border-left:3px solid var(--rule);margin:0;padding:2px 16px;color:var(--mut)}article img{max-width:100%;border-radius:6px}
article.syl ul{padding-left:20px}article.syl li{margin:2px 0}
article details,details.ans{background:var(--band);border:1px solid var(--faint);border-radius:6px;padding:0 18px;margin:12px 0}
article details[open],details.ans[open]{border-color:var(--mark);padding-bottom:12px}
article summary,details.ans summary{cursor:pointer;font-weight:500;list-style:none;display:flex;justify-content:space-between;gap:12px;padding:14px 0;font-size:14px}
summary{cursor:pointer}
article summary::-webkit-details-marker{display:none}
article summary::after,details.ans summary::after{content:"+";color:var(--rule);font-size:16px}
article details[open]>summary::after,details.ans[open]>summary::after{content:"−"}
article details[open]>summary{border-bottom:1px solid var(--faint);margin-bottom:10px}
.pn{display:flex;gap:16px;margin-top:48px}.pn a{flex:1;border:1px solid var(--faint);border-radius:6px;padding:12px 16px;color:var(--fg);background:var(--band);text-decoration:none;font-size:14px}
.pn a small{display:block;color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px}.pn a.nx{text-align:right}.pn a:hover{border-color:var(--mark);color:var(--ink)}
.mermaid,pre.mermaid{background:none!important;border:0!important}
/* home */
.mast{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:clamp(20px,3vw,48px);padding:clamp(18px,3vw,40px) var(--gutter) 28px}
.mast>*{min-width:0}.mast .l{display:flex;flex-direction:column;container-type:inline-size}
.wordmark{margin:0 0 0 -.04em;font:400 clamp(56px,7vw,116px)/.85 var(--serif);letter-spacing:-.035em;font-size:clamp(44px,17cqi,116px);white-space:nowrap}
.wordmark span{font-style:italic;color:var(--rule)}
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
.glegend b{display:block;font:400 26px/1.1 var(--serif);color:var(--fg);margin-bottom:6px}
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
window.BBMERMAID=function(){var d=th()==='dark';return {startOnLoad:false,securityLevel:'strict',theme:'base',flowchart:{useMaxWidth:true},
 themeVariables:{fontFamily:'"IBM Plex Mono",ui-monospace,monospace',fontSize:'13px',darkMode:d,background:d?'#0c0e12':'#f4eee2',
 primaryColor:d?'#13161c':'#ded5c2',primaryTextColor:d?'#ebdbb2':'#282828',primaryBorderColor:d?'#2c323c':'#bdae93',
 secondaryColor:d?'#1a1e24':'#e3dbc9',tertiaryColor:d?'#13161c':'#ece4d4',lineColor:d?'#928374':'#665c54',textColor:d?'#ebdbb2':'#282828',
 mainBkg:d?'#13161c':'#ded5c2',nodeBorder:d?'#2c323c':'#bdae93',clusterBkg:d?'#101318':'#ece4d4',clusterBorder:d?'#2c323c':'#bdae93',
 edgeLabelBackground:d?'#0c0e12':'#f4eee2',actorBkg:d?'#13161c':'#ded5c2',actorBorder:'#f87f4a',noteBkgColor:d?'#1a1e24':'#e3dbc9',noteTextColor:d?'#ebdbb2':'#282828'}}};
var here=location.pathname.replace(/\/index\.html$/,'/');
function abs(u){var a=document.createElement('a');a.href=root+u;return a.pathname.replace(/\/index\.html$/,'/')}
function e(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;')}
/* ---- sidebar ---- */
var side=document.getElementById('side');
if(side){
 var h='<div class="tools"><a href="'+root+'index.html">Home</a><a href="'+root+'graph.html">Knowledge graph</a><a href="'+root+'library.html">Deep dives</a>'+
  '<label><input type="checkbox" id="donly">Done only</label></div><div class="grp">Curriculum</div>';
 NAV.forEach(function(p){var dn=0,tot=0,cur=abs(p.u)===here||(p.y&&abs(p.y)===here),secs='';
  p.s.forEach(function(s){var items='',open=false;
   s[1].forEach(function(t){tot++;if(t[3]==='done')dn++;
    if(t[2]){var c=abs(t[2])===here;if(c){open=true;cur=true}
     items+='<li><a href="'+root+t[2]+'"'+(c?' class="cur" aria-current="page"':'')+'><i class="dot"></i>'+e(t[1])+'</a></li>'}
    else items+='<li class="up"><span>'+e(t[1])+'</span></li>'});
   secs+='<details class="sec"'+(open?' open':'')+'><summary>'+e(s[0])+'</summary><ul>'+items+'</ul></details>'});
  h+='<details'+(cur?' open':'')+'><summary><span class="pt">'+e(p.t)+'</span><span class="cnt">'+dn+'/'+tot+'</span></summary>'+
   '<div class="sec"><a class="lk'+(abs(p.u)===here?' cur':'')+'" href="'+root+p.u+'">Overview</a>'+(p.y?'<a class="lk'+(abs(p.y)===here?' cur':'')+'" href="'+root+p.y+'">Full syllabus</a>':'')+'</div>'+secs+'</details>'});
 if(NAVX.length){h+='<div class="grp">More</div>';NAVX.forEach(function(x){var cur=x.u&&abs(x.u)===here,li='';
  x.i.forEach(function(it){var c=abs(it[1])===here;if(c)cur=true;li+='<li><a href="'+root+it[1]+'"'+(c?' class="cur"':'')+'>'+e(it[0])+'</a></li>'});
  h+='<details'+(cur?' open':'')+'><summary><span class="pt">'+e(x.t)+'</span></summary><div class="sec">'+(x.u?'<a class="lk" href="'+root+x.u+'">Overview</a>':'')+'</div>'+(li?'<ul>'+li+'</ul>':'')+'</details>'})}
 side.innerHTML=h;
 var d=document.getElementById('donly');try{d.checked=localStorage.getItem('bb-donly')==='1'}catch(x){}side.classList.toggle('doneonly',d.checked);
 d.addEventListener('change',function(){try{localStorage.setItem('bb-donly',d.checked?'1':'0')}catch(x){}side.classList.toggle('doneonly',d.checked)});
 var c=side.querySelector('.cur');if(c)c.scrollIntoView({block:'center'});
 var m=document.getElementById('menu');if(m)m.addEventListener('click',function(){document.body.classList.toggle('navopen')});
 side.addEventListener('click',function(ev){if(ev.target.closest('a'))document.body.classList.remove('navopen')});
}
/* ---- on this page ---- */
var toc=document.getElementById('toc');
if(toc){var hs=[].slice.call(document.querySelectorAll('main h2[id], main h3[id]'));
 if(hs.length>1){toc.innerHTML='<b>On this page</b>'+hs.map(function(x){return '<a class="'+(x.tagName==='H3'?'l3':'')+'" href="#'+x.id+'">'+e(x.textContent)+'</a>'}).join('');
  var ls=toc.querySelectorAll('a');addEventListener('scroll',function(){var k=0;hs.forEach(function(x,i){if(x.getBoundingClientRect().top<120)k=i});
   ls.forEach(function(a,i){a.classList.toggle('on',i===k)})},{passive:true})}}
/* ---- search ---- */
var q=document.getElementById('q'),box=document.getElementById('sres');
function run(){var v=q.value.trim().toLowerCase();if(!v){box.style.display='none';return}
 var w=v.split(/\s+/),out=[];
 for(var i=0;i<IDX.length&&out.length<40;i++){var x=IDX[i],s=(x[0]+' '+x[1]).toLowerCase();if(w.every(function(y){return s.indexOf(y)>=0}))out.push(x)}
 box.innerHTML=out.length?out.map(function(x){return '<a href="'+root+x[2]+'"'+(x[3]?' class="up"':'')+'>'+e(x[0])+'<small>'+e(x[1])+(x[3]?' · '+x[3]:'')+'</small></a>'}).join(''):'<a class="up">No match</a>';
 box.style.display='block'}
if(q){q.addEventListener('input',run);q.addEventListener('focus',run);
 q.addEventListener('keydown',function(ev){if(ev.key==='Enter'){var a=box.querySelector('a[href]');if(a)location.href=a.href}});
 document.addEventListener('click',function(ev){if(!ev.target.closest('.sbox'))box.style.display='none'});
 document.addEventListener('keydown',function(ev){if(ev.key==='/'&&document.activeElement!==q){ev.preventDefault();q.focus()}if(ev.key==='Escape'){box.style.display='none';q.blur()}})}
/* ---- hero background graph ---- */
var cv=document.getElementById('bg');
var cx0=cv&&cv.getContext&&cv.getContext('2d');
if(cx0&&window.GRAPH){var cx=cx0,W,H,dpr=window.devicePixelRatio||1,P=[],L=[];
 var nodes=GRAPH.nodes.filter(function(n){return n.k<3||n.d});var ix={};nodes.forEach(function(n,i){ix[n.id]=i});
 GRAPH.links.forEach(function(l){if(l[0] in ix&&l[1] in ix)L.push([ix[l[0]],ix[l[1]]])});
 var K=1;function size(){W=cv.clientWidth;H=cv.clientHeight;K=Math.min(1,Math.sqrt(W*H)/520);cv.width=W*dpr;cv.height=H*dpr;cx.setTransform(dpr,0,0,dpr,0,0)}size();addEventListener('resize',size);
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
  if(!still)requestAnimationFrame(step)}
 var still=matchMedia('(prefers-reduced-motion: reduce)').matches;if(still){for(var s=0;s<300;s++)step()}else step()}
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
var G=ForceGraph()(el).graphData(data).backgroundColor('rgba(0,0,0,0)')
 .nodeRelSize(3).nodeVal(function(n){return [14,7,3,1][n.k]})
 .nodeColor(function(n){var d=dark(),pal=d?PD:PL,c=pal[(n.g||0)%pal.length];return n.k===3&&!n.d?(d?'#2c323c':'#bdae93'):c})
 .nodeLabel(function(n){return n.n+(n.k===3?(n.d?' · done':' · upcoming'):'')})
 .linkColor(function(l){var d=dark();return l.seq?(d?'rgba(235,219,178,.06)':'rgba(40,40,40,.07)'):(d?'rgba(248,127,74,.20)':'rgba(157,60,19,.20)')})
 .onNodeClick(function(n){location.href=root+n.u})
 .nodeCanvasObjectMode(function(){return 'after'})
 .nodeCanvasObject(function(n,ctx,s){if(n.k>1&&s<2.2)return;if(n.k===3&&s<4)return;var f=(n.k===0?20:n.k===1?15:n.k===2?9:8)/s;
  ctx.font=(n.k<2?f+'px "Instrument Serif", Georgia, serif':f+'px "IBM Plex Mono", ui-monospace, monospace');ctx.textAlign='center';
  ctx.fillStyle=dark()?'#ebdbb2':'#282828';ctx.globalAlpha=n.k===3&&!n.d?.45:.92;
  ctx.fillText(n.n.length>34?n.n.slice(0,32)+'…':n.n,n.x,n.y+(n.k===0?14:n.k===1?10:7)/Math.sqrt(s)+f);ctx.globalAlpha=1});
G.d3Force('charge').strength(-26);G.d3Force('link').distance(function(l){var k=l.source.k;return k===0?120:k===1?55:18});
function fit(){G.width(el.clientWidth).height(el.clientHeight)}fit();addEventListener('resize',fit);
document.addEventListener('bb-theme',function(){G.nodeColor(G.nodeColor()).linkColor(G.linkColor())});
setTimeout(function(){G.zoomToFit(600,40)},1800);
}
if(typeof GRAPH!=='undefined')bbGraphStart();else document.addEventListener('DOMContentLoaded',bbGraphStart);
"""


def page(title, body, depth, crumbs=None, toc=True, wide=False, home=False):
    up = "../" * depth
    cls = ' class="home"' if home else ""
    cr = ""
    if crumbs:
        cr = '<div class="crumb">' + " › ".join(
            '<a href="%s%s">%s</a>' % (up, u, esc(n)) if u else esc(n) for n, u in crumbs) + "</div>"
    main = f'<main id="main" style="max-width:none;padding:0">{body}</main>' if wide else \
        f'<main id="main"{cls}>{cr}{body}<footer>backpropbytes · ai from zero to hero, one topic at a time.</footer></main>'
    return f"""<!doctype html><html lang="en" data-root="{up}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)} · BackpropBytes</title>
<script>(function(){{var t='dark';try{{if(localStorage.getItem('bb-theme')==='light')t='light'}}catch(e){{}}document.documentElement.setAttribute('data-theme',t)}})();</script>
<link rel="preload" href="{up}assets/fonts/ibm-plex-mono-latin-400-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="{up}assets/fonts/instrument-serif-latin-400-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="{up}style.css?v={V}"><link rel="stylesheet" href="{up}assets/diagrams.css?v={V}"></head>
<body><a class="skip" href="#main">skip to content</a><header class="top"><div class="in"><button class="menu" id="menu" aria-label="Menu">menu</button>
<a class="brand" href="{up}index.html">backprop<span>bytes</span></a>
<span class="tlinks"><a href="{up}index.html#parts">Parts</a><a href="{up}graph.html">Graph</a><a href="{up}library.html">Deep dives</a></span>
<div class="sbox"><input id="q" placeholder="search 500+ topics  ( / )" aria-label="Search" autocomplete="off"><div class="sres" id="sres"></div></div>
<button class="theme" id="theme" aria-label="Switch to light theme"><i></i></button></div></header>
<div class="layout{' notoc' if wide or not toc else ''}"><aside id="side"></aside>{main}{'' if wide or not toc else '<aside id="toc"></aside>'}</div>
<script src="{up}data.js?v={V}"></script><script src="{up}site.js?v={V}"></script></body></html>"""


def pn(prev, nxt, depth):
    up = "../" * depth
    a = f'<a href="{up}{prev[1]}"><small>← Previous</small>{esc(prev[0])}</a>' if prev else "<span style='flex:1'></span>"
    a += f'<a class="nx" href="{up}{nxt[1]}"><small>Next →</small>{esc(nxt[0])}</a>' if nxt else "<span style='flex:1'></span>"
    return f'<nav class="pn">{a}</nav>'


# ---------------- topic pages ----------------
for i, t in enumerate(done_pages):
    body_md = re.sub(r"^#\s+.+\n", "", t["page"], count=1)
    p = t["part"]
    b = [f"<h1>{esc(t['task'])}</h1><p class='muted'>Topic {t['id']} · {esc(t['section'])}</p>",
         "<article>" + md_html(body_md) + "</article>"]
    ds = dives_of.get(t["id"], [])
    if ds:
        b.append("<h2 id='go-deeper'>Go deeper</h2><p class='muted'>Full study notes behind this page.</p><ul class='rows'>")
        b += [f"<li><a href='../{d['url']}'>{esc(d['title'])}</a></li>" for d in ds]
        b.append("</ul>")
    prev = (done_pages[i - 1]["task"], done_pages[i - 1]["url"]) if i else None
    nxt = (done_pages[i + 1]["task"], done_pages[i + 1]["url"]) if i + 1 < len(done_pages) else None
    b.append(pn(prev, nxt, 1))
    write(t["url"], page(t["task"], "".join(b), 1,
                         [("Home", "index.html"), (p, part_url[p]), (t["section"], "%s#%s" % (part_url[p], slug(t["section"])))]))

# ---------------- deep-dive pages ----------------
for dv in dives:
    crumbs = [("Home", "index.html"), (dv["part"], part_url[dv["part"]])]
    head = ""
    if dv["topic"] and by_id[dv["topic"]]["url"]:
        tt = by_id[dv["topic"]]
        crumbs.append((tt["task"], tt["url"]))
        head = f"<p class='note'>Deep-dive notes for <a href='../{tt['url']}'>{esc(tt['task'])}</a>. Start there for the short version.</p>"
    crumbs.append(("Deep dive", None))
    sib = dives_of.get(dv["topic"], []) if dv["topic"] else [x for x in dives if x["part"] == dv["part"] and not x["topic"]]
    j = sib.index(dv)
    prev = (sib[j - 1]["title"], sib[j - 1]["url"]) if j else None
    nxt = (sib[j + 1]["title"], sib[j + 1]["url"]) if j + 1 < len(sib) else None
    write(dv["url"], page(dv["title"], head + "<article>" + md_html(dv["text"]) + "</article>" + pn(prev, nxt, 1), 1, crumbs))

# ---------------- syllabus pages ----------------
for p, sy in syllabus.items():
    write(sy["url"], page(p + " · Full syllabus", "<p class='note'>The full outline for this part, every subtopic. "
                          f"The <a href='../{part_url[p]}'>overview</a> shows which topics are done.</p>"
                          "<article class='syl'>" + md_html(sy["text"]) + "</article>", 1,
                          [("Home", "index.html"), (p, part_url[p]), ("Full syllabus", None)]))

# ---------------- part pages ----------------
cards = []
for pi, p in enumerate(parts):
    ts = [t for t in topics if t["part"] == p]
    dn = sum(t["status"] == "done" for t in ts)
    pct = 100 * dn // max(len(ts), 1)
    b = [f"<h1>{esc(p)}</h1><p class='muted'>{dn} of {len(ts)} topics done"
         + (f" · <a href='../{syllabus[p]['url']}'>full syllabus ({syllabus[p]['count']} subtopics)</a>" if p in syllabus else "")
         + f"</p><div class='bar'><i style='width:{pct}%'></i></div>"]
    for s in sections_of[p]:
        b.append(f"<h2 id='{slug(s)}'>{esc(s)}</h2><ul class='rows'>")
        for t in [x for x in ts if x["section"] == s]:
            lab = {"done": "Done", "wip": "In progress", "up": "Upcoming"}[t["status"]]
            inner = f"<span class='n'>{t['id']}</span><span>{esc(t['task'])}</span><span class='b {t['status']}'>{lab}</span>"
            b.append(f"<li id='t{t['id']}'><a href='../{t['url']}'>{inner}</a></li>" if t["url"]
                     else f"<li id='t{t['id']}' class='up'><span>{inner}</span></li>")
        b.append("</ul>")
    ex = [d for d in dives if d["part"] == p and not d["topic"]]
    if ex:
        b.append("<h2 id='deep-dives'>Deep dives</h2><ul class='rows'>")
        b += [f"<li><a href='../{d['url']}'>{esc(d['title'])}</a></li>" for d in ex]
        b.append("</ul>")
    prev = (parts[pi - 1], part_url[parts[pi - 1]]) if pi else None
    nxt = (parts[pi + 1], part_url[parts[pi + 1]]) if pi + 1 < len(parts) else None
    b.append(pn(prev, nxt, 1))
    write(part_url[p], page(p, "".join(b), 1, [("Home", "index.html"), (p, None)]))
    cards.append(f"<a class='card' href='{part_url[p]}'><span class='ix'>part {pi + 1:02d}</span><h3>{esc(re.sub(r'^\d+\s+', '', p))}</h3>"
                 f"<div class='muted'>{dn}/{len(ts)} done · {len(sections_of[p])} sections</div><div class='bar'><i style='width:{pct}%'></i></div></a>")

# ---------------- home ----------------
tot, dn = len(topics), sum(t["status"] == "done" for t in topics)
latest = done_pages[-1] if done_pages else None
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
start += [(e.get("title", ""), e.get("url") or (e.get("items") or [{}])[0].get("url", "#")) for e in extra]
home = ["<section class='mast'><div class='l'>",
        "<h1 class='wordmark'>backprop<span>bytes</span></h1>",
        "<p class='tagline'>AI from zero to hero, one topic at a time. Short pages: the idea, a picture, a little code, recall questions.</p>",
        "<div class='start'><b>getting started</b><ol>"
        + "".join(f"<li><span class='k'>{i + 1:02d}</span><a href='{u}'>{esc(n)}</a></li>" for i, (n, u) in enumerate(start))
        + "</ol></div></div>",
        f"<div class='win'><div class='tb'><i></i><i></i><i></i><span>curriculum — {tot} topics · {len(parts)} parts</span></div>"
        "<div class='cv'><canvas id='bg' aria-hidden='true'></canvas><a class='cap' href='graph.html'>fig. 00 — the curriculum as a graph ↗</a></div></div>",
        "</section><hr class='coral'>",
        f"<div class='band'><span><b>{len(parts)}</b>parts</span><span><b>{tot}</b>topics</span><span><b>{dn}</b>done</span>"
        f"<span><b>{len(dives)}</b>deep dives</span>" + (f"<span><b>{subs:,}</b>subtopics</span>" if subs else "")
        + "<div class='bar'><i style='width:%d%%'></i></div></div>" % (100 * dn // max(tot, 1))]
if done_pages:
    home.append(f"<div class='chips' style='margin:18px var(--gutter) 0'><a class='pri' href='{done_pages[0]['url']}'>start learning</a>"
                "<a href='graph.html'>open the graph ↗</a></div>")
home.append("<section class='hsec' id='parts'><p class='lab'>01 / parts</p><div><h2>Twelve parts, <em>from Python to production.</em></h2>"
            f"<div class='grid'>{''.join(cards)}</div></div></section>")
if extra:
    home.append("<section class='hsec' id='more'><p class='lab'>02 / more</p><div><h2>Long reads, <em>stitched whole.</em></h2><div class='grid'>" + "".join(
        f"<a class='card' href='{e.get('url') or (e.get('items') or [{}])[0].get('url', '#')}'><span class='ix'>{len(e.get('items', []))} pages</span><h3>{esc(e.get('title', ''))}</h3></a>"
        for e in extra) + "</div></div></section>")
write("index.html", page("Home", "".join(home), 0, toc=False, home=True))

# ---------------- graph ----------------
gbody = ("<div class='gwrap'><div class='glegend'><b>Knowledge graph</b><br>Every part, section and topic. Bright dots are done, grey are upcoming. "
         "Scroll to zoom, drag to move, click a dot to open it.</div><div id='graph'></div></div>"
         "<script src='assets/force-graph.min.js'></script><script src='graph.js?v="+V+"'></script>")
write("graph.html", page("Knowledge graph", gbody, 0, wide=True))

# ---------------- library ----------------
lib = ["<h1>Deep dives</h1><p class='muted'>The full study notes behind the short topic pages.</p>"]
for p in parts:
    ds = [d for d in dives if d["part"] == p]
    if not ds:
        continue
    lib.append(f"<h2 id='{part_slug[p]}'>{esc(p)}</h2><ul class='rows'>")
    for d in ds:
        tt = by_id[d["topic"]]["task"] if d["topic"] else ""
        lib.append(f"<li><a href='{d['url']}'><span>{esc(d['title'])}</span>" + (f"<span class='b up'>{esc(tt)}</span>" if tt else "") + "</a></li>")
    lib.append("</ul>")
write("library.html", page("Deep dives", "".join(lib), 0, [("Home", "index.html"), ("Deep dives", None)]))
write("reports.html", "<!doctype html><meta http-equiv='refresh' content='0;url=library.html'>")

write("style.css", CSS)
write("site.js", JS)
write("graph.js", GRAPH_PAGE_JS)
write("data.js", "var NAV=%s;var NAVX=%s;var IDX=%s;var GRAPH=%s;" % tuple(
    json.dumps(x, ensure_ascii=False, separators=(",", ":")) for x in (nav, nav_extra, idx, dict(nodes=gn, links=gl))))
write(".nojekyll", "")
import shutil
adir = os.path.join(os.path.dirname(os.path.abspath(SRC)), "assets")
if os.path.isdir(adir):
    shutil.copytree(adir, os.path.join(OUT, "assets"), dirs_exist_ok=True)
print(json.dumps({"parts": len(parts), "topics": tot, "done": dn, "topic_pages": len(done_pages),
                  "deep_dives": len(dives), "syllabus_parts": len(syllabus), "syllabus_subtopics": subs}))
