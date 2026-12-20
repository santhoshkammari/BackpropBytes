"""Build the BackpropBytes static site.

Usage: python tools/build.py content OUT_DIR

Inputs (all under content/):
  todos.md           every topic: | ID | Part | Section | Task | Status |
  pages/NN.md        short topic page for topic ID NN, in TEMPLATE.md shape
  map.json           topic ID -> list of deep-dive folders in topics/
  topics/<folder>/   long deep-dive notes (report.md or report/README.md)
  syllabus/NN.md     full syllabus outline for part NN
  book/chNN/*.md     long reads, shown under their curriculum section as notes/<slug>.html
  deepdives/<name>/  guides (e.g. vLLM), shown under their section as <name>/...
  placement.json     which section each long read and guide belongs to
The map of every page (parts > sections > topics, long reads, guides; reading order; redirects)
comes from tools/tree.py and is written to content/tree.json and to the site as tree.json.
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


LIST_ITEM = re.compile(r"^ {0,3}([-*+]|\d+[.)]) +\S")


def list_breaks(text):
    # Python-Markdown needs a blank line before a list. Many notes put "Inputs:" and the list
    # right under it, which came out as one run-on paragraph. Add that blank line.
    out, fence, inlist = [], False, False
    for ln in text.split("\n"):
        if re.match(r"^ *(```|~~~)", ln):
            fence = not fence
        elif not fence:
            if not ln.strip():
                inlist = False
            elif LIST_ITEM.match(ln):
                prev = out[-1] if out else ""
                if not inlist and prev.strip() and prev[:1] not in " \t|<#>" and not LIST_ITEM.match(prev):
                    out.append("")
                inlist = True
        out.append(ln)
    return "\n".join(out)


def md_html(text):
    text = list_breaks(lift_fences(text)).replace("<details>", '<details markdown="1">')
    h = markdown.markdown(text, extensions=["fenced_code", "tables", "sane_lists", "md_in_html", "toc"],
                          extension_configs={"toc": {"permalink": False}})
    # ```mermaid fences -> <pre class="mermaid"> (drawn in the browser by assets/mermaid.min.js)
    return re.sub(r'<pre><code class="language-mermaid">(.*?)</code></pre>', r'<pre class="mermaid">\1</pre>', h, flags=re.S)


MERMAID = ('<script src="{up}assets/mermaid.min.js"></script><script>(function(){{if(!window.mermaid)return;'
           "var c=window.BBMERMAID?window.BBMERMAID():{{securityLevel:'strict'}};c.startOnLoad=false;mermaid.initialize(c);"
           "mermaid.run({{querySelector:'pre.mermaid'}}).then(bbFitMermaid);addEventListener('resize',bbFitMermaid)}})();"
           # fit wide diagrams to the column, but never shrink below 75% so labels stay readable (wider ones scroll)
           "function bbFitMermaid(){{document.querySelectorAll('pre.mermaid svg').forEach(function(g){{var vb=g.viewBox&&g.viewBox.baseVal;"
           "if(!vb||!vb.width)return;var c=g.parentNode.clientWidth||vb.width,k=Math.max(Math.min(1,c/vb.width),.75);"
           "g.removeAttribute('height');g.style.width=Math.round(vb.width*k)+'px';g.style.height='auto';g.style.maxWidth='none'}})}}</script>")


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
pos = {u: i for i, (_, u) in enumerate(order)}


def prev_next(url):
    i = pos.get(url)
    if i is None:
        return None, None
    return (order[i - 1] if i else None), (order[i + 1] if i + 1 < len(order) else None)


# ---------------- client data ----------------
# NAV: parts -> sections -> items. Item: [id, title, url, kind] with kind done|wip|up (topics), read, or
# guide (then a 5th field lists the guide's pages as [title, url]).
nav = []
for p in parts:
    secs = []
    for s in sections_of[p]:
        it = [[t["id"], t["task"], t["url"] or "", t["status"]] for t in topics if t["part"] == p and t["section"] == s]
        it += [[r["id"], r["title"], r["url"], "read"] for r in reads_in(p, s)]
        it += [[g["id"], g["title"], g["url"], "guide", [[x["title"], x["url"]] for x in g["sections"]] + [["Whole guide on one page", g["all_url"]]]]
               for g in guides_in(p, s)]
        secs.append([s, it])
    nav.append(dict(t=p, u=part_url[p], y=syllabus.get(p, {}).get("url", ""), s=secs))

idx = [[t["task"], t["part"] + " › " + t["section"], t["url"] or "%s#t%d" % (part_url[t["part"]], t["id"]),
        "" if t["page"] else "upcoming"] for t in topics]
idx += [[r["title"], r["part"] + " › " + r["section"] + " · long read", r["url"], ""] for r in reads]
for g in guides:
    idx += [[g["title"], g["part"] + " › " + g["section"] + " · guide", g["url"], ""]]
    idx += [[x["title"], g["title"][:40] + " · guide", x["url"], ""] for x in g["sections"]]
idx += [[dv["title"], dv["part"] + " › deep dive", dv["url"], ""] for dv in dives]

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
.layout{display:grid;grid-template-columns:290px minmax(0,1fr) 240px;min-height:calc(100vh - 60px)}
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
#side .kd{font-style:normal;font-size:9.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--ink);border:1px solid var(--mark);border-radius:2px;padding:0 4px;margin-right:7px;vertical-align:1px}
#side li.gd details{margin:0}#side li.gd summary{padding:0}#side li.gd summary::before{display:none}#side li.gd summary a{flex:1}
#side .dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--ok);margin-right:7px;vertical-align:1px}
#side.doneonly li.up{display:none}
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
.pn{display:flex;gap:16px;margin-top:48px}.pn a{flex:1;min-width:0;overflow-wrap:anywhere;border:1px solid var(--faint);border-radius:6px;padding:12px 16px;color:var(--fg);background:var(--band);text-decoration:none;font-size:14px}
.pn a small{display:block;color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px}.pn a.nx{text-align:right}.pn a:hover{border-color:var(--mark);color:var(--ink)}
.mermaid,pre.mermaid{background:none!important;border:0!important;padding:8px 0!important;margin:1.4em 0;overflow-x:auto;text-align:center}
.mermaid svg,pre.mermaid svg{max-width:none!important;height:auto}
article svg,article .dg{max-width:100%}
.inset{margin:40px 0 0}.inset h2{margin-top:0}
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
.gwrap{position:relative;display:flex;flex-direction:column;height:calc(100vh - 60px);height:calc(100dvh - 60px)}
#graph{flex:1 1 auto;min-height:0;width:100%}#graph canvas{touch-action:none}
.glegend{position:absolute;left:var(--gutter);top:16px;z-index:2;background:color-mix(in srgb,var(--bg) 88%,transparent);backdrop-filter:blur(14px);border:1px solid var(--mark);border-radius:8px;padding:12px 16px;font-size:12.5px;color:var(--mut);width:min(340px,calc(100% - 2*var(--gutter)))}
.glegend b{display:block;font:400 24px/1.1 var(--serif);color:var(--fg);margin-bottom:4px}
.ghint{margin:0;font-size:11.5px;line-height:1.45}
.gctl{display:flex;flex-direction:column;gap:8px;margin-top:10px}
.gq{position:relative}
.gq input{width:100%;padding:7px 11px;border:1px solid var(--mark);border-radius:6px;background:var(--band);color:var(--fg);font:400 12.5px var(--mono)}
.gq input::placeholder{color:var(--mut)}
.gmatches{position:absolute;left:0;right:0;top:34px;z-index:3;background:var(--bg);border:1px solid var(--mark);border-radius:6px;max-height:44vh;overflow:auto;display:none;box-shadow:0 12px 36px rgba(0,0,0,.45)}
.gmatches a{display:block;padding:7px 10px;border-bottom:1px solid var(--faint);color:var(--fg);text-decoration:none;font-size:12px;line-height:1.35}
.gmatches a:last-child{border-bottom:0}.gmatches a:hover,.gmatches a:focus{background:var(--band);color:var(--ink);text-decoration:none}
.gmatches a small{display:block;color:var(--mut);font-size:11px}.gmatches a.non{color:var(--mut);cursor:default}
.gmatches em{font-style:normal;color:var(--ink);text-decoration:underline;text-underline-offset:2px}
.grow{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.grow select{flex:1 1 150px;min-width:0;padding:6px 8px;border:1px solid var(--mark);border-radius:6px;background:var(--band);color:var(--fg);font:400 12.5px var(--mono)}
.gtog{display:inline-flex;gap:6px;align-items:center;cursor:pointer;user-select:none;color:var(--fg);font-size:12.5px;white-space:nowrap}
.gtog input{accent-color:var(--rule);margin:0}
.gcount{margin:9px 0 0;font-size:11.5px;color:var(--mut);font-variant-numeric:tabular-nums}
.gcard{margin-top:10px;border-top:1px solid var(--faint);padding-top:9px}
.gcard[hidden]{display:none}
.gcard b{font:400 18px/1.25 var(--serif);margin-bottom:2px}
.gcard .gm{font-size:11.5px;color:var(--mut);line-height:1.4}
.gcard .ga{display:inline-block;margin-top:8px;font-size:12px;color:var(--ink);border:1px solid var(--rule);border-radius:999px;padding:3px 12px;text-decoration:none}
.gcard .ga:hover{background:var(--accent);color:var(--on-accent);border-color:var(--accent);text-decoration:none}
.gcard .gclear{background:none;border:0;color:var(--mut);font:inherit;font-size:11.5px;cursor:pointer;text-decoration:underline;padding:0;margin-left:10px}
.gcard .gclear:hover{color:var(--ink)}
@media (max-width:760px){.glegend{position:static;width:auto;margin:10px var(--gutter) 0;padding:10px 12px}.glegend b{font-size:19px}.ghint{display:none}.gmatches{max-height:34vh}.gcard .ga{padding:5px 14px}}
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
   s[1].forEach(function(t){var k=t[3];
    if(k==='guide'){var gc=abs(t[2])===here,gl='';t[4].forEach(function(x){var c=abs(x[1])===here;if(c)gc=true;
      gl+='<li><a href="'+root+x[1]+'"'+(c?' class="cur" aria-current="page"':'')+'>'+e(x[0])+'</a></li>'});
     if(gc){open=true;cur=true}
     items+='<li class="gd"><details'+(gc?' open':'')+'><summary><a href="'+root+t[2]+'"'+(abs(t[2])===here?' class="cur" aria-current="page"':'')+'><i class="kd">guide</i>'+e(t[1])+'</a></summary><ul>'+gl+'</ul></details></li>';return}
    if(k==='read'){var rc=abs(t[2])===here;if(rc){open=true;cur=true}
     items+='<li class="rd"><a href="'+root+t[2]+'"'+(rc?' class="cur" aria-current="page"':'')+'><i class="kd">read</i>'+e(t[1])+'</a></li>';return}
    tot++;if(k==='done')dn++;
    if(t[2]){var c=abs(t[2])===here;if(c){open=true;cur=true}
     items+='<li><a href="'+root+t[2]+'"'+(c?' class="cur" aria-current="page"':'')+'><i class="dot"></i>'+e(t[1])+'</a></li>'}
    else items+='<li class="up"><span>'+e(t[1])+'</span></li>'});
   secs+='<details class="sec"'+(open?' open':'')+'><summary>'+e(s[0])+'</summary><ul>'+items+'</ul></details>'});
  h+='<details'+(cur?' open':'')+'><summary><span class="pt">'+e(p.t)+'</span><span class="cnt">'+dn+'/'+tot+'</span></summary>'+
   '<div class="sec"><a class="lk'+(abs(p.u)===here?' cur':'')+'" href="'+root+p.u+'">Overview</a>'+(p.y?'<a class="lk'+(abs(p.y)===here?' cur':'')+'" href="'+root+p.y+'">Full syllabus</a>':'')+'</div>'+secs+'</details>'});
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
 if(hs.length<2){var ly=document.querySelector('.layout');if(ly)ly.classList.add('notoc');toc.remove()}
 else{toc.innerHTML='<b>On this page</b>'+hs.map(function(x){return '<a class="'+(x.tagName==='H3'?'l3':'')+'" href="#'+x.id+'">'+e(x.textContent)+'</a>'}).join('');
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
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;')}
var PD=['#f87f4a','#fabd2f','#b8bb26','#8ec07c','#83a598','#d3869b','#fe8019','#fb4934','#ebdbb2','#689d6a','#d79921','#458588','#b16286'];
var PL=['#9d3c13','#b57614','#79740e','#427b58','#076678','#8f3f71','#af3a03','#9d0006','#3c3836','#427b58','#b57614','#076678','#8f3f71'];
var el=document.getElementById('graph');
var nodes=GRAPH.nodes.map(function(n){return Object.assign({},n)});
var rawLinks=GRAPH.links;
var byId={},nb={},parent={},hasWritten={};
nodes.forEach(function(n){byId[n.id]=n;nb[n.id]={}});
rawLinks.forEach(function(l){if(!l[2])parent[l[1]]=l[0]});
rawLinks.forEach(function(l){if(!nb[l[0]]||!nb[l[1]])return;nb[l[0]][l[1]]=1;nb[l[1]][l[0]]=1});
nodes.forEach(function(n){if(n.k!==3||!n.d)return;var x=n.id;while(x&&!hasWritten[x]){hasWritten[x]=1;x=parent[x]}});
var parts=nodes.filter(function(n){return n.k===1}).sort(function(a,b){return a.g-b.g});
var written=nodes.filter(function(n){return n.k===3&&n.d}).length;
function pathOf(n){var out=[],x=parent[n.id];while(x&&x!=='root'){out.unshift(byId[x].n);x=parent[x]}return out.join(' › ')}
function kind(n){
 if(n.k===0)return 'the curriculum root';
 if(n.k===1)return 'part';
 if(n.k===2)return 'section';
 if(n.r)return n.r;
 return n.d?'topic · written':'topic · upcoming';
}
var st={part:0,written:false,q:'',focus:null,matches:[]};
function keep(n){
 if(st.part&&n.k>0&&n.g!==st.part)return false;
 if(st.written&&n.k===3&&!n.d)return false;
 if(st.written&&n.k>0&&n.k<3&&!hasWritten[n.id])return false;
 return true;
}
function match(n){return !!st.q&&(n.n+' '+(n.r||'')).toLowerCase().indexOf(st.q)>=0}
function anc(n,f){var x=parent[f];while(x){if(x===n.id)return true;x=parent[x]}return false}
function lit(n){
 if(!keep(n))return false;
 if(st.focus)return n.id===st.focus||!!nb[st.focus][n.id]||anc(n,st.focus);
 if(st.q)return match(n)||n.k===0;
 return true;
}
function nodeColor(n){
 var d=dark(),pal=d?PD:PL;
 if(!lit(n))return d?'rgba(146,131,116,.16)':'rgba(102,92,84,.16)';
 if(st.focus===n.id)return d?'#fe8019':'#af3a03';
 if(n.k===3&&!n.d)return d?'#7c6f64':'#a89984';
 return pal[(n.g||0)%pal.length];
}
function end(l,i){var x=i?l.target:l.source;return typeof x==='object'?x:byId[x]}
function linkColor(l){
 var a=end(l,0),b=end(l,1),d=dark();
 if(!a||!b)return 'transparent';
 if(st.focus){
  if(a.id===st.focus||b.id===st.focus)return d?'rgba(248,127,74,.85)':'rgba(157,60,19,.8)';
  return d?'rgba(235,219,178,.03)':'rgba(40,40,40,.04)';
 }
 if(!lit(a)||!lit(b))return d?'rgba(235,219,178,.03)':'rgba(40,40,40,.04)';
 return l.seq?(d?'rgba(235,219,178,.06)':'rgba(40,40,40,.07)'):(d?'rgba(248,127,74,.20)':'rgba(157,60,19,.20)');
}
function linkWidth(l){var a=end(l,0),b=end(l,1);return st.focus&&a&&b&&(a.id===st.focus||b.id===st.focus)?1.4:1}
function drawNode(n,ctx,s){
 if(!lit(n))return;
 var isF=st.focus===n.id,isM=st.q&&match(n);
 if(isF||isM){var r=(3*Math.sqrt([14,7,3,1][n.k])+3)/s;
  ctx.beginPath();ctx.arc(n.x,n.y,r,0,Math.PI*2);ctx.lineWidth=1.6/s;
  ctx.strokeStyle=isF?(dark()?'#fe8019':'#af3a03'):(dark()?'#ebdbb2':'#3c3836');ctx.stroke()}
 if(n.k>1&&s<2.2)return;
 if(n.k===3&&s<4)return;
 var f=(n.k===0?20:n.k===1?15:n.k===2?9:8)/s;
 ctx.font=(n.k<2?f+'px "Instrument Serif", Georgia, serif':f+'px "IBM Plex Mono", ui-monospace, monospace');ctx.textAlign='center';
 ctx.fillStyle=dark()?'#ebdbb2':'#282828';ctx.globalAlpha=n.k===3&&!n.d?.45:.92;
 ctx.fillText(n.n.length>34?n.n.slice(0,32)+'…':n.n,n.x,n.y+(n.k===0?14:n.k===1?10:7)/Math.sqrt(s)+f);ctx.globalAlpha=1;
}
var G=ForceGraph()(el).graphData({nodes:nodes,links:rawLinks.map(function(l){return {source:l[0],target:l[1],seq:!!l[2]}})})
 .backgroundColor('rgba(0,0,0,0)')
 .nodeRelSize(3).nodeVal(function(n){return [14,7,3,1][n.k]})
 .nodeColor(nodeColor)
 .nodeLabel(function(n){return n.n+(n.k===3?(n.r?' · '+n.r:n.d?' · written':' · upcoming'):'')})
 .linkColor(linkColor)
 .linkWidth(linkWidth)
 .onNodeClick(function(n){if(st.focus===n.id)location.href=root+n.u;else focusNode(n.id,false)})
 .onBackgroundClick(function(){if(st.focus){dropFocus();refresh()}})
 .nodeCanvasObjectMode(function(){return 'after'})
 .nodeCanvasObject(drawNode)
 .nodePointerAreaPaint(function(n,color,ctx){
  var r=Math.max(3*Math.sqrt([14,7,3,1][n.k]),Math.min(12/G.zoom(),14));
  ctx.fillStyle=color;ctx.beginPath();ctx.arc(n.x,n.y,r,0,Math.PI*2);ctx.fill()});
G.d3Force('charge').strength(-26);
G.d3Force('link').distance(function(l){var k=(typeof l.source==='object'?l.source:byId[l.source]).k;return k===0?120:k===1?55:18});
function fit(){G.width(el.clientWidth).height(el.clientHeight)}
fit();addEventListener('resize',fit);
if(matchMedia('(pointer:coarse)').matches)G.enableNodeDrag(false);
var qEl=document.getElementById('gq'),mEl=document.getElementById('gmatches'),sel=document.getElementById('gpart'),
 cEl=document.getElementById('gdone'),card=document.getElementById('gcard'),countEl=document.getElementById('gcount');
parts.forEach(function(p){var o=document.createElement('option');o.value=p.g;o.textContent=p.n;sel.appendChild(o)});
function count(){
 var shown=nodes.filter(lit).length,filtered=st.part||st.written||st.q||st.focus;
 countEl.textContent=(filtered?'showing '+shown+' of '+nodes.length:nodes.length+' nodes')+' · '+written+' written';
}
function refresh(){count();fit();G.nodeColor(nodeColor).linkColor(linkColor).linkWidth(linkWidth)}
function fitVisible(){if(nodes.some(function(n){return n.k>0&&lit(n)}))G.zoomToFit(600,60,function(n){return n.k>0&&lit(n)})}
function dropFocus(){st.focus=null;if(card){card.hidden=true;card.innerHTML=''}}
function focusNode(id,zoom){
 var n=byId[id];if(!n)return;
 st.focus=id;
 card.hidden=false;
 card.innerHTML="<b>"+esc(n.n)+"</b><div class='gm'>"+esc(kind(n))+(n.k===3&&pathOf(n)?' · '+esc(pathOf(n)):'')+"</div>"+
  "<a class='ga' href='"+root+n.u+"'>open page ↗</a><button class='gclear' type='button'>clear</button>";
 refresh();
 if(zoom&&n.x!=null){G.zoom(Math.max(G.zoom(),2.2),0);G.centerAt(n.x,n.y,600)}
}
function hl(txt,q){var t=esc(txt),i=t.toLowerCase().indexOf(q);return i<0?t:t.slice(0,i)+'<em>'+t.slice(i,i+q.length)+'</em>'+t.slice(i+q.length)}
function renderMatches(){
 st.matches=st.q?nodes.filter(function(n){return keep(n)&&match(n)}).sort(function(a,b){return a.k-b.k}).slice(0,12):[];
 if(!st.q){mEl.style.display='none';qEl.setAttribute('aria-expanded','false');return}
 mEl.innerHTML=st.matches.length?st.matches.map(function(n){
  return "<a href='#' role='option' data-id='"+n.id+"'><span>"+hl(n.n,st.q)+"</span><small>"+esc(kind(n))+(n.k===3&&pathOf(n)?' · '+esc(pathOf(n)):'')+"</small></a>"
 }).join(''):"<a class='non'>no match</a>";
 mEl.style.display='block';qEl.setAttribute('aria-expanded','true');
}
function pick(id){var n=byId[id];if(!n)return;qEl.value=n.n;st.q=n.n.toLowerCase();mEl.style.display='none';focusNode(id,true)}
qEl.addEventListener('input',function(){st.q=qEl.value.trim().toLowerCase();renderMatches();refresh()});
qEl.addEventListener('keydown',function(ev){
 if(ev.key==='Enter'){ev.preventDefault();if(st.matches.length)pick(st.matches[0].id)}
 else if(ev.key==='Escape'){qEl.value='';st.q='';renderMatches();dropFocus();refresh();qEl.blur()}
});
mEl.addEventListener('click',function(ev){var a=ev.target.closest('a[data-id]');if(!a)return;ev.preventDefault();pick(a.getAttribute('data-id'))});
sel.addEventListener('change',function(){st.part=parseInt(sel.value,10)||0;dropFocus();refresh();fitVisible()});
cEl.addEventListener('change',function(){st.written=cEl.checked;dropFocus();refresh();fitVisible()});
card.addEventListener('click',function(ev){if(ev.target.closest('.gclear')){dropFocus();refresh()}});
document.addEventListener('keydown',function(ev){
 if(ev.key==='Escape'&&st.focus&&document.activeElement!==qEl){dropFocus();refresh()}
});
document.addEventListener('bb-theme',function(){G.nodeColor(nodeColor).linkColor(linkColor)});
window.bbGraph={setPart:function(g){sel.value=g||'';st.part=+g||0;dropFocus();refresh()},
 setWritten:function(b){cEl.checked=!!b;st.written=!!b;dropFocus();refresh()},
 search:function(q){qEl.value=q;st.q=String(q).trim().toLowerCase();renderMatches();refresh()},
 focus:focusNode,
 clear:function(){dropFocus();refresh()},
 state:function(){return {part:st.part,written:st.written,q:st.q,focus:st.focus,shown:nodes.filter(lit).length,total:nodes.length,writtenTotal:written}}};
count();fit();
setTimeout(function(){G.zoomToFit(600,40);var h=location.hash.replace(/^#/,'');if(h&&byId[h])focusNode(h,true)},1200);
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


def page(title, body, depth, crumbs=None, toc=True, wide=False, home=False):
    up = "../" * depth
    body = size_svgs(body)
    cls = ' class="home"' if home else ""
    cr = ""
    if crumbs:
        cr = '<div class="crumb">' + " › ".join(
            '<a href="%s%s">%s</a>' % (up, u, esc(n)) if u else esc(n) for n, u in crumbs) + "</div>"
    main = f'<main id="main" style="max-width:none;padding:0">{body}</main>' if wide else \
        f'<main id="main"{cls}>{cr}{body}<footer>backpropbytes · ai from zero to hero, one topic at a time.</footer></main>'
    return f"""<!doctype html><html lang="en" data-root="{up}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='6' fill='%230c0e12'/%3E%3Ctext x='16' y='22' font-family='monospace' font-size='15' text-anchor='middle' fill='%23f87f4a'%3Ebb%3C/text%3E%3C/svg%3E">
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
<script src="{up}data.js?v={V}"></script><script src="{up}site.js?v={V}"></script>{MERMAID.format(up=up) if 'class="mermaid"' in body else ''}</body></html>"""


def pn(prev, nxt, depth):
    up = "../" * depth
    a = f'<a href="{up}{prev[1]}"><small>← Previous</small>{esc(prev[0])}</a>' if prev else "<span style='flex:1'></span>"
    a += f'<a class="nx" href="{up}{nxt[1]}"><small>Next →</small>{esc(nxt[0])}</a>' if nxt else "<span style='flex:1'></span>"
    return f'<nav class="pn">{a}</nav>'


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
         "<article>" + md_html(body_md) + "</article>"]
    ds = dives_of.get(t["id"], [])
    if ds:
        b.append("<h2 id='go-deeper'>Go deeper</h2><p class='muted'>Full study notes behind this page.</p><ul class='rows'>")
        b += [f"<li><a href='../{d['url']}'>{esc(d['title'])}</a></li>" for d in ds]
        b.append("</ul>")
    b.append(section_box(p, s, t["url"]))
    b.append(pn_for(t["url"]))
    write(t["url"], page(t["task"], "".join(b), 1, crumbs_for(p, s)))

# ---------------- long reads (content/book -> notes/) ----------------
for r in reads:
    p, s = r["part"], r["section"]
    body = re.sub(r"^#\s+.+\n", "", r["text"], count=1)
    b = [f"<h1>{esc(r['title'])}</h1><p class='muted'>Long read · {esc(p)} › {esc(s)}</p>",
         "<article>" + md_html(body) + "</article>", section_box(p, s, r["url"]), pn_for(r["url"])]
    write(r["url"], page(r["title"], "".join(b), 1, crumbs_for(p, s)))

# ---------------- guides (content/deepdives/<name> -> <name>/) ----------------
def link_refs(h, href):
    """'§05' -> link to section 05, but not inside <pre> blocks."""
    bits = re.split(r"(<pre.*?</pre>)", h, flags=re.S)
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
    write(g["url"], page(g["title"], body, 1, crumbs_for(p, s)))
    for x in g["sections"]:
        art = link_refs(md_html(x["text"]), page_href)
        write(x["url"], page(x["title"], "<article>" + art + "</article>" + pn_for(x["url"]), 1, gc))
    out = [f"<h1>{esc(g['title'])}: the whole guide</h1>",
           "<p class='muted'>Every section below is the full text, stitched in reading order.</p>"]
    for x in [g["overview"]] + g["sections"]:
        h = md_html(x["text"])
        h = re.sub(r"<(/?)h([1-5])", lambda m: f"<{m.group(1)}h{int(m.group(2)) + 1}", h)
        h = re.sub(r'<h([3-6]) id="[^"]*"', r"<h\1", h)  # keep only section titles in the toc
        h = re.sub(r'<h2 id="[^"]*"', f'<h2 id="s{x["num"]}"', h, count=1)
        out.append("<article>" + link_refs(h, anchor_href) + "</article><hr>")
    write(g["all_url"], page(g["title"] + ": whole guide", "".join(out), 1, gc + [("Whole guide", None)]))

# ---------------- redirects (old URLs keep working) ----------------
for old, new in T["redirects"].items():
    rel = "../" * old.count("/") + new
    write(old, f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Moved · BackpropBytes</title>
<link rel="canonical" href="{rel}"><meta http-equiv="refresh" content="0;url={rel}">
<script>location.replace("{rel}"+(location.hash&&"{rel}".indexOf("#")<0?location.hash:""))</script></head>
<body><p>This page moved to <a href="{rel}">{esc(new)}</a>.</p></body></html>""")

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
    art = re.sub(r'<a href="(?!https?:)[^"]*\.md">(.*?)</a>', r"\1", md_html(dv["text"]))  # source notes are not published
    write(dv["url"], page(dv["title"], head + "<article>" + art + "</article>" + pn(prev, nxt, 1), 1, crumbs))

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
        for r in reads_in(p, s):
            b.append(f"<li id='{r['id']}'><a href='../{r['url']}'><span class='n'>read</span><span>{esc(r['title'])}</span><span class='b'>Long read</span></a></li>")
        for g in guides_in(p, s):
            b.append(f"<li id='{g['id']}'><a href='../{g['url']}'><span class='n'>guide</span><span>{esc(g['title'])}</span><span class='b wip'>{len(g['sections'])} sections</span></a></li>")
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
for g in guides:
    start.append((g["title"].split(":")[0] + " guide", g["url"]))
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
        f"<span><b>{len(reads)}</b>long reads</span><span><b>{len(dives)}</b>deep dives</span>" + (f"<span><b>{subs:,}</b>subtopics</span>" if subs else "")
        + "<div class='bar'><i style='width:%d%%'></i></div></div>" % (100 * dn // max(tot, 1))]
if done_pages:
    home.append(f"<div class='chips' style='margin:18px var(--gutter) 0'><a class='pri' href='{done_pages[0]['url']}'>start learning</a>"
                "<a href='graph.html'>open the graph ↗</a></div>")
home.append("<section class='hsec' id='parts'><p class='lab'>01 / parts</p><div><h2>Twelve parts, <em>from Python to production.</em></h2>"
            f"<div class='grid'>{''.join(cards)}</div></div></section>")
write("index.html", page("Home", "".join(home), 0, toc=False, home=True))

# ---------------- graph ----------------
gbody = ("<div class='gwrap'><div class='glegend'><b>Knowledge graph</b>"
         "<p class='ghint'>Every part, section and topic. Tap a dot to see its neighbours, tap it again to open it. "
         "Pinch or scroll to zoom, drag to move.</p>"
         "<div class='gctl'><div class='gq'><input id='gq' type='search' placeholder='search a node' aria-label='Search the graph' "
         "autocomplete='off' aria-controls='gmatches' aria-expanded='false'><div class='gmatches' id='gmatches' role='listbox' aria-label='Matching nodes'></div></div>"
         "<div class='grow'><select id='gpart' aria-label='Filter by part'><option value=''>all parts</option></select>"
         "<label class='gtog'><input type='checkbox' id='gdone'> written only</label></div></div>"
         "<p class='gcount' id='gcount' aria-live='polite'></p><div class='gcard' id='gcard' hidden></div></div><div id='graph'></div></div>"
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

# 404 page: GitHub Pages serves it at any missing address, so every link is pinned to the site root with <base>.
base = re.sub(r"^https?://[^/]+", "", json.load(open(os.path.join(SRC, "tree.json")))["site"]) or "/"
nf = page("Page not found", "<h1>Page not found</h1><p class='muted'>This address is not on the site. It may have moved when the "
          "curriculum was reorganised.</p><p>Try the search box at the top, or go to the <a href='index.html'>home page</a>, the "
          "<a href='index.html#parts'>twelve parts</a> or the <a href='library.html'>deep dives</a>.</p>",
          0, [("Home", "index.html"), ("Not found", None)], toc=False)
nf = nf.replace('<a class="skip" href="#main">skip to content</a>', "")  # "#main" would point at the home page under <base>
write("404.html", nf.replace('<meta charset="utf-8">', f'<meta charset="utf-8"><base href="{base}"><meta name="robots" content="noindex">', 1))

write("style.css", CSS)
write("site.js", JS)
write("graph.js", GRAPH_PAGE_JS)
write("data.js", "var NAV=%s;var IDX=%s;var GRAPH=%s;" % tuple(
    json.dumps(x, ensure_ascii=False, separators=(",", ":")) for x in (nav, idx, dict(nodes=gn, links=gl))))
write("tree.json", json.dumps(T["tree"], ensure_ascii=False, indent=1))
write(".nojekyll", "")
import shutil
adir = os.path.join(os.path.dirname(os.path.abspath(SRC)), "assets")
if os.path.isdir(adir):
    shutil.copytree(adir, os.path.join(OUT, "assets"), dirs_exist_ok=True)
print(json.dumps({"parts": len(parts), "topics": tot, "done": dn, "topic_pages": len(done_pages),
                  "deep_dives": len(dives), "syllabus_parts": len(syllabus), "syllabus_subtopics": subs}))
