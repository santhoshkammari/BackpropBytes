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
:root{--bg:#ffffff;--fg:#1c1c1e;--mut:#6b6b70;--line:#e7e7ec;--card:#f6f7f9;--side:#fafafb;--acc:#2563eb;--accbg:#2563eb14;--ok:#16a34a;--up:#a1a1aa;--code:#f4f4f6}
@media (prefers-color-scheme:dark){:root{--bg:#0d0f14;--fg:#e8e8ea;--mut:#9a9aa5;--line:#232733;--card:#141821;--side:#0f1218;--acc:#7aa7ff;--accbg:#7aa7ff1f;--ok:#4ade80;--up:#585866;--code:#121620}}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:70px}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-text-size-adjust:100%}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
header.top{position:sticky;top:0;z-index:30;height:56px;background:color-mix(in srgb,var(--bg) 88%,transparent);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
header.top .in{height:100%;padding:0 16px;display:flex;gap:14px;align-items:center}
.brand{font-weight:800;color:var(--fg);white-space:nowrap;letter-spacing:-.2px}.brand span{color:var(--acc)}
.tlinks a{color:var(--mut);font-size:.92rem;margin-right:14px}
.menu{display:none;background:none;border:1px solid var(--line);color:var(--fg);border-radius:8px;padding:4px 9px;font-size:1rem;cursor:pointer}
.sbox{position:relative;margin-left:auto;width:340px;max-width:50vw}
.sbox input{width:100%;padding:7px 12px;border:1px solid var(--line);border-radius:10px;background:var(--card);color:var(--fg);font-size:.95rem}
.sres{position:absolute;right:0;left:0;top:42px;background:var(--bg);border:1px solid var(--line);border-radius:10px;max-height:65vh;overflow:auto;display:none;box-shadow:0 10px 30px rgba(0,0,0,.2)}
.sres a{display:block;padding:8px 12px;border-bottom:1px solid var(--line);color:var(--fg)}.sres a:hover{background:var(--card);text-decoration:none}
.sres a small{display:block;color:var(--mut)}.sres a.up{opacity:.55}
.layout{display:grid;grid-template-columns:290px minmax(0,1fr) 210px;min-height:calc(100vh - 56px)}
#side{position:sticky;top:56px;height:calc(100vh - 56px);overflow:auto;border-right:1px solid var(--line);background:var(--side);padding:12px 8px 40px;font-size:.9rem}
#side .tools{display:flex;gap:6px;padding:0 6px 10px;flex-wrap:wrap}
#side .tools a,#side .tools label{font-size:.8rem;border:1px solid var(--line);border-radius:999px;padding:2px 9px;color:var(--mut);cursor:pointer;user-select:none}
#side .tools input{vertical-align:-2px;margin:0 4px 0 0}
#side details{margin:1px 0}#side summary{list-style:none;cursor:pointer;padding:5px 8px;border-radius:7px;display:flex;gap:6px;align-items:baseline}
#side summary::-webkit-details-marker{display:none}#side summary:hover{background:var(--card)}
#side summary:before{content:"›";color:var(--mut);display:inline-block;width:10px;transition:transform .15s}#side details[open]>summary:before{transform:rotate(90deg)}
#side .pt{font-weight:650}#side .cnt{margin-left:auto;font-size:.72rem;color:var(--mut)}
#side .sec{margin-left:12px;border-left:1px solid var(--line);padding-left:4px}
#side .sec summary{font-weight:500;color:var(--mut);font-size:.86rem}
#side ul{list-style:none;margin:0 0 4px 14px;padding:0;border-left:1px solid var(--line)}
#side li a,#side li span,#side a.lk{display:block;padding:3px 8px 3px 10px;border-radius:6px;color:var(--fg);font-size:.86rem;line-height:1.4}
#side li span{color:var(--up)}#side li a:hover,#side a.lk:hover{background:var(--card);text-decoration:none}
#side .cur{background:var(--accbg)!important;color:var(--acc)!important;font-weight:600}
#side .dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--ok);margin-right:6px;vertical-align:1px}
#side.doneonly li.up{display:none}
#side .grp{margin:14px 8px 4px;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;color:var(--mut)}
main{padding:22px 34px 80px;min-width:0;max-width:880px;width:100%;justify-self:center}
#toc{position:sticky;top:56px;height:calc(100vh - 56px);overflow:auto;padding:22px 14px;font-size:.84rem}
#toc b{display:block;color:var(--mut);font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;margin-bottom:6px}
#toc a{display:block;color:var(--mut);padding:3px 0 3px 10px;border-left:2px solid var(--line)}#toc a.l3{padding-left:20px}
#toc a.on{color:var(--acc);border-left-color:var(--acc)}
@media (max-width:1150px){.layout{grid-template-columns:270px minmax(0,1fr)}#toc{display:none}}
@media (max-width:820px){.layout{display:block}.menu{display:block}.tlinks{display:none}.sbox{max-width:none;flex:1}
 #side{position:fixed;left:0;top:56px;width:86vw;max-width:330px;z-index:25;transform:translateX(-105%);transition:transform .2s;box-shadow:0 0 40px rgba(0,0,0,.35)}
 body.navopen #side{transform:none}main{padding:18px 16px 70px}}
.crumb{font-size:.86rem;color:var(--mut);margin-bottom:4px}.crumb a{color:var(--mut)}
h1{line-height:1.2;margin:.15em 0 .35em;letter-spacing:-.4px}h2{margin-top:1.7em;font-size:1.25rem;letter-spacing:-.2px}
.muted{color:var(--mut)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}
.card{border:1px solid var(--line);border-radius:14px;padding:14px;background:color-mix(in srgb,var(--card) 85%,transparent);color:var(--fg);display:block;backdrop-filter:blur(3px)}
.card:hover{border-color:var(--acc);text-decoration:none}.card h3{margin:0 0 4px;font-size:1rem}
.bar{height:6px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:8px}.bar i{display:block;height:100%;background:var(--ok)}
ul.rows{list-style:none;padding:0;margin:0}ul.rows li{border-bottom:1px solid var(--line)}
ul.rows li>a,ul.rows li>span{display:flex;gap:10px;align-items:baseline;padding:9px 2px;color:var(--fg)}
ul.rows li>a:hover{background:var(--card);text-decoration:none}ul.rows li.up>span{color:var(--mut)}
.n{color:var(--mut);font-variant-numeric:tabular-nums;min-width:2.2em;font-size:.85rem}
.b{font-size:.7rem;padding:1px 8px;border-radius:999px;border:1px solid;white-space:nowrap;margin-left:auto}
.b.done{color:var(--ok);border-color:var(--ok)}.b.up{color:var(--up);border-color:var(--up)}.b.wip{color:#d97706;border-color:#d97706}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0 4px}.chips a{font-size:.86rem;border:1px solid var(--line);border-radius:999px;padding:4px 12px;color:var(--fg);background:color-mix(in srgb,var(--card) 80%,transparent)}
.chips a.pri{background:var(--acc);border-color:var(--acc);color:#fff}
article pre{background:var(--code);border:1px solid var(--line);border-radius:10px;padding:12px;overflow-x:auto;font-size:.86rem;line-height:1.45}
article code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.9em}
article table{border-collapse:collapse;display:block;overflow-x:auto}article th,article td{border:1px solid var(--line);padding:6px 10px}
article blockquote{border-left:3px solid var(--line);margin:0;padding:0 14px;color:var(--mut)}article img{max-width:100%}
article.syl ul{padding-left:20px}article.syl li{margin:2px 0}
details.ans{border:1px solid var(--line);border-radius:10px;padding:8px 12px;background:var(--card)}article details{border:1px solid var(--line);border-radius:10px;padding:8px 12px;background:var(--card)}
summary{cursor:pointer;font-weight:600}
.pn{display:flex;gap:10px;margin-top:36px}.pn a{flex:1;border:1px solid var(--line);border-radius:12px;padding:10px 12px;color:var(--fg)}
.pn a small{display:block;color:var(--mut)}.pn a.nx{text-align:right}.pn a:hover{border-color:var(--acc);text-decoration:none}
.note{border:1px solid var(--line);border-radius:12px;padding:10px 14px;background:var(--card);font-size:.92rem}
.hero{position:relative;border:1px solid var(--line);border-radius:18px;overflow:hidden;padding:34px 26px 26px;margin-bottom:8px}
.hero canvas{position:absolute;inset:0;width:100%;height:100%;opacity:.55;pointer-events:none}
.hero>*:not(canvas){position:relative}.hero h1{font-size:2.3rem;margin:0 0 6px}
.stats{display:flex;gap:22px;flex-wrap:wrap;margin:14px 0 2px}.stats div b{display:block;font-size:1.5rem}.stats div{color:var(--mut);font-size:.85rem}
#graph{width:100%;height:calc(100vh - 56px)}.gwrap{position:relative}
.glegend{position:absolute;left:14px;top:12px;z-index:2;background:color-mix(in srgb,var(--bg) 85%,transparent);border:1px solid var(--line);border-radius:12px;padding:10px 12px;font-size:.82rem;max-width:300px}
footer{margin-top:52px;color:var(--mut);font-size:.85rem;border-top:1px solid var(--line);padding-top:12px}
"""

JS = r"""
(function(){
var root=document.documentElement.getAttribute('data-root')||'';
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
 var d=document.getElementById('donly');d.checked=localStorage.getItem('bb-donly')==='1';side.classList.toggle('doneonly',d.checked);
 d.addEventListener('change',function(){localStorage.setItem('bb-donly',d.checked?'1':'0');side.classList.toggle('doneonly',d.checked)});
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
 function size(){W=cv.clientWidth;H=cv.clientHeight;cv.width=W*dpr;cv.height=H*dpr;cx.setTransform(dpr,0,0,dpr,0,0)}size();addEventListener('resize',size);
 nodes.forEach(function(n,i){P.push({x:Math.random()*W,y:Math.random()*H,vx:0,vy:0,k:n.k,g:n.g})});
 var col=getComputedStyle(document.documentElement).getPropertyValue('--acc').trim()||'#7aa7ff',t=0;
 function step(){t++;var cxm=W/2,cym=H/2;
  for(var i=0;i<P.length;i++){var a=P[i];for(var j=i+1;j<P.length;j++){var b=P[j],dx=a.x-b.x,dy=a.y-b.y,d2=dx*dx+dy*dy+.01;if(d2<9000){var f=60/d2;a.vx+=dx*f;a.vy+=dy*f;b.vx-=dx*f;b.vy-=dy*f}}
   a.vx+=(cxm-a.x)*.0012;a.vy+=(cym-a.y)*.005}
  L.forEach(function(l){var a=P[l[0]],b=P[l[1]],dx=b.x-a.x,dy=b.y-a.y,d=Math.sqrt(dx*dx+dy*dy)||1,f=(d-(a.k===0?90:a.k===1?55:28))*.004;a.vx+=dx/d*f*d*.1;a.vy+=dy/d*f*d*.1;b.vx-=dx/d*f*d*.1;b.vy-=dy/d*f*d*.1});
  P.forEach(function(p,i){p.vx*=.82;p.vy*=.82;p.x+=p.vx+Math.sin(t/90+i)*.08;p.y+=p.vy+Math.cos(t/110+i)*.08;p.x=Math.max(10,Math.min(W-10,p.x));p.y=Math.max(10,Math.min(H-10,p.y))});
  cx.clearRect(0,0,W,H);cx.strokeStyle=col;cx.globalAlpha=.22;cx.lineWidth=1;cx.beginPath();
  L.forEach(function(l){var a=P[l[0]],b=P[l[1]];cx.moveTo(a.x,a.y);cx.lineTo(b.x,b.y)});cx.stroke();cx.globalAlpha=.75;cx.fillStyle=col;
  P.forEach(function(p){cx.beginPath();cx.arc(p.x,p.y,p.k===0?5:p.k===1?3.6:p.k===2?2.2:1.7,0,7);cx.fill()});
  if(!still)requestAnimationFrame(step)}
 var still=matchMedia('(prefers-reduced-motion: reduce)').matches;if(still){for(var s=0;s<300;s++)step()}else step()}
})();
"""

GRAPH_PAGE_JS = r"""
(function(){
var root=document.documentElement.getAttribute('data-root')||'';
var dark=matchMedia('(prefers-color-scheme: dark)').matches;
var pal=['#7aa7ff','#f59e0b','#22c55e','#ef4444','#a855f7','#06b6d4','#ec4899','#84cc16','#f97316','#14b8a6','#eab308','#6366f1','#10b981'];
var el=document.getElementById('graph');
var data={nodes:GRAPH.nodes.map(function(n){return Object.assign({},n)}),links:GRAPH.links.map(function(l){return {source:l[0],target:l[1],seq:!!l[2]}})};
var G=ForceGraph()(el).graphData(data).backgroundColor('rgba(0,0,0,0)')
 .nodeRelSize(3).nodeVal(function(n){return [14,7,3,1][n.k]})
 .nodeColor(function(n){var c=pal[(n.g||0)%pal.length];return n.k===3&&!n.d?(dark?'#3a3d48':'#cfd1d8'):c})
 .nodeLabel(function(n){return n.n+(n.k===3?(n.d?' · done':' · upcoming'):'')})
 .linkColor(function(l){return l.seq?(dark?'rgba(255,255,255,.07)':'rgba(0,0,0,.07)'):(dark?'rgba(150,170,255,.22)':'rgba(40,60,140,.18)')})
 .onNodeClick(function(n){location.href=root+n.u})
 .nodeCanvasObjectMode(function(){return 'after'})
 .nodeCanvasObject(function(n,ctx,s){if(n.k>1&&s<2.2)return;if(n.k===3&&s<4)return;var f=(n.k===0?16:n.k===1?12:n.k===2?9:8)/s;
  ctx.font=(n.k<2?'600 ':'')+f+'px system-ui';ctx.textAlign='center';ctx.fillStyle=dark?'#e8e8ea':'#1c1c1e';ctx.globalAlpha=n.k===3&&!n.d?.45:.9;
  ctx.fillText(n.n.length>34?n.n.slice(0,32)+'…':n.n,n.x,n.y+(n.k===0?14:n.k===1?10:7)/Math.sqrt(s)+f);ctx.globalAlpha=1});
G.d3Force('charge').strength(-26);G.d3Force('link').distance(function(l){var k=l.source.k;return k===0?120:k===1?55:18});
function fit(){G.width(el.clientWidth).height(el.clientHeight)}fit();addEventListener('resize',fit);
setTimeout(function(){G.zoomToFit(600,40)},1800);
})();
"""


def page(title, body, depth, crumbs=None, toc=True, wide=False):
    up = "../" * depth
    cr = ""
    if crumbs:
        cr = '<div class="crumb">' + " › ".join(
            '<a href="%s%s">%s</a>' % (up, u, esc(n)) if u else esc(n) for n, u in crumbs) + "</div>"
    main = f'<main style="max-width:none;padding:0">{body}</main>' if wide else \
        f'<main>{cr}{body}<footer>BackpropBytes · AI from zero to hero, one topic at a time.</footer></main>'
    return f"""<!doctype html><html lang="en" data-root="{up}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)} · BackpropBytes</title><link rel="stylesheet" href="{up}style.css"></head>
<body><header class="top"><div class="in"><button class="menu" id="menu" aria-label="Menu">☰</button>
<a class="brand" href="{up}index.html">Backprop<span>Bytes</span></a>
<span class="tlinks"><a href="{up}index.html#parts">Parts</a><a href="{up}graph.html">Graph</a><a href="{up}library.html">Deep dives</a></span>
<div class="sbox"><input id="q" placeholder="Search 500+ topics  ( / )" aria-label="Search" autocomplete="off"><div class="sres" id="sres"></div></div></div></header>
<div class="layout"{' style="grid-template-columns:290px minmax(0,1fr)"' if wide else ''}><aside id="side"></aside>{main}{'' if wide or not toc else '<aside id="toc"></aside>'}</div>
<script src="{up}data.js"></script><script src="{up}site.js"></script></body></html>"""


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
    cards.append(f"<a class='card' href='{part_url[p]}'><h3>{esc(p)}</h3>"
                 f"<div class='muted'>{dn}/{len(ts)} done · {len(sections_of[p])} sections</div><div class='bar'><i style='width:{pct}%'></i></div></a>")

# ---------------- home ----------------
tot, dn = len(topics), sum(t["status"] == "done" for t in topics)
latest = done_pages[-1] if done_pages else None
nxt_up = next((t for t in topics if t["status"] != "done"), None)
subs = sum(s["count"] for s in syllabus.values())
home = ["<section class='hero'><canvas id='bg' aria-hidden='true'></canvas>",
        "<h1>BackpropBytes</h1><p style='max-width:600px'>AI from zero to hero, one topic at a time. Each topic is one short page: "
        "the idea, a picture, a little code and recall questions, with the full notes behind it.</p>",
        f"<div class='stats'><div><b>{len(parts)}</b>parts</div><div><b>{tot}</b>topics</div><div><b>{dn}</b>done</div>"
        f"<div><b>{len(dives)}</b>deep dives</div>" + (f"<div><b>{subs:,}</b>syllabus subtopics</div>" if subs else "") + "</div>",
        "<div class='bar' style='max-width:600px'><i style='width:%d%%'></i></div>" % (100 * dn // max(tot, 1))]
if done_pages:
    home.append(f"<div class='chips'><a class='pri' href='{done_pages[0]['url']}'>Start at topic 1</a>"
                f"<a href='{latest['url']}'>Latest: {esc(latest['task'])}</a>"
                + (f"<a href='{part_url[nxt_up['part']]}#t{nxt_up['id']}'>Up next: {esc(nxt_up['task'])}</a>" if nxt_up else "")
                + "<a href='graph.html'>Open the knowledge graph</a></div>")
home.append("</section>")
home.append(f"<h2 id='parts'>Parts</h2><div class='grid'>{''.join(cards)}</div>")
if extra:
    home.append("<h2 id='more'>More</h2><div class='grid'>" + "".join(
        f"<a class='card' href='{e.get('url') or (e.get('items') or [{}])[0].get('url', '#')}'><h3>{esc(e.get('title', ''))}</h3>"
        f"<div class='muted'>{len(e.get('items', []))} pages</div></a>" for e in extra) + "</div>")
write("index.html", page("Home", "".join(home), 0, toc=False))

# ---------------- graph ----------------
gbody = ("<div class='gwrap'><div class='glegend'><b>Knowledge graph</b><br>Every part, section and topic. Bright dots are done, grey are upcoming. "
         "Scroll to zoom, drag to move, click a dot to open it.</div><div id='graph'></div></div>"
         "<script src='assets/force-graph.min.js'></script><script src='graph.js'></script>")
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
