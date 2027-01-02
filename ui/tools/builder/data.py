"""The data that the browser loads: the sidebar (data.js) and the graph (graph-data.js)."""

# The short names of the parts, in order: on the front page and in the graph.
TILES = ["Python", "Algorithms", "Maths", "Classical ML", "Deep learning", "Transformers", "Vision", "NLP", "LLMs", "Agents", "Search and RAG", "MLOps"]


def sidebar(site):
    # NAV: parts -> sections -> items: first what the reader can open, in the order of Previous / Next, then the topics with no page yet. Item: [id, title, url, kind] with kind topic, read, or
    # guide (then a 5th field lists the guide's pages as [title, url]).
    nav = []
    for p in site.parts:
        secs = []
        for s in site.sections_of[p]:
            row = lambda t: [t["id"], t["task"], t["url"] or "", "topic"]
            it = [row(t) for t in site.topics_in(p, s, True)]
            it += [[r["id"], r["title"], r["url"], "read"] for r in site.reads_in(p, s)]
            it += [[g["id"], g["title"], g["url"], "guide", [[x["title"], x["url"]] for x in g["sections"]] + [["Whole guide on one page", g["all_url"]]]]
                   for g in site.guides_in(p, s)]
            it += [row(t) for t in site.topics_in(p, s, False)]
            secs.append([s, it])
        nav.append(dict(t=p, u=site.part_url[p], y=site.syllabus.get(p, {}).get("url", ""), x=site.expert_url[p], s=secs))
    return nav


def graph(site):
    # graph: root -> parts -> sections -> topics, long reads and guides, plus "next" links inside a section
    gn, gl = [dict(id="root", n="BackpropBytes", g=0, k=0, u="index.html")], []
    for pi, p in enumerate(site.parts, 1):
        gn.append(dict(id="p%d" % pi, n=p[:3] + TILES[pi - 1], g=pi, k=1, u=site.part_url[p]))
        gl.append(["root", "p%d" % pi])
        for si, s in enumerate(site.sections_of[p]):
            sid = "s%d_%d" % (pi, si)
            gn.append(dict(id=sid, n=s, g=pi, k=2, u=site.sec_url(p, s)))
            gl.append(["p%d" % pi, sid])
            prev = None
            for t in [x for x in site.topics if x["part"] == p and x["section"] == s]:
                tid = "t%d" % t["id"]
                gn.append(dict(id=tid, n=t["task"], g=pi, k=3, d=1 if t["page"] else 0, u=t["url"] or "%s#t%d" % (site.part_url[p], t["id"])))
                gl.append([sid, tid])
                if prev:
                    gl.append([prev, tid, 1])
                prev = tid
            for r in site.reads_in(p, s):
                gn.append(dict(id=r["id"], n=r["title"], g=pi, k=3, d=1, r="long read", u=r["url"]))
                gl.append([sid, r["id"]])
            for g in site.guides_in(p, s):
                gn.append(dict(id=g["id"], n=g["title"], g=pi, k=3, d=1, r="guide", u=g["url"]))
                gl.append([sid, g["id"]])
    return dict(nodes=gn, links=gl)
