"""The BackpropBytes mapping tree: one map of every page on the site.

Usage: python tools/tree.py content        writes content/tree.json and checks placement.json
       (tools/build.py imports load() from here, so the site and tree.json never disagree)

Shape of content/tree.json:
  parts[]      {id, title, url, syllabus, deep_dives[], cheatsheets[], sections[]}
  cheatsheets[] {title, url, source}   one-page cheat sheets, linked from the part page
  sections[]   {id, title, url, nodes[]}
  nodes[]      one of
               topic  {kind:"topic", id:"t12", title, status, url|null, source, deep_dives[]}
               read   {kind:"read",  id:"read-ch10-01", title, url, old_url, source}
               guide  {kind:"guide", id:"guide-vllm", title, url, source, pages[{title,url}]}
  order[]      every page URL in reading order (this is what Previous / Next follow)
  redirects{}  old URL -> new URL (each old URL gets a small redirect page)

Inputs (all under content/):
  todos.md, pages/NN.md, map.json, topics/, syllabus/NN.md   the curriculum (see tools/build.py)
  book/chNN/MM-slug.md                                         long reads (text of the old "book")
  deepdives/<name>/NN-slug.md                                  guides, e.g. the vLLM deep dive
  cheatsheets/NN-*.md                                          one-page cheat sheet for part NN
  placement.json                                               where each long read and guide sits
"""
import glob, html, json, os, re, sys


def slug(s):
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower() or "x"


def _title(text, fallback):
    m = re.search(r"^#\s+(.+)$", text, re.M)
    return m.group(1).strip() if m else fallback


def load(SRC):
    # ---------- curriculum ----------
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
    sec_url = lambda p, s: "%s#%s" % (part_url[p], slug(s))

    mp = {}
    if os.path.isfile(os.path.join(SRC, "map.json")):
        mp = {int(k): v for k, v in json.load(open(os.path.join(SRC, "map.json"))).items()}
    folder_topic = {f: k for k, v in mp.items() for f in v}

    for t in topics:
        p = os.path.join(SRC, "pages", "%02d.md" % t["id"])
        t["page"] = open(p, encoding="utf-8").read() if os.path.isfile(p) else None
        t["url"] = "learn/%02d-%s.html" % (t["id"], slug(t["task"])) if t["page"] else None

    dives = []
    tdir = os.path.join(SRC, "topics")
    for d in sorted(os.listdir(tdir)) if os.path.isdir(tdir) else []:
        p = os.path.join(tdir, d, "report.md")
        if not os.path.isfile(p):
            p = os.path.join(tdir, d, "report", "README.md")
        if not os.path.isfile(p):
            continue
        text = open(p, encoding="utf-8").read()
        if len(text) < 500:
            continue  # empty placeholder, nothing to show yet
        tid = folder_topic.get(d)
        if tid:
            part = by_id[tid]["part"]
        else:
            pm = re.search(r"^\*\*Part:\*\*\s*(.+)$", text, re.M | re.I)
            name = pm.group(1).split(">")[0].strip().lower() if pm else ("large language models" if "vllm" in d else "")
            part = next((x for x in parts if name and name in x.lower()), parts[0])
        dives.append(dict(folder=d, title=_title(text, d), part=part, topic=tid, text=text,
                          url="topics/%s.html" % slug(d), source=os.path.relpath(p, os.path.dirname(SRC))))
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

    # ---------- placement ----------
    pl = json.load(open(os.path.join(SRC, "placement.json"), encoding="utf-8"))

    def place(where, what):
        num, _, start = [x.strip() for x in where.partition("|")]
        p = next((x for x in parts if x[:2] == num), None)
        if not p:
            sys.exit("placement.json: %s -> no part %r" % (what, num))
        hits = [s for s in sections_of[p] if s.lower().startswith(start.lower())]
        if len(hits) != 1:
            sys.exit("placement.json: %s -> %r matches %d sections in %s" % (what, where, len(hits), p))
        return p, hits[0]

    # ---------- long reads (from content/book) ----------
    reads, used = [], set()
    chap_short = {}
    for d in sorted(glob.glob(os.path.join(SRC, "book", "ch[0-9][0-9]"))):
        ch = os.path.basename(d)
        intro = os.path.join(d, "_chapter.md")
        full = _title(open(intro, encoding="utf-8").read(), ch) if os.path.isfile(intro) else ch
        chap_short[ch] = re.sub(r"^Chapter\s+\d+:\s*", "", full)
        for f in sorted(glob.glob(os.path.join(d, "[0-9][0-9]-*.md"))):
            stem = os.path.basename(f)[:-3]
            key = "%s/%s" % (ch, stem)
            where = pl["reads"].get(key)
            if not where:
                sys.exit("placement.json: no place for %s (add \"%s\": \"NN | Section\")" % (key, key))
            text = open(f, encoding="utf-8").read()
            title = _title(text, stem)
            if title.lower().startswith("nice to know"):
                rest = title[len("nice to know"):].strip(" :—-")
                title = "Nice to know: " + (rest if rest else chap_short[ch])
                s = slug(chap_short[ch]) + "-" + slug(title)
            else:
                s = slug(title)
            base, k = s, 2
            while s in used:
                s, k = "%s-%d" % (base, k), k + 1
            used.add(s)
            p, sec = place(where, key)
            reads.append(dict(id="read-%s-%s" % (ch, stem[:2]), title=title, text=text, part=p, section=sec,
                              url="notes/%s.html" % s, old_url="book/%s-%s.html" % (ch, stem), chapter=ch,
                              source=os.path.relpath(f, os.path.dirname(SRC))))

    # ---------- guides (from content/deepdives) ----------
    guides = []
    for ddir in sorted(glob.glob(os.path.join(SRC, "deepdives", "*"))):
        name = os.path.basename(ddir)
        files = sorted(glob.glob(os.path.join(ddir, "[0-9][0-9]-*.md")))
        if not files:
            continue
        where = pl.get("guides", {}).get(name)
        if not where:
            sys.exit("placement.json: no place for guide %r (add it under \"guides\")" % name)
        secs = []
        for f in files:
            text = open(f, encoding="utf-8").read()
            stem = os.path.basename(f)[:-3]
            secs.append(dict(num=stem[:2], slug=stem, title=_title(text, stem), text=text,
                             url="%s/%s.html" % (name, stem), source=os.path.relpath(f, os.path.dirname(SRC))))
        p, sec = place(where, name)
        ov = secs[0]
        guides.append(dict(id="guide-" + name, name=name, title=ov["title"], overview=ov, sections=secs[1:],
                           part=p, section=sec, url="%s/index.html" % name, all_url="%s/all.html" % name,
                           source=os.path.relpath(ddir, os.path.dirname(SRC))))

    # ---------- cheat sheets (from content/cheatsheets) ----------
    cheatsheets = []
    for f in sorted(glob.glob(os.path.join(SRC, "cheatsheets", "[0-9][0-9]-*.md"))):
        num = os.path.basename(f)[:2]
        p = next((x for x in parts if x[:2] == num), None)
        if not p:
            sys.exit("cheatsheets: %s -> no part %s" % (os.path.basename(f), num))
        text = open(f, encoding="utf-8").read()
        cheatsheets.append(dict(id="cheat-" + num, title=_title(text, "Cheat sheet"), text=text, part=p,
                                url="cheatsheets/%s.html" % part_slug[p],
                                source=os.path.relpath(f, os.path.dirname(SRC))))

    # ---------- reading order ----------
    order = []  # (title, url)
    for p in parts:
        for s in sections_of[p]:
            order += [(t["task"], t["url"]) for t in topics if t["part"] == p and t["section"] == s and t["url"]]
            order += [(r["title"], r["url"]) for r in reads if r["part"] == p and r["section"] == s]
            for g in guides:
                if g["part"] == p and g["section"] == s:
                    order.append((g["title"], g["url"]))
                    order += [(x["title"], x["url"]) for x in g["sections"]]
        order += [(c["title"], c["url"]) for c in cheatsheets if c["part"] == p]

    # ---------- redirects ----------
    redirects = {r["old_url"]: r["url"] for r in reads}
    for ch in chap_short:
        rs = [r for r in reads if r["chapter"] == ch]
        if rs:
            cnt = {}
            for r in rs:
                cnt[r["part"]] = cnt.get(r["part"], 0) + 1
            p = max(cnt, key=cnt.get)  # the part that got most of this chapter, at its first section
            r0 = next(r for r in rs if r["part"] == p)
            redirects["book/%s.html" % ch] = sec_url(p, r0["section"])
    if reads:
        redirects["book/index.html"] = "index.html#parts"

    # ---------- the tree ----------
    tree_parts = []
    for pi, p in enumerate(parts, 1):
        secs = []
        for si, s in enumerate(sections_of[p]):
            nodes = [dict(kind="topic", id="t%d" % t["id"], title=t["task"], status=t["status"], url=t["url"],
                          source="content/pages/%02d.md" % t["id"] if t["page"] else None,
                          deep_dives=[dict(title=d["title"], url=d["url"], source=d["source"]) for d in dives_of.get(t["id"], [])])
                     for t in topics if t["part"] == p and t["section"] == s]
            nodes += [dict(kind="read", id=r["id"], title=r["title"], url=r["url"], old_url=r["old_url"], source=r["source"])
                      for r in reads if r["part"] == p and r["section"] == s]
            nodes += [dict(kind="guide", id=g["id"], title=g["title"], url=g["url"], source=g["source"],
                           pages=[dict(title=x["title"], url=x["url"]) for x in g["sections"]]
                           + [dict(title="The whole guide on one page", url=g["all_url"])])
                      for g in guides if g["part"] == p and g["section"] == s]
            secs.append(dict(id="s%d_%d" % (pi, si), title=s, url=sec_url(p, s), nodes=nodes))
        tree_parts.append(dict(id="p%d" % pi, title=p, url=part_url[p], syllabus=syllabus.get(p, {}).get("url"),
                               deep_dives=[dict(title=d["title"], url=d["url"], source=d["source"])
                                           for d in dives if d["part"] == p and not d["topic"]],
                               cheatsheets=[dict(title=c["title"], url=c["url"], source=c["source"])
                                            for c in cheatsheets if c["part"] == p],
                               sections=secs))
    tree = {"_about": "Generated by tools/tree.py from content/ (todos.md, pages/, map.json, topics/, book/, deepdives/, "
                      "placement.json). Do not edit by hand: change the sources or placement.json, then run "
                      "python tools/tree.py content. URLs are relative to the site root.",
            "site": "https://santhoshkammari.github.io/BackpropBytes/",
            "parts": tree_parts, "order": [u for _, u in order], "redirects": redirects}

    return dict(topics=topics, by_id=by_id, parts=parts, part_slug=part_slug, part_url=part_url,
                sections_of=sections_of, sec_url=sec_url, dives=dives, dives_of=dives_of, syllabus=syllabus,
                reads=reads, guides=guides, cheatsheets=cheatsheets, order=order, redirects=redirects, tree=tree)


def dump(T, SRC):
    with open(os.path.join(SRC, "tree.json"), "w", encoding="utf-8") as f:
        json.dump(T["tree"], f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "content"
    T = load(src)
    dump(T, src)
    print(json.dumps({"parts": len(T["parts"]), "topics": len(T["topics"]), "long_reads": len(T["reads"]),
                      "guides": [g["name"] for g in T["guides"]], "cheatsheets": len(T["cheatsheets"]),
                      "pages_in_order": len(T["order"]), "redirects": len(T["redirects"])}))
