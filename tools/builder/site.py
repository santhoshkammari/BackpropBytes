"""Everything that is on the site, in one object. Each page function gets it as its first argument."""
import json, os, shutil

import tree

from . import data
from .search import search_index

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THEME = os.path.join(ROOT, "theme")


def theme(name):
    with open(os.path.join(THEME, name), encoding="utf-8") as f:
        return f.read()


class Site:
    def __init__(self, src, out, version):
        self.src, self.out = src, out
        self.version = version  # added to our CSS and JS links, so that browsers fetch the new files after each deploy
        loaded = tree.load(src)
        # topics, by_id, parts, part_slug, part_url, sections_of, sec_url, dives, dives_of, syllabus,
        # reads, guides, order, redirects and tree: see load() in tools/tree.py
        self.__dict__.update(loaded)
        tree.dump(loaded, src)  # keep content/tree.json in step with what is built
        self.address = self.tree["site"]
        self.done_pages = [t for t in self.topics if t["page"]]
        self.published = []  # every page that page() gets a url for; becomes sitemap.xml
        self.bodies = {}  # url -> the HTML of the page; the search index is made from it
        self._place = {u: i for i, (_, u) in enumerate(self.order)}

    def topics_in(self, p, s, written):
        return [t for t in self.topics if t["part"] == p and t["section"] == s and bool(t["page"]) == written]

    def reads_in(self, p, s):
        return [r for r in self.reads if r["part"] == p and r["section"] == s]

    def guides_in(self, p, s):
        return [g for g in self.guides if g["part"] == p and g["section"] == s]

    def prev_next(self, url):
        i = self._place.get(url)
        if i is None:
            return None, None
        return (self.order[i - 1] if i else None), (self.order[i + 1] if i + 1 < len(self.order) else None)

    def write(self, rel, content):
        p = os.path.join(self.out, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)

    def write_files(self):
        """The files that are not pages: styles, scripts, data and assets. Call it last: the search needs every page."""
        pack = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"))
        self.write("style.css", theme("style.css"))
        self.write("site.js", theme("site.js").replace("?v=BUILD", "?v=" + self.version))
        self.write("graph.js", theme("graph.js"))
        self.write("data.js", "var NAV=%s;" % pack(data.sidebar(self)))  # every page loads this one, so it holds only the sidebar
        self.write("graph-data.js", "var GRAPH=%s;" % pack(data.graph(self)))  # home page and graph.html
        index = search_index(data.search_rows(self), self.bodies)
        self.write("search.js", "var BBI=%s;" % pack(index) + theme("search.js"))  # loaded when the reader starts to search
        self.write("tree.json", json.dumps(self.tree, ensure_ascii=False, indent=1))
        self.write(".nojekyll", "")
        assets = os.path.join(os.path.dirname(os.path.abspath(self.src)), "assets")
        if os.path.isdir(assets):
            shutil.copytree(assets, os.path.join(self.out, "assets"), dirs_exist_ok=True)
