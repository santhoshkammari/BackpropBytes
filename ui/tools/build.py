"""Build the BackpropBytes static site.

Usage: python ui/tools/build.py content OUT_DIR

Inputs (all under content/):
  todos.md           every topic: | ID | Part | Section | Task | Status |
  parts/NN.md        the overview on the home page of part NN
  pages/NN.md        the Concept tab of topic ID NN, in ui/docs/TEMPLATE.md shape; NN.technical.md, NN.hands-on.md and
                     NN.interview.md are its other tabs (long reads have them too)
  map.json           topic ID -> list of deep-dive folders in topics/
  topics/<folder>/   long deep-dive notes (report.md or report/README.md)
  syllabus/NN.md     full syllabus outline for part NN
  experts/NN.md      the best free course or book for every topic of part NN
  book/chNN/*.md     long reads, shown under their curriculum section as notes/<slug>.html
  deepdives/<name>/  guides (e.g. vLLM), shown under their section as <name>/...
  placement.json     which section each long read and guide belongs to
The map of every page (parts > sections > topics, long reads, guides; reading order; redirects)
comes from ui/tools/tree.py and is written to content/tree.json and to the site as tree.json.
The work is done in ui/tools/builder/, the styles and browser scripts are in ui/theme/.
"""
import json, os, sys, time

from builder import pages
from builder.site import Site


def main(src, out):
    site = Site(src, out, version=(os.environ.get("GITHUB_SHA") or str(int(time.time())))[:10])
    pages.lessons(site)
    pages.long_reads(site)
    pages.guides(site)
    pages.redirects(site)
    pages.deep_dives(site)
    pages.syllabuses(site)
    pages.experts(site)
    pages.parts(site)
    pages.home(site)
    pages.graph_page(site)
    pages.library(site)
    pages.not_found(site)
    pages.for_search_engines(site)
    site.write_files()
    print(json.dumps({"parts": len(site.parts), "topics": len(site.topics), "done": sum(t["status"] == "done" for t in site.topics),
                      "topic_pages": len(site.done_pages), "deep_dives": len(site.dives), "syllabus_parts": len(site.syllabus),
                      "syllabus_subtopics": sum(s["count"] for s in site.syllabus.values())}))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
