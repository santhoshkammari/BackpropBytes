import json, os, sys, tempfile, unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import tree
from builder.layout import short, size_svgs
from builder.notes import study_log
from builder.pages import tabs
from builder.search import search_index, words
from builder.site import THEME
from builder.text import lift_fences, link_names, list_breaks


class Text(unittest.TestCase):
    def test_a_list_right_under_a_line_gets_a_blank_line(self):
        self.assertEqual(list_breaks("Inputs:\n- a\n- b"), "Inputs:\n\n- a\n- b")

    def test_a_nested_list_gets_four_spaces(self):
        self.assertEqual(list_breaks("- a\n  - b"), "- a\n    - b")

    def test_code_is_left_alone(self):
        code = "```\nx:\n- a\n  - b\n__init__ https://a.org\n```"
        self.assertEqual(list_breaks(code), code)
        self.assertEqual(link_names(code), code)

    def test_a_fence_under_a_list_item_moves_to_the_left_edge(self):
        self.assertIn("\n```python\nx = 1\n```\n", lift_fences("- a\n  ```python\n  x = 1\n  ```\n"))

    def test_addresses_and_names(self):
        self.assertEqual(link_names("See https://a.org/b. Then __init__."), "See <https://a.org/b>. Then `__init__`.")
        self.assertEqual(link_names("[x](https://a.org)"), "[x](https://a.org)")


class Notes(unittest.TestCase):
    def test_the_log_goes_and_the_text_stays(self):
        page = study_log("# T\n**Status:** draft\n\n## Idea\nText [checked].\n\n## Next targets\n- more\n\n## What is still missing\nX.\n")
        self.assertIn("## Idea\n\nText.", page)
        self.assertIn("## Not covered on this page", page)
        for gone in ("Status", "[checked]", "Next targets", "- more"):
            self.assertNotIn(gone, page)


class Search(unittest.TestCase):
    def test_words(self):
        self.assertEqual(words("K-means, café"), (["k", "means", "cafe"], ["kmeans"]))

    def test_only_words_of_the_article_are_in_the_index(self):
        rows = [["One", "", "a.html", 4], ["Two", "", "b.html", 4]]
        index = search_index(rows, {"a.html": "<nav>menu</nav><article>softmax</article>", "b.html": "<article>softmax loss</article>"})
        self.assertEqual(index["words"], "loss softmax")


class Layout(unittest.TestCase):
    def test_a_drawing_gets_its_size_from_its_viewbox(self):
        self.assertIn('style="width:110px;min-width:75px"', size_svgs('<svg viewBox="0 0 100 50">'))

    def test_a_long_description_is_cut(self):
        self.assertLessEqual(len(short("word " * 100)), 180)

    def test_the_theme_files_are_there(self):
        self.assertEqual({"style.css", "site.js", "graph.js", "search.js"} - set(os.listdir(THEME)), set())


class Tabs(unittest.TestCase):
    def test_a_written_tab_an_empty_tab_and_no_id_twice(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "content", "pages"))
            with open(os.path.join(d, "content", "pages", "01.technical.md"), "w", encoding="utf-8") as f:
                f.write("# Title\n\n## Sources\n\nText.\n")
            h = tabs(SimpleNamespace(src=os.path.join(d, "content"), by_id={}), "content/pages/01.md", '<article><h2 id="sources">Sources</h2></article>')
        self.assertEqual(h.count("<section class='tab'"), 4)
        self.assertEqual(h.count("Not written yet."), 2)
        self.assertIn('<h2 id="sources_1">Sources</h2>\n<p>Text.</p>', h)
        self.assertNotIn("Title", h)


class Tree(unittest.TestCase):
    def test_a_small_curriculum(self):
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "pages"))
            files = {"todos.md": "| 1 | 01 Basics | Lists | What a list is | ✅ Done |\n| 2 | 01 Basics | Lists | Slices | ⬜ |\n",
                     "pages/01.md": "# What a list is\n", "placement.json": json.dumps({"reads": {}, "guides": {}})}
            for name, text in files.items():
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
            t = tree.load(d)
        self.assertEqual([x["url"] for x in t["topics"]], ["learn/01-what-a-list-is.html", None])
        self.assertEqual(t["order"], [("What a list is", "learn/01-what-a-list-is.html")])
        self.assertEqual(t["sec_url"]("01 Basics", "Lists"), "parts/01-basics.html#lists")


if __name__ == "__main__":
    unittest.main()
