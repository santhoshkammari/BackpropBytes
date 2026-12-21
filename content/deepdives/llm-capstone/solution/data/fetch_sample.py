"""Fetch the 400-story sample used by the reference solution (network once).

Source: TinyStories (Ronen Eldan, Yuanzhi Li), https://huggingface.co/datasets/roneneldan/TinyStories,
licensed CDLA-Sharing-1.0, paper arXiv:2305.07759. Run from solution/:  python data/fetch_sample.py
"""
import json
import pathlib
import urllib.request

API = ("https://datasets-server.huggingface.co/rows?dataset=roneneldan%2FTinyStories"
       "&config=default&split=train&offset={offset}&length=100")
OUT = pathlib.Path(__file__).with_name("stories.txt")

stories = []
for offset in range(0, 400, 100):
    with urllib.request.urlopen(API.format(offset=offset), timeout=60) as r:
        rows = json.load(r)["rows"]
    stories += [row["row"]["text"].strip() for row in rows]
OUT.write_text("\n\n".join(stories) + "\n", encoding="utf-8")
print("wrote %d stories, %d bytes, to %s" % (len(stories), OUT.stat().st_size, OUT))
