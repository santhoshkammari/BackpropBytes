"""Open every address in content/experts/ and list the dead ones.

Usage: python ui/tools/check_links.py

Needs the internet. A site that refuses a script (403, 429) is listed to open by hand, and is not counted as dead.
For a YouTube video it prints the title that YouTube gives, because a deleted video still has a page.
"""
import glob, json, re, sys, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor


def look(url):
    video = re.match(r"https://(www\.youtube\.com/(watch|live|playlist)|youtu\.be/)", url)
    ask = "https://www.youtube.com/oembed?format=json&url=" + urllib.parse.quote(url, safe="") if video else url.partition("#")[0]
    try:
        with urllib.request.urlopen(urllib.request.Request(ask, headers={"User-Agent": "Mozilla/5.0"}), timeout=40) as r:
            return ("video", json.load(r)["title"]) if video else ("moved", r.url) if r.url.rstrip("/") != ask.rstrip("/") else ("ok", "")
    except urllib.error.HTTPError as e:
        if video and e.code == 401:
            return "video", "(it is there, but its owner hides the title from scripts)"
        return "dead" if e.code in (400, 404, 410) else "by hand", e.code
    except Exception as e:
        return "by hand", e


urls = sorted({u for f in glob.glob("content/experts/*.md") for u in re.findall(r"\]\((https://(?:[^\s()]|\([^\s()]*\))+)\)", open(f, encoding="utf-8").read())})
with ThreadPoolExecutor(8) as pool:
    found = list(zip(urls, pool.map(look, urls)))
for url, (state, more) in sorted(found, key=lambda x: x[1][0]):
    if state != "ok":
        print(state, url, more)
print("%d addresses, %d dead" % (len(urls), sum(s == "dead" for _, (s, _) in found)))
sys.exit(any(s == "dead" for _, (s, _) in found))
