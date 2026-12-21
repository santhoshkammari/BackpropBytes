"""Download California Housing to data/housing.csv (about 1.4 MB, git-ignored).

Usage, from content/projects/03-math-capstone:  python download_data.py
"""
import pathlib
import urllib.request

URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"

out = pathlib.Path(__file__).resolve().parent / "data" / "housing.csv"
if out.exists():
    print(f"already there: {out} ({out.stat().st_size:,} bytes)")
else:
    out.parent.mkdir(exist_ok=True)
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, out)
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")
