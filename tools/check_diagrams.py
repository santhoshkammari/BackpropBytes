"""Check hand-drawn SVG diagrams in markdown pages.

Usage: python tools/check_diagrams.py FILE_OR_DIR [...]
Each diagram is a block like:
    <figure class="dg"><svg viewBox="0 0 W H" role="img" aria-label="...">...</svg>
    <figcaption>Plain words.</figcaption></figure>
Rules checked: well-formed XML, viewBox width <= 600, role/aria-label,
<title> and <desc> for screen readers, figcaption, no blank line inside the
block (markdown would break it), no hard-coded colors (use the classes in
assets/diagrams.css), no <style>/<script>/event attributes, unique ids per page,
every url(#id) resolves, font-size >= 11. Every mermaid block needs an
accTitle: line and an accDescr: (or accDescr { ... }) line.
Exit code 1 if any problem.
"""
import os, re, sys
import xml.etree.ElementTree as ET

SVGNS = "{http://www.w3.org/2000/svg}"
COLOR_ATTRS = ("fill", "stroke", "color", "stop-color", "flood-color")
OK_COLORS = {"none", "currentcolor", "inherit", "transparent", "context-stroke", "context-fill"}
FIG = re.compile(r'<figure class="dg">(.*?)</figure>', re.S)
MERMAID = re.compile(r'^```mermaid[ \t]*\n(.*?)^```[ \t]*$', re.M | re.S)


def check_file(path):
    errs = []
    text = open(path, encoding="utf-8").read()
    ids = {}
    n = 0
    for m in FIG.finditer(text):
        n += 1
        block = m.group(0)
        line = text.count("\n", 0, m.start()) + 1
        where = f"{path}:{line}"
        start = text.rfind("\n", 0, m.start()) + 1
        if text[start:m.start()].strip():
            errs.append(f"{where}: <figure> must start at the beginning of a line")
        if re.search(r"\n[ \t]*\n", block):
            errs.append(f"{where}: blank line inside the figure (breaks markdown)")
        if "<figcaption>" not in block:
            errs.append(f"{where}: no <figcaption>")
        sm = re.search(r"<svg\b.*?</svg>", block, re.S)
        if not sm:
            errs.append(f"{where}: no <svg>")
            continue
        src = sm.group(0)
        if "xmlns=" not in src[:300]:
            src = src.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
        try:
            root = ET.fromstring(src)
        except ET.ParseError as e:
            errs.append(f"{where}: SVG is not well-formed XML: {e}")
            continue
        vb = root.get("viewBox", "").split()
        if len(vb) != 4:
            errs.append(f"{where}: <svg> needs viewBox")
        elif float(vb[2]) > 600:
            errs.append(f"{where}: viewBox width {vb[2]} > 600 (too small on a phone)")
        if root.get("role") != "img" or not root.get("aria-label"):
            errs.append(f"{where}: <svg> needs role=\"img\" and aria-label")
        title = root.find(SVGNS + "title")
        if title is None or not "".join(title.itertext()).strip():
            errs.append(f"{where}: <svg> needs a non-empty <title> for screen readers")
        desc = root.find(SVGNS + "desc")
        if desc is None or not "".join(desc.itertext()).strip():
            errs.append(f"{where}: <svg> needs a non-empty <desc> for screen readers")
        local_ids = set()
        for el in root.iter():
            tag = el.tag.replace(SVGNS, "")
            if tag in ("style", "script", "foreignObject", "image"):
                errs.append(f"{where}: <{tag}> not allowed")
            for k, v in el.attrib.items():
                kl = k.lower()
                if kl.startswith("on"):
                    errs.append(f"{where}: event attribute {k} not allowed")
                if kl in COLOR_ATTRS and v.strip().lower() not in OK_COLORS and not v.startswith("url(#"):
                    errs.append(f"{where}: hard-coded {k}=\"{v}\" on <{tag}>; use a class from diagrams.css")
                if kl == "style" and re.search(r"(fill|stroke|color)\s*:", v):
                    errs.append(f"{where}: color in style=\"{v}\"; use a class")
                if kl == "font-size":
                    try:
                        if float(re.sub(r"[a-z]+$", "", v)) < 11:
                            errs.append(f"{where}: font-size {v} < 11")
                    except ValueError:
                        pass
                if kl.endswith("href") and not v.startswith("#"):
                    errs.append(f"{where}: external link {v} not allowed in SVG")
                for ref in re.findall(r"url\(#([^)]+)\)", v):
                    local_ids.add(("ref", ref))
            if el.get("id"):
                i = el.get("id")
                if i in ids:
                    errs.append(f"{where}: id \"{i}\" used twice on this page (first at {ids[i]})")
                ids[i] = where
                local_ids.add(("id", i))
        for kind, ref in local_ids:
            if kind == "ref" and ("id", ref) not in local_ids:
                errs.append(f"{where}: url(#{ref}) has no matching id in this <svg>")
    for m in MERMAID.finditer(text):
        n += 1
        block = m.group(1)
        where = f"{path}:{text.count(chr(10), 0, m.start()) + 1}"
        if not re.search(r"^[ \t]*accTitle[ \t]*:[ \t]*\S", block, re.M):
            errs.append(f'{where}: mermaid diagram needs a line "accTitle: <title>"')
        if not re.search(r"^[ \t]*accDescr[ \t]*(:[ \t]*\S|\{)", block, re.M):
            errs.append(f'{where}: mermaid diagram needs a line "accDescr: <description>" or accDescr {{ ... }}')
    return n, errs


def main(args):
    files = []
    for a in args:
        if os.path.isdir(a):
            for d, _, fs in os.walk(a):
                files += [os.path.join(d, f) for f in fs if f.endswith(".md")]
        else:
            files.append(a)
    total, bad = 0, []
    for f in sorted(files):
        n, e = check_file(f)
        total += n
        bad += e
    for e in bad:
        print(e)
    print(f"checked {total} diagrams in {len(files)} files, {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
