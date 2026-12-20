"""Generate the social preview images (1200x630) for the home page and the 12 parts.

Each card is a single SVG in the site theme (dark warm palette, Instrument Serif headings,
IBM Plex Mono labels, coral rules, a small knowledge-graph motif), rasterized to PNG with
headless Chrome and committed under assets/og/ so the deploy needs no rasterizer.

Usage: python tools/og.py content assets/og
"""
import base64, html, os, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tree as treemod

W, H = 1200, 630
BG, FG, MUT, FAINT, BAND, INK = "#0c0e12", "#ebdbb2", "#928374", "#1a1e24", "#13161c", "#f87f4a"
# Same palette as the knowledge graph page (graph.js), one colour per part.
PAL = ["#f87f4a", "#fabd2f", "#b8bb26", "#8ec07c", "#83a598", "#d3869b",
       "#fe8019", "#fb4934", "#ebdbb2", "#689d6a", "#d79921", "#458588", "#b16286"]

# Title line breaks chosen for the current part names; anything new wraps by words.
LINES = {
    1: ["Python &", "Scientific Computing"],
    2: ["Data Structures &", "Algorithms", "(Coding Interviews)"],
    3: ["Mathematical", "Foundations"],
    4: ["Classical Machine", "Learning"],
    5: ["Deep Learning"],
    6: ["Sequence Models &", "Transformers"],
    7: ["Computer Vision"],
    8: ["NLP & Applications"],
    9: ["Large Language", "Models"],
    10: ["Agents"],
    11: ["Retrieval, Search &", "Generative Models"],
    12: ["MLOps"],
}


def esc(s):
    return html.escape(str(s), quote=True)


def font_face(family, path, style="normal", weight="400"):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return ('@font-face{font-family:"%s";font-style:%s;font-weight:%s;'
            'src:url(data:font/woff2;base64,%s) format("woff2")}' % (family, style, weight, b64))


def text(x, y, s, size, fill=FG, family="Instrument Serif", anchor="start", italic=False,
         weight=None, ls=None, opacity=None):
    a = ' text-anchor="%s"' % anchor if anchor != "start" else ""
    i = ' font-style="italic"' if italic else ""
    w = ' font-weight="%s"' % weight if weight else ""
    l = ' letter-spacing="%s"' % ls if ls else ""
    o = ' opacity="%s"' % opacity if opacity is not None else ""
    return ('<text x="%s" y="%s" font-family="%s" font-size="%s" fill="%s"%s%s%s%s%s>%s</text>'
            % (x, y, family, size, fill, a, i, w, l, o, esc(s)))


def wrap(title, max_chars=26):
    lines, cur = [], ""
    for word in title.split():
        if cur and len(cur) + 1 + len(word) > max_chars:
            lines.append(cur)
            cur = word
        else:
            cur = (cur + " " + word).strip()
    if cur:
        lines.append(cur)
    return lines


def header(label):
    return ('<g>'
            '<text x="64" y="72" font-family="Instrument Serif" font-size="34" fill="%s">'
            'backprop<tspan font-style="italic" fill="%s">bytes</tspan></text>' % (FG, INK) +
            text(1136, 68, label, 15, MUT, "IBM Plex Mono", "end", ls="2") +
            '<rect x="64" y="93" width="1072" height="1" fill="%s"/>' % FAINT +
            '<rect x="64" y="92" width="54" height="3" fill="%s"/></g>' % INK)


def footer():
    return ('<g><rect x="64" y="556" width="1072" height="1" fill="%s"/>' % FAINT +
            '<circle cx="70" cy="590" r="3" fill="%s"/>' % INK +
            text(84, 595, "ai from zero to hero, one topic at a time.", 16, MUT, "IBM Plex Mono") +
            text(1136, 595, "santhoshkammari.github.io/BackpropBytes", 14, MUT, "IBM Plex Mono", "end") +
            "</g>")


def node(cx, cy, r, fill, opacity=1.0, glow=0):
    g = ('<circle cx="%s" cy="%s" r="%s" fill="%s" opacity=".12"/>' % (cx, cy, glow, fill)) if glow else ""
    return g + '<circle cx="%s" cy="%s" r="%s" fill="%s" opacity="%s"/>' % (cx, cy, r, fill, opacity)


def links(cx, cy, pts, accent):
    out = []
    for k, (x, y) in enumerate(pts):
        out.append('<line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-opacity=".20"/>' % (cx, cy, x, y, accent))
        x2, y2 = pts[(k + 1) % len(pts)]
        out.append('<line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-opacity=".06"/>' % (x, y, x2, y2, FG))
        if len(pts) > 4:
            x3, y3 = pts[(k + 3) % len(pts)]
            out.append('<line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-opacity=".04"/>' % (x, y, x3, y3, FG))
    return "".join(out)


def ring(cx, cy, r):
    return ('<circle cx="%s" cy="%s" r="%s" fill="none" stroke="%s" stroke-dasharray="2 7"/>'
            % (cx, cy, r, FAINT))


def part_graph(n, accent, cx=950, cy=300, R=112):
    import math
    pts = []
    for k in range(n):
        a = math.radians(-90 + 360 * k / n)
        jr = R + ((k * 37) % 23) - 11
        pts.append((round(cx + jr * math.cos(a), 1), round(cy + jr * math.sin(a), 1)))
    out = [ring(cx, cy, R), links(cx, cy, pts, accent)]
    out.append(node(cx, cy, 9, accent, glow=30))
    for k, (x, y) in enumerate(pts):
        out.append(node(x, y, 4.2 if k == 0 else 3.4, accent if k == 0 else FG, 0.95 if k == 0 else 0.62))
    return "".join(out)


def root_graph(parts, cx=950, cy=300, R=150):
    import math
    pts = []
    for k in range(parts):
        a = math.radians(-90 + 360 * k / parts)
        jr = R + ((k * 29) % 17) - 8
        pts.append((round(cx + jr * math.cos(a), 1), round(cy + jr * math.sin(a), 1)))
    out = [ring(cx, cy, R), links(cx, cy, pts, INK)]
    out.append(node(cx, cy, 10, INK, glow=34))
    for k, (x, y) in enumerate(pts):
        out.append(node(x, y, 5.2, PAL[k % len(PAL)], glow=14))
    return "".join(out)


def svg_doc(body, fonts):
    style = "".join(fonts)
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">'
            '<defs><style>%s</style>'
            '<pattern id="dots" width="24" height="24" patternUnits="userSpaceOnUse">'
            '<circle cx="1" cy="1" r="1" fill="#fff" opacity=".035"/></pattern>'
            '<radialGradient id="g1" cx=".78" cy=".18" r=".7">'
            '<stop offset="0" stop-color="#fe8719" stop-opacity=".10"/><stop offset="1" stop-color="#fe8719" stop-opacity="0"/></radialGradient>'
            '<radialGradient id="g2" cx=".16" cy=".82" r=".65">'
            '<stop offset="0" stop-color="#458588" stop-opacity=".10"/><stop offset="1" stop-color="#458588" stop-opacity="0"/></radialGradient>'
            '</defs>'
            '<rect width="%d" height="%d" fill="%s"/><rect width="%d" height="%d" fill="url(#g1)"/>'
            '<rect width="%d" height="%d" fill="url(#g2)"/><rect width="%d" height="%d" fill="url(#dots)"/>%s</svg>'
            % (W, H, W, H, style, W, H, BG, W, H, W, H, W, H, body))


def part_card(i, part, sections, topics, fonts):
    accent = PAL[(i - 1) % len(PAL)]
    lines = LINES.get(i) or wrap(part)
    size = 62 if len(lines) <= 2 else 54
    lh = int(size * 1.16)
    last = 382 if len(lines) == 2 else (414 if len(lines) == 3 else 350)
    first = last - lh * (len(lines) - 1)
    title = "".join(text(300, first + k * lh, ln, size) for k, ln in enumerate(lines))
    meta_y = last + 58
    body = (header("PART %02d / 12" % i) +
            text(56, last, "%02d" % i, 190, INK, opacity=".92") +
            title +
            '<circle cx="306" cy="%d" r="3" fill="%s"/>' % (meta_y - 6, INK) +
            text(320, meta_y, "%d sections · %d topics" % (sections, topics), 17, MUT, "IBM Plex Mono") +
            part_graph(sections, accent) +
            footer())
    return svg_doc(body, fonts)


def home_card(parts, topics, dives, subs, fonts):
    body = (header("THE CURRICULUM") +
            '<text x="64" y="272" font-family="Instrument Serif" font-size="108" fill="%s">'
            'backprop<tspan font-style="italic" fill="%s">bytes</tspan></text>' % (FG, INK) +
            text(64, 330, "AI from zero to hero, one topic at a time.", 26, MUT) +
            text(64, 366, "Short pages: the idea, a picture, a little code, recall questions.", 17, MUT, "IBM Plex Mono") +
            text(64, 430, "%d parts · %d topics · %d deep dives · %s subtopics" % (parts, topics, dives, format(subs, ",")),
                 16, INK, "IBM Plex Mono") +
            root_graph(parts) + footer())
    return svg_doc(body, fonts)


def render(svg, png):
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "card.html")
        raw = os.path.join(d, "card.png")
        with open(src, "w", encoding="utf-8") as f:
            f.write('<!doctype html><meta charset="utf-8"><style>html,body{margin:0;padding:0;'
                    'background:%s}svg{display:block}</style>%s' % (BG, svg))
        subprocess.run(["google-chrome", "--headless", "--disable-gpu", "--no-sandbox",
                        "--hide-scrollbars", "--force-device-scale-factor=1",
                        "--window-size=%d,%d" % (W, H), "--screenshot=" + raw, "file://" + src],
                       check=True, capture_output=True, timeout=120)
        try:  # flat-colour art: 128-colour palette keeps the files small with no visible loss
            from PIL import Image
            im = Image.open(raw).convert("RGB")
            im.quantize(colors=128, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG).save(png, optimize=True)
        except ImportError:
            import shutil
            shutil.copyfile(raw, png)


def main():
    src, out = sys.argv[1], sys.argv[2]
    T = treemod.load(src)
    parts, sections_of, topics = T["parts"], T["sections_of"], T["topics"]
    dives, syllabus = T["dives"], T["syllabus"]
    subs = sum(s["count"] for s in syllabus.values())
    os.makedirs(out, exist_ok=True)
    fonts = [font_face("Instrument Serif", os.path.join("assets/fonts", "instrument-serif-latin-400-normal.woff2")),
             font_face("Instrument Serif", os.path.join("assets/fonts", "instrument-serif-latin-400-italic.woff2"), "italic"),
             font_face("IBM Plex Mono", os.path.join("assets/fonts", "ibm-plex-mono-latin-400-normal.woff2")),
             font_face("IBM Plex Mono", os.path.join("assets/fonts", "ibm-plex-mono-latin-500-normal.woff2"), weight="500")]
    made = []
    png = os.path.join(out, "home.png")
    render(home_card(len(parts), len(topics), len(dives), subs, fonts), png)
    made.append(png)
    for i, p in enumerate(parts, 1):
        n = sum(1 for t in topics if t["part"] == p)
        png = os.path.join(out, "part%02d.png" % i)
        render(part_card(i, p, len(sections_of[p]), n, fonts), png)
        made.append(png)
    print("\n".join(made))


if __name__ == "__main__":
    main()
