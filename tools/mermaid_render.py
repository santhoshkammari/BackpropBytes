"""Pre-render Mermaid blocks to inline SVG at build time, with no browser and no mermaid.min.js.

Usage (from build.py or the command line):
    python tools/mermaid_render.py FILE.md      # print each block's SVG size

Supported: exactly the Mermaid subset this site uses.
  flowchart LR|TD|TB|BT|RL
      nodes: A[text] A(text) A{text} A[[text]] A([text]) A[(text)]
      edges: --> --- -.-> -.- <--> with |label| or -- label -->
      subgraph ID["title"] ... end
  sequenceDiagram
      participant/actor ID as Label
      A->>B: text   A-->>B: text   A->>A: self
      Note over A,B: text   Note over A: text   Note left of A: text   Note right of A: text
      loop/alt/opt/par/... label ... else label ... end

The SVG carries only class names; every color comes from assets/diagrams.css, which reads the
site theme variables, so light and dark work without re-rendering.
"""
import re
import sys
from xml.sax.saxutils import escape

MONO = 0.6  # advance width of one character of the mono font, in em
LH = 18     # line height of node labels
PAD_X, PAD_Y = 16, 11
NODE_GAP, RANK_GAP = 38, 56


class MermaidError(Exception):
    pass


# ---------------------------------------------------------------- helpers
def _esc(s):
    return escape(s, {'"': "&quot;"})


def _tw(s, size):
    return len(s) * size * MONO


def _lines(text):
    return text.replace("<br/>", "\n").replace("<br />", "\n").replace("<br>", "\n").split("\n") or [""]


def _num(v):
    return ("%.1f" % v).rstrip("0").rstrip(".")


def _clean(text):
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    return text.replace("\\n", "\n")


def _text(cx, cy, lines, cls, size, lh, anchor="middle"):
    """A multi-line SVG text block, each line its own tspan at an absolute baseline."""
    first = cy - (len(lines) - 1) * lh / 2 + size * 0.35
    spans = "".join('<tspan x="%s" y="%s">%s</tspan>' % (_num(cx), _num(first + k * lh), _esc(l))
                    for k, l in enumerate(lines))
    return '<text class="%s" text-anchor="%s">%s</text>' % (cls, anchor, spans)


class Box:
    """Keeps the drawn extent so the viewBox fits everything."""

    def __init__(self):
        self.x0 = self.y0 = 1e9
        self.x1 = self.y1 = -1e9

    def add(self, x, y):
        self.x0, self.y0 = min(self.x0, x), min(self.y0, y)
        self.x1, self.y1 = max(self.x1, x), max(self.y1, y)

    def rect(self, x, y, w, h):
        self.add(x, y)
        self.add(x + w, y + h)

    def wrap(self, body, margin=14, label="diagram"):
        w = max(self.x1 - self.x0, 1) + 2 * margin
        h = max(self.y1 - self.y0, 1) + 2 * margin
        dx, dy = margin - self.x0, margin - self.y0
        return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %s %s" role="img" '
                'aria-label="%s"><g transform="translate(%s,%s)">%s</g></svg>'
                % (_num(w), _num(h), _esc(label), _num(dx), _num(dy), body))


# ---------------------------------------------------------------- flowchart parsing
ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
PAIRS = {"[": ("]", "rect"), "(": (")", "round"), "{": ("}", "diamond")}
MULTI = {"[[": ("]]", "subroutine"), "[(": (")]", "cylinder"), "([": ("])", "stadium")}


def _read_shape(line, i):
    for op, (cl, shape) in MULTI.items():
        if line.startswith(op, i):
            opener, closer, j = op, cl, i + len(op)
            break
    else:
        opener = line[i]
        closer, shape = PAIRS[opener]
        j = i + 1
    depth, quoted, k = 0, False, j
    while k < len(line):
        c = line[k]
        if c == '"':
            quoted = not quoted
            k += 1
        elif quoted:
            k += 1
        elif line.startswith(opener, k):
            depth += 1
            k += len(opener)
        elif line.startswith(closer, k):
            if depth == 0:
                return _clean(line[j:k]), shape, k + len(closer)
            depth -= 1
            k += len(closer)
        else:
            k += 1
    raise MermaidError("unclosed %r in %r" % (opener, line))


def _read_link(line, i):
    s = line[i:]
    m = re.match(r"<-->\s*(?:\|([^|]*)\|)?", s)
    if m:
        return dict(label=_clean(m.group(1) or ""), dashed=False, arrow="both"), i + m.end()
    m = re.match(r"(-->|---|==>|-\.->|-\.-)\s*(?:\|([^|]*)\|)?", s)
    if m:
        tok = m.group(1)
        return dict(label=_clean(m.group(2) or ""), dashed=tok.startswith("-."),
                    arrow="none" if tok in ("---", "-.-") else "end"), i + m.end()
    m = re.match(r'--\s*(?:"([^"]*)"|([^>]*?))\s*-->', s)
    if m:
        return dict(label=_clean(m.group(1) or m.group(2) or ""), dashed=False, arrow="end"), i + m.end()
    m = re.match(r'-\.\s*(?:"([^"]*)"|(.*?))\s*\.->', s)
    if m:
        return dict(label=_clean(m.group(1) or m.group(2) or ""), dashed=True, arrow="end"), i + m.end()
    return None, i


def _parse_stmt(line):
    nodes, links, i = [], [], 0
    while True:
        while i < len(line) and line[i].isspace():
            i += 1
        m = ID.match(line, i)
        if not m:
            return None
        nid, i = m.group(0), m.end()
        text = shape = None
        if i < len(line) and line[i] in "[({":
            text, shape, i = _read_shape(line, i)
        nodes.append((nid, text, shape))
        while i < len(line) and line[i].isspace():
            i += 1
        if i >= len(line):
            return nodes, links
        link, ni = _read_link(line, i)
        if not link or ni == i:
            return None
        links.append(link)
        i = ni


def _parse_flowchart(lines):
    """Nodes and subgraphs become one tree of items; subgraphs are compound boxes, not loose members."""
    items, edges = {}, []
    root = dict(id="root", kind="cluster", title="", children=[], parent=None)
    stack = [root]
    for raw in lines[1:]:
        s = raw.strip()
        if not s or s.startswith("%%") or s.startswith("direction"):
            continue
        m = re.match(r'subgraph\s+([^\s\[]+)(?:\s*\[\s*"?([^"]*)"?\s*\])?', s)
        if m:
            c = dict(id="@c%d" % len(items), kind="cluster", title=m.group(2) or m.group(1),
                     children=[], parent=stack[-1]["id"])
            items[c["id"]] = c
            stack[-1]["children"].append(c["id"])
            stack.append(c)
            continue
        if s == "end":
            if len(stack) > 1:
                stack.pop()
            continue
        parsed = _parse_stmt(s)
        if not parsed:  # classDef, style, click ...: not used on this site
            continue
        ns, ls = parsed
        for nid, text, shape in ns:
            if nid not in items:
                items[nid] = dict(id=nid, kind="node", text="", shape="rect", parent=stack[-1]["id"])
                stack[-1]["children"].append(nid)
            if text:
                items[nid]["text"] = text
            if shape:
                items[nid]["shape"] = shape
        prev = ns[0][0]
        for (nid, _, _), link in zip(ns[1:], ls):
            edges.append(dict(a=prev, b=nid, **link))
            prev = nid
    return items, root, edges


# ---------------------------------------------------------------- flowchart layout
def _layers(ids, edges):
    """Longest-path ranks; back edges of a cycle are dropped first."""
    out = {i: [] for i in ids}
    for e in edges:
        out[e["a"]].append(e["b"])
    state, back = {}, set()

    def dfs(u):
        state[u] = 1
        for v in out[u]:
            if state.get(v) == 1:
                back.add((u, v))
            elif not state.get(v):
                dfs(v)
        state[u] = 2

    for i in ids:
        if not state.get(i):
            dfs(i)
    adj = {i: [] for i in ids}
    indeg = {i: 0 for i in ids}
    for e in edges:
        a, b = e["a"], e["b"]
        if a != b and (a, b) not in back:
            adj[a].append(b)
            indeg[b] += 1
    rank = {i: 0 for i in ids}
    queue = [i for i in ids if indeg[i] == 0]
    while queue:
        u = queue.pop(0)
        for v in adj[u]:
            rank[v] = max(rank[v], rank[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return rank


def _rows(ids, rank, edges, sweeps=6):
    ranks = sorted(set(rank.values()))
    rows = {r: [i for i in ids if rank[i] == r] for r in ranks}
    pos = {i: k for r in ranks for k, i in enumerate(rows[r])}
    near = {i: [] for i in ids}
    for e in edges:
        if e["a"] != e["b"]:
            near[e["a"]].append(e["b"])
            near[e["b"]].append(e["a"])
    for _ in range(sweeps):
        for r in ranks:
            def key(i):
                ns = [pos[j] for j in near[i] if rank[j] != r]
                return sum(ns) / len(ns) if ns else pos[i]
            rows[r].sort(key=key)
            for k, i in enumerate(rows[r]):
                pos[i] = k
    return rows


def _node_size(node):
    lines = _lines(node["text"]) or [""]
    w = max(_tw(l, 13) for l in lines) + 2 * PAD_X
    h = len(lines) * LH + 2 * PAD_Y
    if node["shape"] == "diamond":
        w, h = w + 24, h + 12
    return max(w, 58), max(h, 36)


def _place(ids, rank, rows, nodes, vertical):
    """Give every node a centre; ranks run down (TD) or right (LR). Sizes are already on the items."""
    sizes = {i: (nodes[i]["w"], nodes[i]["h"]) for i in ids}
    rank_size = {r: max((sizes[i][1] if vertical else sizes[i][0]) for i in row) for r, row in rows.items()}
    rank_pos, at = {}, 0
    for k, r in enumerate(sorted(rows)):
        if k:
            at += rank_size[sorted(rows)[k - 1]] / 2 + (RANK_GAP if vertical else RANK_GAP + 20) + rank_size[r] / 2
        rank_pos[r] = at
    for r, row in rows.items():
        span = sum(sizes[i][0] if vertical else sizes[i][1] for i in row) + NODE_GAP * (len(row) - 1)
        at = -span / 2
        for i in row:
            w, h = sizes[i]
            if vertical:
                nodes[i].update(cx=at + w / 2, cy=rank_pos[r], w=w, h=h)
                at += w + NODE_GAP
            else:
                nodes[i].update(cx=rank_pos[r], cy=at + h / 2, w=w, h=h)
                at += h + NODE_GAP


def _route(s, t, vertical):
    if vertical:
        if t["cy"] > s["cy"]:
            p1 = (s["cx"], s["cy"] + s["h"] / 2)
            p2 = (t["cx"], t["cy"] - t["h"] / 2)
        else:
            side = 1 if t["cx"] >= s["cx"] else -1
            p1 = (s["cx"] + side * s["w"] / 2, s["cy"])
            p2 = (t["cx"] + side * t["w"] / 2, t["cy"])
            return [p1, (p1[0] + side * 30, p1[1]), (p2[0] + side * 30, p2[1]), p2]
    else:
        if t["cx"] > s["cx"]:
            p1 = (s["cx"] + s["w"] / 2, s["cy"])
            p2 = (t["cx"] - t["w"] / 2, t["cy"])
        else:
            side = 1 if t["cy"] >= s["cy"] else -1
            p1 = (s["cx"], s["cy"] + side * s["h"] / 2)
            p2 = (t["cx"], t["cy"] + side * t["h"] / 2)
            return [p1, (p1[0], p1[1] + side * 30), (p2[0], p2[1] + side * 30), p2]
    if abs(p1[0] - p2[0]) < 1 and vertical or abs(p1[1] - p2[1]) < 1 and not vertical:
        return [p1, (p1[0] + (p2[0] - p1[0]) / 3, p1[1] + (p2[1] - p1[1]) / 3),
                (p1[0] + 2 * (p2[0] - p1[0]) / 3, p1[1] + 2 * (p2[1] - p1[1]) / 3), p2]
    if vertical:
        mid = (p1[1] + p2[1]) / 2
        return [p1, (p1[0], mid), (p2[0], mid), p2]
    mid = (p1[0] + p2[0]) / 2
    return [p1, (mid, p1[1]), (mid, p2[1]), p2]


def _bezier(pts):
    p1, c1, c2, p2 = pts
    return "M%s %sC%s %s %s %s %s %s" % (_num(p1[0]), _num(p1[1]), _num(c1[0]), _num(c1[1]),
                                        _num(c2[0]), _num(c2[1]), _num(p2[0]), _num(p2[1]))


def _arrow(tip, toward, cls):
    dx, dy = tip[0] - toward[0], tip[1] - toward[1]
    n = (dx * dx + dy * dy) ** .5 or 1
    dx, dy = dx / n, dy / n
    bx, by = tip[0] - dx * 8, tip[1] - dy * 8
    px, py = -dy * 3.6, dx * 3.6
    return ('<polygon class="%s" points="%s,%s %s,%s %s,%s"/>'
            % (cls, _num(tip[0]), _num(tip[1]), _num(bx + px), _num(by + py), _num(bx - px), _num(by - py)))


def _mid(pts):
    p1, c1, c2, p2 = pts
    return ((p1[0] + 3 * c1[0] + 3 * c2[0] + p2[0]) / 8, (p1[1] + 3 * c1[1] + 3 * c2[1] + p2[1]) / 8)


CPAD, TITLE_H = 12, 22  # subgraph padding and its title strip


def _child_of(eid, container_id, items):
    """The direct child of `container_id` that holds `eid`."""
    while items[eid]["parent"] != container_id:
        eid = items[eid]["parent"]
    return eid


def _off(b, ox, oy):
    return dict(b, cx=b["cx"] + ox, cy=b["cy"] + oy)


def _layout_container(container, edges, vertical, items):
    """Lay one level out; subgraphs are sized first by laying their own contents out."""
    kids = container["children"]
    level, inner = [], {k: [] for k in kids}
    for e in edges:
        ca = _child_of(e["a"], container["id"], items)
        cb = _child_of(e["b"], container["id"], items)
        if ca == cb:
            if items[ca]["kind"] == "cluster":
                inner[ca].append(e)
        else:
            level.append(dict(a=ca, b=cb, label=e["label"], dashed=e["dashed"], arrow=e["arrow"]))
    for k in kids:
        if items[k]["kind"] == "cluster":
            _layout_container(items[k], inner[k], vertical, items)
        else:
            items[k]["w"], items[k]["h"] = _node_size(items[k])
    rank = _layers(kids, level)
    rows = _rows(kids, rank, level)
    _place(kids, rank, rows, items, vertical)
    container["level_edges"] = level
    container["boxes"] = {k: dict(cx=items[k]["cx"], cy=items[k]["cy"], w=items[k]["w"], h=items[k]["h"])
                          for k in kids}
    if kids:
        x0 = min(items[k]["cx"] - items[k]["w"] / 2 for k in kids)
        x1 = max(items[k]["cx"] + items[k]["w"] / 2 for k in kids)
        y0 = min(items[k]["cy"] - items[k]["h"] / 2 for k in kids)
        y1 = max(items[k]["cy"] + items[k]["h"] / 2 for k in kids)
        container["bbox"] = (x0, y0, x1, y1)
    else:
        container["bbox"] = (0, 0, 0, 0)
    if container["id"] != "root":
        x0, y0, x1, y1 = container["bbox"]
        container["w"] = max(x1 - x0 + 2 * CPAD, _tw(container["title"], 12) + 20)
        container["h"] = y1 - y0 + 2 * CPAD + TITLE_H


def _draw_node(n, cx, cy, out, box):
    x, y, w, h = cx - n["w"] / 2, cy - n["h"] / 2, n["w"], n["h"]
    shape = n["shape"]
    if shape == "diamond":
        pts = "%s,%s %s,%s %s,%s %s,%s" % (_num(cx), _num(y), _num(x + w), _num(cy),
                                          _num(cx), _num(y + h), _num(x), _num(cy))
        out.append('<polygon class="mm-node" points="%s"/>' % pts)
    else:
        rx = h / 2 if shape in ("round", "stadium") else 4
        out.append('<rect class="mm-node" x="%s" y="%s" width="%s" height="%s" rx="%s"/>'
                   % (_num(x), _num(y), _num(w), _num(h), _num(rx)))
        if shape == "subroutine":
            out.append('<path class="mm-edge" d="M%s %sV%sM%s %sV%s"/>'
                       % (_num(x + 7), _num(y), _num(y + h), _num(x + w - 7), _num(y), _num(y + h)))
    out.append(_text(cx, cy, _lines(n["text"]) or [""], "mm-label", 13, LH))
    box.rect(x, y, w, h)


def _draw_container(container, items, ox, oy, vertical, out, box):
    for e in container["level_edges"]:
        s = _off(container["boxes"][e["a"]], ox, oy)
        t = _off(container["boxes"][e["b"]], ox, oy)
        if s["cx"] == t["cx"] and s["cy"] == t["cy"]:
            continue
        pts = _route(s, t, vertical)
        out.append('<path class="mm-edge%s" d="%s"/>' % (" dashed" if e["dashed"] else "", _bezier(pts)))
        if e["arrow"] in ("end", "both"):
            out.append(_arrow(pts[3], pts[2], "mm-arrow"))
        if e["arrow"] == "both":
            out.append(_arrow(pts[0], pts[1], "mm-arrow"))
        for p in pts:
            box.add(*p)
        if e["label"]:
            mx, my = _mid(pts)
            w = _tw(e["label"], 12) + 8
            out.append('<rect class="mm-ebg" x="%s" y="%s" width="%s" height="16" rx="3"/>'
                       % (_num(mx - w / 2), _num(my - 12), _num(w)))
            out.append(_text(mx, my, [e["label"]], "mm-elabel", 12, 14))
            box.rect(mx - w / 2, my - 12, w, 16)
    for k in container["children"]:
        it, b = items[k], container["boxes"][k]
        if it["kind"] == "node":
            _draw_node(it, b["cx"] + ox, b["cy"] + oy, out, box)
            continue
        x, y = b["cx"] - b["w"] / 2 + ox, b["cy"] - b["h"] / 2 + oy
        out.append('<rect class="mm-cluster" x="%s" y="%s" width="%s" height="%s" rx="6"/>'
                   % (_num(x), _num(y), _num(b["w"]), _num(b["h"])))
        out.append(_text(x + 9, y + 16, [it["title"]], "mm-ct", 12, 14, anchor="start"))
        box.rect(x, y, b["w"], b["h"])
        x0, y0, x1, y1 = it["bbox"]
        _draw_container(it, items, b["cx"] + ox - (x0 + x1) / 2, y + TITLE_H + CPAD - y0,
                        vertical, out, box)


def render_flowchart(lines):
    items, root, edges = _parse_flowchart(lines)
    if not any(i["kind"] == "node" for i in items.values()):
        raise MermaidError("empty flowchart")
    vertical = not re.search(r"\b(LR|RL)\b", lines[0], re.I)
    _layout_container(root, edges, vertical, items)
    box, body = Box(), []
    _draw_container(root, items, 0, 0, vertical, body, box)
    return box.wrap("".join(body), label="flowchart")


# ---------------------------------------------------------------- sequence diagrams
MSG = re.compile(r"(\w+)\s*(-->>|->>|-->|->|--x|-x|--\)|-\))\s*(\w+)\s*:\s*(.*)$")
SEQ_LH = 16


def _wrap(s, n):
    words, out, line = s.split(), [], ""
    for w in words:
        if line and len(line) + 1 + len(w) > n:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    return out + [line] if line else out or [""]


def _parse_sequence(lines):
    parts, index, events = [], {}, []

    def part(pid, label=None):
        if pid not in index:
            index[pid] = len(parts)
            parts.append([pid, label or pid])
        elif label:
            parts[index[pid]][1] = label

    for raw in lines[1:]:
        s = raw.strip()
        if not s or s.startswith("%%") or s.startswith("autonumber"):
            continue
        m = re.match(r"(?:participant|actor)\s+(\S+)(?:\s+as\s+(.*))?$", s)
        if m:
            part(m.group(1), m.group(2))
            continue
        m = re.match(r"Note\s+(over|left of|right of)\s+([^:]+):\s*(.*)$", s)
        if m:
            ids = [x.strip() for x in m.group(2).split(",")]
            for i in ids:
                part(i)
            events.append(("note", m.group(1), ids, m.group(3)))
            continue
        m = re.match(r"(loop|alt|opt|par|critical|rect|break|else|end)\b\s*(.*)$", s)
        if m:
            kind, rest = m.group(1), m.group(2).strip()
            events.append(("end",) if kind == "end" else ("else", rest) if kind == "else" else ("start", kind, rest))
            continue
        m = MSG.match(s)
        if m:
            a, arrow, b, text = m.groups()
            part(a)
            part(b)
            events.append(("msg", a, b, text, arrow.startswith("--")))
            continue
        # activate/deactivate/create/destroy ...: not used on this site
    return parts, events


def render_sequence(lines):
    parts, events = _parse_sequence(lines)
    if not parts:
        raise MermaidError("empty sequence diagram")
    cx, x = {}, 20
    for pid, label in parts:
        w = max(90, _tw(label, 12) + 30)
        cx[pid] = (x, x + w, x + w / 2)
        x += w + 34
    right = x - 34
    rows, frames, stack, y = [], [], [], 56
    for ev in events:
        if ev[0] == "msg":
            _, a, b, text, dashed = ev
            if a == b:
                rows.append(("self", a, text, dashed, y))
                y += 44
            else:
                rows.append(("msg", a, b, text, dashed, y))
                y += 34
        elif ev[0] == "note":
            _, place, ids, text = ev
            ls = _wrap(text, 54)
            h = len(ls) * SEQ_LH + 16
            rows.append(("note", place, ids, ls, y, h))
            y += h + 16
        elif ev[0] == "start":
            stack.append(dict(kind=ev[1], label=ev[2], top=y, elses=[]))
            y += 30
        elif ev[0] == "else":
            if stack:
                stack[-1]["elses"].append((y, ev[1]))
                y += 26
        elif ev[0] == "end" and stack:
            fr = stack.pop()
            fr["bottom"] = y + 6
            frames.append(fr)
            y += 14
    while stack:  # an unclosed frame still gets drawn
        fr = stack.pop()
        fr["bottom"] = y + 6
        frames.append(fr)
    height = y + 18
    left, rightmost = 10, right + 12
    for r in rows:
        if r[0] == "msg":
            _, a, b, text, _, yy = r
            mid = (cx[a][2] + cx[b][2]) / 2
            left, rightmost = min(left, mid - _tw(text, 12) / 2), max(rightmost, mid + _tw(text, 12) / 2)
        elif r[0] == "self":
            _, a, text, _, yy = r
            rightmost = max(rightmost, cx[a][1] + 28 + _tw(text, 12))
        else:
            _, place, ids, ls, yy, h = r
            w = max(_tw(l, 12) for l in ls) + 24
            if place == "over" and len(ids) > 1:
                x0, x1 = min(cx[i][0] for i in ids), max(cx[i][1] for i in ids)
            elif place == "over":
                x0, x1 = cx[ids[0]][2] - w / 2, cx[ids[0]][2] + w / 2
            elif place == "left of":
                x0, x1 = cx[ids[0]][0] - 8 - w, cx[ids[0]][0] - 8
            else:
                x0, x1 = cx[ids[0]][1] + 8, cx[ids[0]][1] + 8 + w
            left, rightmost = min(left, x0), max(rightmost, x1)
    dx = 10 - left if left < 10 else 0
    width = rightmost - left + 20
    X = lambda v: v + dx
    body = []
    for fr in sorted(frames, key=lambda f: f["top"]):
        body.append('<rect class="mm-frame" x="4" y="%s" width="%s" height="%s" rx="3"/>'
                    % (_num(fr["top"]), _num(width - 8), _num(fr["bottom"] - fr["top"])))
        lab = (fr["kind"] + " " + fr["label"]).strip()
        lw = _tw(lab, 11) + 16
        body.append('<rect class="mm-frame-tab" x="10" y="%s" width="%s" height="18" rx="3"/>'
                    % (_num(fr["top"] - 9), _num(lw)))
        body.append(_text(18, fr["top"] + 4, [lab], "mm-ft", 11, 12, anchor="start"))
        for ey, elabel in fr["elses"]:
            body.append('<path class="mm-frame-sep" d="M%s %sH%s"/>'
                        % (_num(10), _num(ey - 6), _num(width - 10)))
            if elabel:
                body.append(_text(18, ey + 6, [elabel], "mm-ft", 11, 12, anchor="start"))
    for pid, label in parts:
        x0, x1, c = cx[pid]
        body.append('<rect class="mm-p" x="%s" y="10" width="%s" height="32" rx="4"/>'
                    % (_num(X(x0)), _num(x1 - x0)))
        body.append(_text(X(c), 31, [label], "mm-pt", 12, 14))
        body.append('<path class="mm-life" d="M%s 42V%s"/>' % (_num(X(c)), _num(height - 10)))
    for r in rows:
        kind = r[0]
        if kind == "msg":
            _, a, b, text, dashed, yy = r
            xa, xb = cx[a][2], cx[b][2]
            body.append('<path class="mm-msg%s" d="M%s %sH%s"/>'
                        % (" dashed" if dashed else "", _num(X(xa)), _num(yy), _num(X(xb))))
            body.append(_arrow((X(xb), yy), (X(xa), yy), "mm-arrow"))
            body.append(_text(X((xa + xb) / 2), yy - 6, [text], "mm-mt", 12, 14))
        elif kind == "self":
            _, a, text, dashed, yy = r
            xa = cx[a][2]
            body.append('<path class="mm-msg%s" d="M%s %sh22v18h-22"/>'
                        % (" dashed" if dashed else "", _num(X(xa)), _num(yy)))
            body.append(_arrow((X(xa), yy + 18), (X(xa) + 22, yy + 18), "mm-arrow"))
            body.append(_text(X(xa) + 28, yy + 10, [text], "mm-mt", 12, 14, anchor="start"))
        else:
            _, place, ids, ls, yy, h = r
            w = max(_tw(l, 12) for l in ls) + 24
            if place == "over" and len(ids) > 1:
                x0, x1 = min(cx[i][0] for i in ids), max(cx[i][1] for i in ids)
            elif place == "over":
                x0, x1 = cx[ids[0]][2] - w / 2, cx[ids[0]][2] + w / 2
            elif place == "left of":
                x0, x1 = cx[ids[0]][0] - 8 - w, cx[ids[0]][0] - 8
            else:
                x0, x1 = cx[ids[0]][1] + 8, cx[ids[0]][1] + 8 + w
            body.append('<rect class="mm-note" x="%s" y="%s" width="%s" height="%s" rx="3"/>'
                        % (_num(X(x0)), _num(yy), _num(x1 - x0), _num(h)))
            for k, l in enumerate(ls):
                body.append(_text(X((x0 + x1) / 2), yy + 16 + k * SEQ_LH, [l], "mm-nt", 12, SEQ_LH))
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %s %s" role="img" '
            'aria-label="sequence diagram">%s</svg>' % (_num(width), _num(height), "".join(body)))


# ---------------------------------------------------------------- entry point
def render(source):
    """Mermaid source -> inline SVG. Raises MermaidError when it cannot be rendered."""
    lines = source.strip("\n").split("\n")
    k = next((i for i, l in enumerate(lines) if l.strip() and not l.strip().startswith("%%")), None)
    if k is None:
        raise MermaidError("empty diagram")
    first, lines = lines[k].strip(), lines[k:]
    if re.match(r"(flowchart|graph)\b", first):
        return render_flowchart(lines)
    if first == "sequenceDiagram":
        return render_sequence(lines)
    raise MermaidError("unsupported diagram type %r" % first.split(" ")[0])


def main(paths):
    bad = 0
    for path in paths:
        text = open(path, encoding="utf-8").read()
        for n, m in enumerate(re.finditer(r"^```mermaid[ \t]*\n(.*?)^```", text, re.M | re.S), 1):
            try:
                svg = render(m.group(1))
                dims = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
                print("%s#%d ok %sx%s" % (path, n, dims.group(1), dims.group(2)))
            except MermaidError as e:
                bad += 1
                print("%s#%d FAILED %s" % (path, n, e))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
