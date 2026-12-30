"""Check the shape of lessons (every tab of a topic), and run their code.

Usage: python ui/tools/check_lessons.py [--run] PAGE.md [PAGE.md ...]
       python ui/tools/check_lessons.py --merged      every topic that content/progress.json marks as merged, and every other tab
       python ui/tools/check_lessons.py --built SITE  the built HTML of those topics: no markdown left as plain text
Shape rules come from ui/docs/TEMPLATE.md. --run also runs every ```python block (in order, in one process) and compares
what it prints with the ```text block right after it. ```py blocks are sketches and are not run.
Exit code 1 if any problem. Lines that start with "note:" do not fail the check.
"""
import glob, html, json, os, re, subprocess, sys, tempfile

from tree import TABS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHAPE = {"concept": ["Start here", "The core idea", "Remember", "Sources"],
         "technical": ["Build it", "In practice", "Paper level", "Sources"],
         "hands-on": ["Examples", "Your turn"],
         "interview": ["Interview grind"]}
# A lesson from before the tabs has these in its Concept file too, until an agent moves them to their tab.
OLD = ["Start here", "The core idea", "Hands-on", "In practice", "Interview grind", "Paper level", "Remember", "Sources"]
WORDS = {"concept": (800, 4800), "technical": (600, 4000), "hands-on": (400, 4000), "interview": (800, 5000)}
FENCE = re.compile(r"^```([\w+-]*)[^\n]*\n(.*?)^```[ \t]*$", re.S | re.M)


def rows():
    out = {}
    for line in open(os.path.join(ROOT, "content", "todos.md"), encoding="utf-8"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 5 and c[0].isdigit():
            out[int(c[0])] = c
    return out


def prose_words(t):
    t = re.sub(r"<figure.*?</figure>", " ", t, flags=re.S)
    t = FENCE.sub(" ", t)
    t = "\n".join(l for l in t.split("\n") if not l.startswith("|"))
    t = t.split("\n## Sources")[0]
    t = re.sub(r"\$`[^`]*`\$", " x ", t)
    t = re.sub(r"\]\([^)]*\)|</?(?:details|summary|figure|br|b|i|sub|sup)\b[^>]*>|[#*`>$]", " ", t)
    return len(re.findall(r"[A-Za-z0-9][^\s]*", t))


def blocks(t):
    """[(python code, expected output or None, line)]"""
    fs, out = list(FENCE.finditer(t)), []
    for i, m in enumerate(fs):
        if m.group(1) != "python":
            continue
        exp = None
        if i + 1 < len(fs) and fs[i + 1].group(1) == "text":
            gap = t[m.end():fs[i + 1].start()].strip()
            if "\n\n" not in gap and not gap.startswith(("#", "<")):
                exp = fs[i + 1].group(2)
        out.append((m.group(2), exp, t.count("\n", 0, m.start()) + 1))
    return out


def run(path, t):
    bl, errs = blocks(t), []
    mark = "\x01END-OF-BLOCK\x01"
    code = "import sys\n" + "".join("exec(compile(%r, 'block at line %d', 'exec'), globals())\nprint(%r)\nsys.stdout.flush()\n" % (c, ln, mark) for c, _, ln in bl)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "page.py")
        open(f, "w", encoding="utf-8").write(code)
        try:
            p = subprocess.run([sys.executable, f], cwd=d, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return ["%s: code took more than 120 seconds" % path]
    got = p.stdout.split(mark + "\n")
    if p.returncode:
        errs.append("%s: code failed:\n%s" % (path, p.stderr[-1500:]))
    norm = lambda s: "\n".join(x.rstrip() for x in s.strip("\n").split("\n")).strip()
    for (c, exp, ln), g in zip(bl, got):
        if exp is not None and norm(exp) != norm(g):
            errs.append("%s:%d: the page prints\n%s\nbut the code printed\n%s" % (path, ln, norm(exp), norm(g)))
        if exp is None and g.strip():
            errs.append("%s:%d: the code prints, but no ```text block with its output follows" % (path, ln))
    return errs


def check(path, topics, do_run):
    t = open(path, encoding="utf-8").read()
    e, notes = [], []
    stem, _, tab = os.path.basename(path)[:-3].partition(".")
    tab = tab or "concept"
    if tab not in SHAPE:
        return ["%s: no tab has this name, want one of: %s" % (path, ", ".join(x.lower() for x in TABS[1:]))], [], (0, 0)
    tid = int(stem) if stem.isdigit() and tab == "concept" else None
    title = re.match(r"# (.+)\n", t)
    if not title:
        e.append("no '# title' on the first line")
    elif tid in topics and title.group(1).strip() != topics[tid][3]:
        e.append("title is %r, todos.md says %r" % (title.group(1), topics[tid][3]))
    if tab != "concept":
        first = os.path.join(os.path.dirname(path), stem + ".md")
        if not os.path.isfile(first):
            e.append("there is no Concept file %s.md beside it" % stem)
        elif title and open(first, encoding="utf-8").readline().strip() != title.group(0).strip():
            e.append("the title is not the same as in %s.md" % stem)
    plain = FENCE.sub("", t)
    heads = [h.strip() for h in re.findall(r"^## (.+)$", plain, re.M)]
    old = tab == "concept" and set(heads) & (set(OLD) - set(SHAPE["concept"]))
    fixed = [h for h in OLD if h in SHAPE["concept"] or h in old] if old else SHAPE[tab]
    n = len(re.findall(r'<figure class="dg">', t))
    if [h for h in heads if h in fixed] != fixed:
        e.append("sections must be, in order: %s (found: %s)" % (", ".join(fixed), ", ".join(heads)))
    else:
        sec = dict(zip(heads, re.split(r"^## .+\n", plain, flags=re.M)[1:]))
        if tab == "concept":
            own = heads[heads.index("The core idea") + 1:heads.index(fixed[2])]
            if not 2 <= len(own) <= 7:
                e.append("%d headings of your own between 'The core idea' and %r, want 2 to 7" % (len(own), fixed[2]))
            if len(own) != len(heads) - len(fixed):
                e.append("own headings must sit between 'The core idea' and %r" % fixed[2])
            for want in ("**You need:**", "**After this lesson you can:**"):
                if want not in sec["Start here"]:
                    e.append("'Start here' has no %s" % want)
            w0 = prose_words(sec["Start here"].split("**You need:**")[0])
            if w0 > 110:
                e.append("the hook is %d words, want 110 or less" % w0)
            if n < 4:
                e.append("%d diagrams, want 4 or more" % n)
        if "Interview grind" in sec:
            q, many, hard = re.findall(r"<details><summary>(Warm-up|Medium|Hard): ", sec["Interview grind"]), *((8, 3) if old else (12, 4))
            if len(q) < many:
                e.append("'Interview grind' has %d questions tagged Warm-up:, Medium: or Hard:, want %d or more" % (len(q), many))
            if q.count("Hard") < hard:
                e.append("'Interview grind' needs %d or more Hard questions" % hard)
            if "30-second answer" not in sec["Interview grind"]:
                e.append("'Interview grind' has no '30-second answer'")
        if "Sources" in sec and len(set(re.findall(r"\]\((https://[^)]+)\)", sec["Sources"]))) < 3:
            e.append("'Sources' has fewer than 3 links")
        if "Paper level" in sec and "```math" not in t.split("\n## Paper level")[1] and "$`" not in sec["Paper level"]:
            notes.append("'Paper level' has no equation")
        if tab == "hands-on":
            if len(re.findall(r"^### ", sec["Examples"], re.M)) < 8:
                e.append("'Examples' has fewer than 8 examples (each one has a ### heading)")
            if sec["Your turn"].count("<details>") < 3:
                e.append("'Your turn' has fewer than 3 tasks with a closed answer")
    w = prose_words(t)
    lo, hi = WORDS[tab]
    if not lo <= w <= hi:
        e.append("%d words of prose, want %d to %d" % (w, lo, hi))
    for m in re.finditer(r"<details><summary>(.*?)</summary>(..)", t, re.S):
        if m.group(2) != "\n\n":
            e.append("needs a blank line after </summary>: %s" % m.group(1)[:60])
        if re.search(r"[`$]|\*\*|\]\(", m.group(1)):
            e.append("plain text only inside <summary>: %s" % m.group(1)[:60])
    for x in re.finditer(r"[^\n]\n</details>", t):
        e.append("needs a blank line before </details> (line %d)" % (t.count("\n", 0, x.start()) + 1))
    if t.count("<details>") != t.count("</details>"):
        e.append("<details> and </details> do not match")
    for i in set(re.findall(r"\]\(topic:(\d+)\)", t)):
        if int(i) not in topics:
            e.append("link to unknown topic:%s" % i)
    for u in re.findall(r"\]\(((?!https://|topic:|#)[^)]+)\)", plain):
        e.append("link must be https:// or topic:NN, found %s" % u)
    if re.search(r"\b(TODO|TBD|FIXME)\b", plain):
        e.append("TODO left on the page")
    if re.search(r"/(home|disk\d|mnt)/", t):
        e.append("a local path is on the page")
    for l in t.split("\n"):
        if l.startswith("|") and re.search(r"\$`[^`]*\|[^`]*`\$", l):
            e.append("a | inside maths breaks the table: %s" % l[:60])
    pys = blocks(t)
    if not pys and ("Hands-on" in heads or tab in ("technical", "hands-on")):
        e.append("no ```python block that runs")
    for c, _, ln in pys:
        k = len([x for x in c.split("\n") if x.strip()])
        if k > 32:
            e.append("code block at line %d has %d lines, want 25 or less" % (ln, k))
    e = ["%s: %s" % (path, x) for x in e]
    if do_run and pys:
        e += run(path, t)
    return e, ["note: %s: %s" % (path, x) for x in notes], (n, w)


def check_built(site):
    p, bad, n = json.load(open(os.path.join(ROOT, "content", "progress.json")))["topics"], [], 0
    for k, v in p.items():
        if not v.get("merged"):
            continue
        fs = [f for f in os.listdir(os.path.join(site, "learn")) if f.startswith("%02d-" % int(k))]
        if len(fs) != 1:
            bad.append("topic %s: %d built pages" % (k, len(fs)))
            continue
        n += 1
        h = open(os.path.join(site, "learn", fs[0]), encoding="utf-8").read()
        h = "\n".join(re.findall(r"<article>.*?</article>", h, re.S))  # one for each tab
        if h.count("<details") != h.count("</details>") or "<p><details" in h:
            bad.append("%s: <details> is broken in the HTML" % fs[0])
        t = re.sub(r"<pre.*?</pre>|<code.*?</code>|<svg.*?</svg>|<(div|span) class=\"math\">.*?</\\1>", " ", h, flags=re.S)
        t = html.unescape(re.sub(r"<[^>]+>", " ", t))
        for m in re.finditer(r"```|\*\*|\$`|`\$|\]\(|^\s*#{2,} |^\s*\|.*\|\s*$|topic:\d", t, re.M):
            bad.append("%s: markdown shows as text: %r" % (fs[0], t[max(0, m.start() - 40):m.end() + 40]))
    print("\n".join(bad))
    print("checked %d built lessons, %d problems" % (n, len(bad)))
    return 1 if bad else 0


def main(a):
    if "--built" in a:
        return check_built(a[a.index("--built") + 1])
    do_run = "--run" in a
    files = [x for x in a if not x.startswith("--")]
    if "--merged" in a:
        p = json.load(open(os.path.join(ROOT, "content", "progress.json")))["topics"]
        files += [os.path.join(ROOT, "content", "pages", "%02d.md" % int(k)) for k, v in p.items() if v.get("merged")]
        files += sorted(glob.glob(os.path.join(ROOT, "content", "pages", "*.*.md")) + glob.glob(os.path.join(ROOT, "content", "book", "*", "*.*.md")))
    topics, bad = rows(), []
    for f in files:
        e, notes, (n, w) = check(f, topics, do_run)
        bad += e
        for x in e + notes:
            print(x)
        if len(files) < 10:
            print("%s: %d words of prose, %d diagrams" % (f, w, n))
    print("checked %d lessons, %d problems" % (len(files), len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
