"""Related pages from other parts of the curriculum.

On every topic page, after its own content, the site lists up to 5 pages that
live in other parts: topic pages, long reads, guide sections and deep dives.
Two things decide them:
  - an explicit "## Related" section in the topic page (links, topic ids or
    exact page titles) is always shown first;
  - the rest come from shared syllabus terms: each page is described by the
    concept phrases of its syllabus lines, and pages that share rare ones
    (KV cache, dynamic array, batch norm) score high. Common words (model,
    data, training) carry no weight.
The index is built once per build from the same tree as the site (tools/tree.py),
so it always follows the curriculum as it grows.
"""
import math
import re
import collections

STOP = set('''a an the of to in on for and or with without by from as at is are was were be been being it its this that these those
you your we our they their he she his her i me my not no do does did done can could should would may might must will
what which who whom whose when where why how than then so such but if else into over under between across through
one two three more most less least very just also only own same other another each every all any some
via vs etc e g ie eg per ll ve re doesn isn didn don won wouldn shouldn couldn hasn haven hadn
'''.split())
# Words that look like concepts but carry no meaning on their own.
GEN = set('''first line matter thing way new see right pick tool build work change happen exist code fact key
idea picture recall answer related section deep overview introduction summary example practice resource checklist todo
use used using make made get got give given take taken keep kept need needs want wants know knows think
good bad best worst small large big little many much several different same similar
worth modern classic simple basic main'''.split())
TEMPLATE = set('''idea picture code recall answers related in this section go deeper
overview introduction summary examples practice resources checklist todo
'''.split()) | {'key facts', 'key takeaways', 'key takeaway', 'related on backpropbytes', 'the whole guide on one page'}
KIND = {'topic': 'topic', 'read': 'long read', 'guide': 'guide', 'dive': 'deep dive'}


def clean(s):
    s = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', s)
    s = s.replace('**', '').replace('__', '')
    s = re.sub(r'(?<!\w)[*_](?=\S)|(?<=\S)[*_](?!\w)', '', s)
    s = re.sub(r'\(\d+\)\s*$', '', s)
    s = re.sub(r'^\s*(?:[-*+]|\d+[.)])\s*', '', s)
    s = re.sub(r'^\s*↪\s*', '', s)
    s = re.sub(r'^prereq:\s*', '', s, flags=re.I)
    s = s.replace('`', '')
    return re.sub(r'\s+', ' ', s).strip(' .:;—–-')


def words(s):
    s = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', clean(s))  # PagedAttention -> Paged Attention
    s = s.lower().replace('&', ' and ')
    return re.sub(r'[^a-z0-9+# ]+', ' ', s).split()


def stem(w):
    if len(w) > 4 and w.endswith('ies'):
        return w[:-3] + 'y'
    if len(w) > 4 and w.endswith('sses'):
        return w[:-2]
    if len(w) > 4 and w.endswith('s') and not w.endswith('ss'):
        return w[:-1]
    if len(w) > 5 and w.endswith('ing'):
        return w[:-3]
    if len(w) > 4 and w.endswith('ed'):
        return w[:-2]
    return w


def toks(s):
    """Content tokens of a phrase, stemmed: ('kv','cache')."""
    return tuple(stem(w) for w in words(s) if w not in STOP and len(w) > 1)


class Related:
    def __init__(self, T, k=5):
        self.k = k
        self.pages = []          # every linkable page: dict(url,title,part,kind,terms,guide)
        self.by_url = {}
        self.by_title = collections.defaultdict(list)
        self.syl = {p: [(len(m.group(1)), clean(m.group(2)))
                       for ln in sy['text'].split('\n') for m in [re.match(r'^(\s*)[-*]\s+(.*)$', ln)] if m]
                    for p, sy in T['syllabus'].items()}
        self._vocab()
        self._pages(T)
        self._weights()

    # ---------- pages ----------
    def _syl_lines(self, p):
        return [(ind, raw, tt) for ind, raw in self.syl.get(p, []) for tt in [toks(raw)] if tt]

    def _subtree(self, p, title):
        """The syllabus entry that is this topic, plus everything nested under it."""
        ls = self._syl_lines(p)
        nt = clean(title).lower()
        for i, (ind, raw, tt) in enumerate(ls):
            if raw.lower() == nt:
                out = [(raw, tt)]
                for ind2, raw2, tt2 in ls[i + 1:]:
                    if ind2 <= ind:
                        break
                    out.append((raw2, tt2))
                return out
        return []

    def _add(self, url, title, part, kind, terms, guide=None):
        pg = dict(url=url, title=title, part=part, kind=kind, terms=terms, guide=guide)
        self.pages.append(pg)
        self.by_url[url] = pg
        self.by_title[clean(title).lower()].append(pg)

    def _pages(self, T):
        for t in T['topics']:
            if not t['page']:
                continue
            fs = self._feats([t['task'], t['section']] + headings(t['page']))
            self._merge(fs, self._subtree_feats(self._subtree(t['part'], t['task'])))
            self._add(t['url'], t['task'], t['part'], 'topic', fs)
        for r in T['reads']:
            self._add(r['url'], r['title'], r['part'], 'read',
                      self._feats([r['title'], r['section']] + headings(r['text'])))
        for g in T['guides']:
            for x in g['sections']:
                self._add(x['url'], x['title'], g['part'], 'guide',
                          self._feats([x['title'], g['section']] + headings(x['text'])), g['name'])
        for d in T['dives']:
            self._add(d['url'], d['title'], d['part'], 'dive', self._feats([d['title']] + headings(d['text'])))

    # ---------- terms ----------
    def _feats(self, phrases):
        """Concept n-grams of these phrases, kept only if the syllabus uses them."""
        fs = {}
        for ph in phrases:
            tt = toks(ph)
            if not tt:
                continue
            fs[tt] = max(fs.get(tt, 0), 3.0)
            for x in tt:
                if x in self.uni and x not in GEN:
                    fs[(x,)] = max(fs.get((x,), 0), .6)
            for bg in zip(tt, tt[1:]):
                if bg in self.bi and not set(bg) & GEN:
                    fs[bg] = max(fs.get(bg, 0), 1.2)
        return fs

    def _subtree_feats(self, entries):
        fs = {}
        for raw, tt in entries:
            fs[tt] = max(fs.get(tt, 0), 3.0)
            for x in tt:
                if x not in GEN:
                    fs[(x,)] = max(fs.get((x,), 0), .8)
            for bg in zip(tt, tt[1:]):
                if not set(bg) & GEN:
                    fs[bg] = max(fs.get(bg, 0), 1.6)
        return fs

    @staticmethod
    def _merge(fs, more):
        for k, v in more.items():
            fs[k] = max(fs.get(k, 0), v)

    def _vocab(self):
        self.uni, self.bi = set(), set()
        for p in self.syl:
            for _, _, tt in self._syl_lines(p):
                self.uni |= set(tt)
                self.bi |= set(zip(tt, tt[1:]))

    def _weights(self):
        n = len(self.pages)
        df = collections.Counter(t for pg in self.pages for t in pg['terms'])
        self.idf = {t: max(0.0, math.log((n + 1) / (d + 1)) - 0.7) for t, d in df.items()}
        self.mag = {pg['url']: math.sqrt(sum(w * w for w in pg['terms'].values())) for pg in self.pages}

    # ---------- explicit "## Related" ----------
    def pull(self, text):
        """Split a "## Related" block (or Related: line) off a page; return (rest, refs)."""
        refs = []
        m = re.search(r'^##\s+Related(?:\s+(?:topics|pages|on\s+BackpropBytes))?\s*$', text, re.M | re.I)
        if m:
            end = re.search(r'^##?\s+', text[m.end():], re.M)
            stop = m.end() + (end.start() if end else len(text) - m.end())
            refs += [x.strip() for x in text[m.end():stop].split('\n') if x.strip()]
            text = text[:m.start()] + text[stop:]
        line = re.compile(r'^Related:\s*(.+)$', re.M | re.I)
        for m in line.finditer(text):
            refs += [x.strip() for x in m.group(1).split(',')]
        text = line.sub('', text)
        return text, refs

    def _resolve(self, ref):
        m = re.search(r'\]\(([^)]+)\)', ref)
        cand = m.group(1) if m else ref
        cand = cand.strip().strip('*_`')
        cand = re.sub(r'^[-*+]\s+', '', cand)
        cand = re.sub(r'(?<=.)#.*$', '', cand)
        cand = re.sub(r'^(?:\.\./|\./)+', '', cand)
        cand = re.sub(r'^https?://[^/]+/', '', cand).lstrip('/')
        for pg in [self.by_url.get(cand)] + self.by_title.get(clean(cand).lower(), []):
            if pg:
                return pg
        m = re.match(r'(?:topic|t|#)\s*#?(\d+)$', cand, re.I)
        if m:
            pg = next((x for x in self.pages if x['kind'] == 'topic' and x['url'].startswith('learn/%02d-' % int(m.group(1)))), None)
            if pg:
                return pg
        return None

    # ---------- the answer ----------
    def get(self, url, refs=(), k=None):
        me = self.by_url.get(url)
        if not me:
            return []
        k = k or self.k
        out, seen, per_part, per_guide = [], set(), collections.Counter(), collections.Counter()
        for ref in refs:
            pg = self._resolve(ref)
            if pg and pg['url'] != url and pg['part'] != me['part'] and pg['url'] not in seen:
                seen.add(pg['url'])
                out.append(pg)
            if len(out) == k:
                return out
        scored = []
        for o in self.pages:
            if o is me or o['part'] == me['part'] or o['url'] in seen:
                continue
            shared = set(me['terms']) & set(o['terms'])
            if not shared or self.idf[max(shared, key=self.idf.get)] <= 1.0:
                continue
            s = sum(me['terms'][t] * o['terms'][t] * self.idf[t] for t in shared)
            s = s / (self.mag[me['url']] * self.mag[o['url']]) * 100
            if s >= 6:
                scored.append((s, len(shared), o))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]['title']))
        for _, _, o in scored:
            if per_part[o['part']] >= 2 or (o['guide'] and per_guide[o['guide']] >= 1):
                continue
            per_part[o['part']] += 1
            if o['guide']:
                per_guide[o['guide']] += 1
            out.append(o)
            if len(out) == k:
                break
        return out


def headings(text):
    out = []
    for m in re.finditer(r'^#{1,6}\s+(.+)$', text, re.M):
        h = clean(m.group(1)).lower()
        if h and h not in TEMPLATE:
            out.append(m.group(1))
    return out


def html(rows, esc):
    """The Related box for a topic page, in the site's rows style."""
    if not rows:
        return ''
    li = ''.join(f"<li><a href='../{r['url']}'><span class='n'>{esc(r['part'][:2])}</span>"
                 f"<span>{esc(r['title'])}</span><span class='b up'>{KIND[r['kind']]}</span></a></li>" for r in rows)
    return ("<section class='inset'><h2 id='related'>Related</h2>"
            "<p class='muted'>From other parts of the curriculum.</p>"
            f"<ul class='rows'>{li}</ul></section>")
