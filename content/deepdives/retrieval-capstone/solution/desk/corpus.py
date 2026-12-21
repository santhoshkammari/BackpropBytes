"""The corpus: load, audit, redact, resolve duplicates, chunk, link."""
import json
from collections import Counter
from dataclasses import dataclass

from . import text as T


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    product: str
    text: str
    updated_at: str
    status: str
    canonical: str


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    user_id: str
    product: str
    plan: str
    locale: str
    subject: str
    body: str
    created_at: str
    resolved_article: str
    csat: int
    gold_issue: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    article_id: str
    product: str
    title: str
    updated_at: str
    status: str
    text: str
    sentences: tuple  # ((sentence, start, end), ...)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_articles(path):
    return [Article(**{k: r[k] for k in Article.__dataclass_fields__}) for r in load_jsonl(path)]


def load_tickets(path):
    return [Ticket(**{k: r[k] for k in Ticket.__dataclass_fields__}) for r in load_jsonl(path)]


def audit(articles, tickets):
    """One row per check: what was counted and what it means. Nothing is dropped silently."""
    ids = Counter(a.id for a in articles)
    tids = Counter(t.ticket_id for t in tickets)
    by_id = {a.id: a for a in articles}
    rows = [
        ("articles", len(articles), "rows read"),
        ("article ids repeated", sum(1 for n in ids.values() if n > 1), "kept the newest copy"),
        ("tickets", len(tickets), "rows read"),
        ("ticket ids repeated", sum(1 for n in tids.values() if n > 1), "kept the first"),
        ("tickets with empty body", sum(1 for t in tickets if not t.body.strip()), "kept subject only"),
        ("tickets with huge body", sum(1 for t in tickets if len(t.body) > 2000), "truncated at 2000 chars"),
        ("tickets with a future date", sum(1 for t in tickets if t.created_at > "2030"), "flagged, not trusted"),
        ("tickets with no plan", sum(1 for t in tickets if not t.plan), "plan set to unknown"),
        ("tickets whose product disagrees with the resolved article",
         sum(1 for t in tickets if t.resolved_article in by_id and t.product != by_id[t.resolved_article].product),
         "article wins; ticket label is a guess"),
    ]
    pii_a = Counter()
    for a in articles:
        _, c = T.redact(a.text)
        pii_a.update(c)
    pii_t = Counter()
    for t in tickets:
        _, c = T.redact(t.subject + " " + t.body)
        pii_t.update(c)
    rows.append(("PII spans in articles", sum(pii_a.values()), dict(pii_a)))
    rows.append(("PII spans in tickets", sum(pii_t.values()), dict(pii_t)))
    return rows


def redact_articles(articles):
    out, counts = [], Counter()
    for a in articles:
        clean, c = T.redact(a.text)
        counts.update(c)
        out.append(Article(a.id, T.redact(a.title)[0], a.product, clean, a.updated_at, a.status, a.canonical))
    return out, counts


def dedupe(articles, threshold=0.5):
    """Entity resolution: near-identical articles are one article, newest wins."""
    toks = {a.id: set(T.stems(T.tokens(a.title + " " + a.text))) for a in articles}
    parent = {a.id: a.id for a in articles}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = []
    for i, a in enumerate(articles):
        for b in articles[i + 1:]:
            j = T.jaccard(toks[a.id], toks[b.id])
            if j >= threshold:
                parent[find(a.id)] = find(b.id)
                pairs.append((a.id, b.id, round(j, 3)))
    groups = {}
    for a in articles:
        groups.setdefault(find(a.id), []).append(a)
    kept, clusters = [], []
    for root, group in groups.items():
        winner = max(group, key=lambda a: (a.updated_at, a.id))
        kept.append(winner)
        if len(group) > 1:
            clusters.append(dict(kept=winner.id, merged=sorted(a.id for a in group if a.id != winner.id),
                                 updated=winner.updated_at, pairs=pairs))
    kept.sort(key=lambda a: a.id)
    return kept, clusters


def chunk_article(a, max_tokens=90):
    sents = T.sentences(a.text)
    chunks, cur = [], []
    def flush(batch):
        if not batch:
            return
        parts, spans, pos = [], [], 0
        for s, _, _ in batch:
            if pos:
                pos += 1
            spans.append((s, pos, pos + len(s)))
            parts.append(s)
            pos += len(s)
        chunks.append(Chunk(f"{a.id}#c{len(chunks):02d}", a.id, a.product, a.title, a.updated_at,
                            a.status, " ".join(parts), tuple(spans)))
    for s in sents:
        n = len(T.tokens(s[0]))
        if cur and sum(len(T.tokens(x[0])) for x in cur) + n > max_tokens:
            flush(cur)
            cur = cur[-1:]  # one sentence of overlap
        cur.append(s)
    flush(cur)
    return chunks


def chunk_all(articles):
    out = []
    for a in articles:
        out += chunk_article(a)
    return out


def graph(articles, tickets):
    nodes, edges = [], []
    for a in articles:
        nodes.append(dict(id=a.id, kind="article", label=a.title))
        edges.append(dict(src=a.id, dst="product:" + a.product, rel="belongs_to"))
    for p in sorted({a.product for a in articles}):
        nodes.append(dict(id="product:" + p, kind="product", label=p))
    for t in tickets:
        edges.append(dict(src=t.ticket_id, dst=t.resolved_article, rel="resolved_by"))
        nodes.append(dict(id=t.ticket_id, kind="ticket", label=t.subject[:60]))
    return dict(nodes=nodes, edges=[e for e in edges if e["dst"] in {n["id"] for n in nodes}])


def index_text(c):
    return c.title + ". " + c.text
