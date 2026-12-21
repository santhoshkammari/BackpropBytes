from desk import text as T
from desk.corpus import Article, Ticket, audit, chunk_article, dedupe


def art(i, title, body, updated="2025-01-01", status="current"):
    return Article(i, title, "billing", body, updated, status, title)


def test_dedupe_keeps_newest_and_reports_the_merge():
    a = art("kb-1-v1", "Refund policy", "Refunds are available within 30 days of the charge. Contact support.", "2024-01-01", "outdated")
    b = art("kb-1", "Refund policy", "Refunds are available within 30 days of the charge. Refunds are available within 30 days of the charge. Use the invoices page.", "2025-01-01")
    c = art("kb-2", "Sync stuck", "Large files wait behind a rate limit. Split archives and retry.", "2025-02-01")
    kept, clusters = dedupe([a, b, c], threshold=0.5)
    assert [x.id for x in kept] == ["kb-1", "kb-2"]
    assert clusters and clusters[0]["kept"] == "kb-1" and clusters[0]["merged"] == ["kb-1-v1"]


def test_chunk_spans_round_trip():
    text = "\n".join(f"This is sentence number {n} with enough words to matter." for n in range(12))
    a = art("kb-9", "Long article", text)
    chunks = chunk_article(a, max_tokens=12)
    assert len(chunks) > 1
    for c in chunks:
        for s, i, j in c.sentences:
            assert c.text[i:j] == s
        assert c.chunk_id.startswith("kb-9#c")


def test_audit_counts_the_planted_defects():
    arts = [art("kb-1", "A", "Contact jane@example.com.")]
    tickets = [Ticket("T-1", "u-1", "billing", "pro", "en-US", "s", "", "2031-01-01", "kb-1", 4, "x"),
               Ticket("T-1", "u-2", "sync", "pro", "en-US", "s", "body", "2025-01-01", "kb-1", 4, "x")]
    rows = {r[0]: r[1] for r in audit(arts, tickets)}
    assert rows["ticket ids repeated"] == 1
    assert rows["tickets with empty body"] == 1
    assert rows["tickets with a future date"] == 1
    assert rows["tickets whose product disagrees with the resolved article"] == 1
    assert rows["PII spans in articles"] == 1


def test_index_text_keeps_the_title():
    a = art("kb-3", "Seat count is wrong", "Remove the expired invitation.")
    c = chunk_article(a)[0]
    from desk.corpus import index_text
    assert index_text(c).startswith("Seat count is wrong.")
