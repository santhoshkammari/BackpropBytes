"""Generate the Evidence Desk corpus.

The same seed writes the same files, so two people can compare numbers.

    python make_corpus.py --out data
    python make_corpus.py --out data --truth

Writes articles.jsonl, tickets.jsonl, clicks.csv and eval_queries.jsonl.
Every planted defect is in one place: the "plant defects" block in main().
"""
import argparse
import csv
import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path

PRODUCTS = ["billing", "sync", "auth", "export"]
PLANS = ["free", "pro", "enterprise"]
LOCALES = ["en-US", "en-GB", "de-DE", "ja-JP"]

# One row per support issue. The article is the source of truth; tickets and
# queries are noisy copies of it.
ISSUES = [
    dict(key="billing-duplicate-charge", product="billing",
         title="Duplicate charge after a plan change",
         symptom="A customer sees two charges on the same day right after upgrading a plan.",
         cause="The proration invoice and the renewal invoice are created in the same billing run, so both hit the card.",
         fix=["Open Billing > Invoices, find the two charges and void the proration one.",
              "If the charge already settled, refund it from the same screen; the money posts in 3 to 5 days."],
         policy="Refunds are available within 14 days of the charge.",
         lex=["duplicate charge after plan change", "two charges same day upgrade"],
         para=["why did my card get billed twice when i switched plans",
               "i paid double after changing my subscription"]),
    dict(key="billing-missing-po", product="billing",
         title="Invoice is missing the purchase order number",
         symptom="An invoice arrives without the purchase order number the finance team needs.",
         cause="The PO field is copied from the billing profile, and it is empty when nobody filled it in before the renewal.",
         fix=["Open Billing > Profile > Tax and enter the purchase order number.",
              "Old invoices are not rewritten; download the credit note and attach it to the missing one."],
         policy="Invoices are immutable once issued; a credit note is the official correction.",
         lex=["invoice missing purchase order number", "po number not on invoice"],
         para=["finance says our order reference is not printed on the bill",
               "where do i put the po so it shows up next time"]),
    dict(key="billing-failed-payment", product="billing",
         title="Card payment failed and the account went read-only",
         symptom="A payment fails, the retry runs for three days, and then the workspace turns read-only.",
         cause="Dunning retries on days 1, 3 and 5; after the last failure the account is downgraded until a payment succeeds.",
         fix=["Update the card in Billing > Payment methods, then press Retry now on the open invoice.",
              "Ask support to lift the read-only lock while the bank investigates."],
         policy="Data is kept for 60 days after a downgrade.",
         lex=["card payment failed account read-only", "workspace locked after failed payment"],
         para=["i cannot edit anything because the last charge bounced",
               "how do i get out of read-only after my bank declined"]),
    dict(key="billing-refund-late", product="billing",
         title="Refund approved but the money has not arrived",
         symptom="A refund is marked done in the billing screen but the customer cannot see it.",
         cause="The refund was issued to the card, and card networks take up to 10 business days to show it.",
         fix=["Check Billing > Invoices for the refund id and confirm it was sent to the original card.",
              "Ask the customer to check the statement from the following week before opening a second refund."],
         policy="Never issue a second refund for the same charge; it double-pays when both settle.",
         lex=["refund approved but not received", "money not back after refund"],
         para=["support says they refunded me but my bank shows nothing",
               "how long until the credit appears on my statement"]),
    dict(key="billing-seat-count", product="billing",
         title="Seat count is wrong after inviting a teammate",
         symptom="The bill shows more seats than the team ever invited.",
         cause="Pending invitations reserve a seat immediately, and an expired invitation does not always release it.",
         fix=["Open Billing > Seats and remove the pending invitation that expired.",
              "Seats are prorated on the next invoice, so the credit appears there, not today."],
         policy="Seats are billed monthly in advance and credited pro rata.",
         lex=["seat count wrong after invite", "extra seats on bill"],
         para=["we only have five people but got charged for seven",
               "invited someone who never joined and still pay for them"]),
    dict(key="sync-stuck-waiting", product="sync",
         title="Sync is stuck at Waiting for a large file",
         symptom="A large file sits at Waiting for hours while everything else syncs.",
         cause="Files over 2 GB are queued behind a rate limit and the status text does not explain the wait.",
         fix=["Check Settings > Sync for the queue and the file size.",
              "Split archives over 2 GB, or raise the limit in Settings > Transfer before uploading again."],
         policy="A single file is limited to 5 GB on pro and 20 GB on enterprise.",
         lex=["sync stuck waiting large file", "file will not sync size"],
         para=["one huge archive just says waiting forever while small docs go through",
               "is there a cap on how big a file can sync"]),
    dict(key="sync-conflict-copies", product="sync",
         title="Conflict copies after editing offline",
         symptom="Two versions of the same document appear after a laptop was offline.",
         cause="Both sides edited the file, so the client keeps both and names the loser with a conflict suffix.",
         fix=["Open the copy named conflict and compare it with the original.",
              "Merge by hand, delete the loser, and keep the file open online for a minute so the merge syncs."],
         policy="Nothing is deleted automatically when two edits collide.",
         lex=["conflict copy after offline edit", "two versions of same document"],
         para=["i edited on the plane and now there are two files",
               "which one is the real document after sync"]),
    dict(key="sync-deleted-returns", product="sync",
         title="Deleted file comes back after a day",
         symptom="A file deleted in the app reappears the next morning.",
         cause="A second device still had the file in its local folder and uploaded it again.",
         fix=["Pause sync on the other device before deleting.",
              "Delete from the web app, empty the trash, and only then resume the device."],
         policy="The trash keeps files for 30 days.",
         lex=["deleted file came back", "file reappears after delete"],
         para=["i removed something yesterday and it is back today",
               "why does a delete not stick"]),
    dict(key="sync-slow-many-files", product="sync",
         title="Sync is slow with thousands of small files",
         symptom="A folder of tens of thousands of small files takes hours.",
         cause="Every file costs one metadata round trip; small files are latency-bound, not bandwidth-bound.",
         fix=["Pack the folder into a single archive before uploading.",
              "For a library or node_modules tree, use the CLI with --batch to cut round trips."],
         policy="",
         lex=["sync slow many small files", "thousands of files slow"],
         para=["uploading my code folder takes forever although it is tiny",
               "is it the number of files rather than the size"]),
    dict(key="sync-metered-pause", product="sync",
         title="Sync paused on a metered connection",
         symptom="Nothing syncs on a phone hotspot and no message explains it.",
         cause="The client pauses large transfers on metered networks unless the setting is changed.",
         fix=["Open Settings > Sync and turn off Pause on metered networks.",
              "The status bar shows a paused icon while this is active."],
         policy="",
         lex=["sync paused metered connection", "hotspot no sync"],
         para=["nothing moves when i tether from my phone",
               "does it stop on mobile data on purpose"]),
    dict(key="auth-account-locked", product="auth",
         title="Account locked after too many sign-in attempts",
         symptom="The sign-in page says the account is locked and the password is not wrong.",
         cause="Ten failures in fifteen minutes lock the account for thirty minutes, and a locked account rejects even the right password.",
         fix=["Wait thirty minutes, or use Forgot password to unlock immediately.",
              "If an old device keeps retrying, sign it out from Settings > Security first."],
         policy="Support never asks for a password.",
         lex=["account locked too many attempts", "cannot sign in locked"],
         para=["it says locked even though i know my password",
               "some old phone keeps guessing and now i am out"]),
    dict(key="auth-sso-loop", product="auth",
         title="SSO login loops back to the sign-in page",
         symptom="After the identity provider approves, the browser returns to the sign-in page.",
         cause="The SAML assertion is expired on arrival when the identity provider clock is more than two minutes ahead.",
         fix=["Ask the IdP admin to sync the server clock and keep assertion lifetime at five minutes.",
              "As a stopgap, sign in with a password on a break-glass account and open a support ticket."],
         policy="SSO is available on enterprise only.",
         lex=["sso login loop", "saml returns to sign in"],
         para=["okta says ok but i land back at the login screen",
               "single sign-on keeps bouncing me"]),
    dict(key="auth-reset-email", product="auth",
         title="Password reset email never arrives",
         symptom="The reset mail is not in the inbox after several tries.",
         cause="Mail from the reset domain is filtered as spam by some corporate gateways, and a hard bounce stops further sends.",
         fix=["Check the spam folder and allow the sender domain in the mail gateway.",
              "If the address was marked bounced, support can clear it from Settings > Security."],
         policy="Reset links expire after one hour.",
         lex=["password reset email not arriving", "no reset mail"],
         para=["i never get the link to change my password",
               "mail from you is blocked by our company"]),
    dict(key="auth-mfa-lost", product="auth",
         title="Lost the MFA device and cannot get in",
         symptom="The authenticator phone is gone and the login asks for a code.",
         cause="MFA is required after it is enabled, so a lost device needs a recovery path.",
         fix=["Use one of the recovery codes saved when MFA was enabled.",
              "Without codes, support verifies the account owner and removes the factor after a video call."],
         policy="Recovery codes are single-use; ten are issued.",
         lex=["lost mfa device", "authenticator gone cannot login"],
         para=["my phone broke and i need the six digit code",
               "i have no way to pass two factor"]),
    dict(key="auth-token-invalid", product="auth",
         title="API token stopped working after rotation",
         symptom="Every API call returns unauthorized right after a token was rotated.",
         cause="Two tokens are valid at once for one hour by design, but a cached token in the client can outlive that window.",
         fix=["Create the new token, deploy it everywhere, then revoke the old one after an hour.",
              "Check Settings > API tokens for the last-used time to find the client still on the old key."],
         policy="Tokens are shown once; store them in a secret manager.",
         lex=["api token invalid after rotation", "401 after new token"],
         para=["i replaced my key and now everything is unauthorized",
               "old client still uses the revoked key"]),
    dict(key="export-stuck-99", product="export",
         title="Export stuck at 99 percent",
         symptom="The progress bar sits at 99 percent for a long time.",
         cause="The last step writes the archive to cold storage, and the percentage does not include that copy.",
         fix=["Wait for the email link; a large export can take ten more minutes after 99 percent.",
              "If it has been over an hour, cancel it and export a narrower date range."],
         policy="Export links are valid for seven days.",
         lex=["export stuck at 99", "progress bar hangs"],
         para=["the download never finishes although it looks done",
               "why is the last percent so slow"]),
    dict(key="export-garbled-text", product="export",
         title="Export has garbled characters",
         symptom="Names with accents show as strange symbols in the CSV.",
         cause="The file is UTF-8 and the spreadsheet opens it as a legacy local encoding.",
         fix=["Open the CSV with UTF-8 selected, or use the Excel-friendly export that adds a BOM.",
              "Never re-save as latin-1; that loses the characters for good."],
         policy="",
         lex=["export garbled characters", "csv weird symbols accents"],
         para=["türkiye becomes tÃ¼rkiye in excel",
               "non english names look broken after download"]),
    dict(key="export-missing-rows", product="export",
         title="Export is missing rows that are on screen",
         symptom="The CSV has fewer rows than the table in the app.",
         cause="The export applies the active filter, and the table hides archived rows by default.",
         fix=["Clear the filters and turn on Show archived before exporting.",
              "Compare the row count in the header with the line count of the file."],
         policy="An export never contains more rows than the current view.",
         lex=["export missing rows", "csv fewer rows than table"],
         para=["i see 500 records but only get 300 in the file",
               "where did the archived items go"]),
    dict(key="export-scheduled-missing", product="export",
         title="Scheduled export was not delivered",
         symptom="The weekly export email never arrived.",
         cause="The delivery address hard-bounced once, and the schedule is disabled after a bounce.",
         fix=["Fix the address in the schedule and turn it back on.",
              "The last file is still in Exports > History and can be downloaded."],
         policy="Schedules pause after one hard bounce.",
         lex=["scheduled export not delivered", "weekly export missing"],
         para=["my monday report did not show up in mail",
               "the recurring download stopped"]),
    dict(key="export-pdf-layout", product="export",
         title="PDF export breaks the layout",
         symptom="Tables spill off the page in the PDF.",
         cause="The PDF uses the print stylesheet, and wide tables are not wrapped in it.",
         fix=["Use landscape or a smaller page size in the export options.",
              "Split very wide tables by columns, or export CSV and print from a tool that paginates."],
         policy="",
         lex=["pdf export layout broken", "table off the page"],
         para=["the printed file cuts off my columns",
               "how do i fit a wide table on one page"]),
]

POLICIES = [
    ("policy-refund", "billing", "Refund policy",
     "Refunds are issued to the original payment method within 14 days of the charge. Card networks can take up to 10 business days more. A second refund is never issued for the same charge."),
    ("policy-retention", "billing", "Data retention policy",
     "Workspace data is kept for 60 days after a downgrade and 30 days in the trash. Backups roll off after 90 days. Exports of deleted data are not possible after that."),
    ("policy-sla", "sync", "Service levels",
     "Sync is designed for 99.9 percent monthly availability. Support answers pro tickets in one business day and enterprise tickets in four hours. Planned maintenance is announced a week ahead."),
    ("policy-passwords", "auth", "Password and access policy",
     "Passwords need 12 characters. MFA is strongly recommended and required for enterprise admins. Support never asks for a password or a one-time code."),
    ("policy-export-limits", "export", "Export limits",
     "A manual export is capped at 5 million rows and seven days of link validity. Scheduled exports run in the workspace time zone. Archives over 2 GB are split into parts."),
]

NOISE = [
    ("noise-releases", "How we name releases", "Releases use a fruit name, a number and a date in the changelog. The marketing team picks the fruit; nobody else should."),
    ("noise-offices", "Office locations", "The company has offices in three cities and a remote-first policy. Visitors sign in at the front desk and wear a badge."),
    ("noise-changelog", "How we write changelogs", "Each entry starts with the user-visible change, then the internal reason. Entries are grouped by product and linked to the ticket when it is public."),
    ("noise-brand", "Brand assets", "Logos, colors and fonts live in the brand folder. Do not recolor the logo, do not stretch it, and ask for a new size instead of resampling."),
    ("noise-careers", "Careers and interviews", "The interview loop is a screen, a practical exercise and a team day. Feedback is written the same day and shared with the candidate by the recruiter."),
]

NOISE_SENTENCES = [
    "We have been a customer for three years.",
    "This is blocking my team this morning.",
    "I already tried restarting the app.",
    "Screenshot attached in the portal.",
    "Please reply with the next step.",
    "We are on the {plan} plan.",
]

PII_BITS = [
    "For example, reach the admin at jane.doe@example.com.",
    "Call +1 (415) 555-0134 if the portal is down.",
    "The test card 4111 1111 1111 1111 was used in staging.",
    "Never share SSN 123-45-6789 in a ticket.",
    "Old thread: https://internal.example.com/ticket/8123",
]

TYPOS = {"the": "teh", "login": "log in", "password": "pasword", "export": "exprot",
         "invoice": "invoce", "refund": "refnd", "sync": "sycn", "account": "acount"}


def typo(text, rng, rate=0.25):
    out = []
    for word in text.split():
        if word in TYPOS and rng.random() < 0.6:
            out.append(TYPOS[word])
        elif len(word) > 5 and rng.random() < rate:
            i = rng.randrange(1, len(word) - 1)
            out.append(word[:i] + word[i + 1] + word[i] + word[i + 2:])
        else:
            out.append(word)
    return " ".join(out)


def article_text(issue, updated, status="current", stale=False):
    lines = [f"# {issue['title']}", "",
             f"Product: {issue['product']} · Status: {status} · Updated: {updated}", "",
             issue["symptom"], "", issue["cause"], "",
             "Fix: " + issue["fix"][0], "", issue["fix"][1], ""]
    if issue["policy"]:
        lines += [issue["policy"], ""]
    if stale:
        lines += ["This article is kept for history. It described the old workaround: contact support and wait for a manual fix.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--tickets", type=int, default=500)
    ap.add_argument("--truth", action="store_true", help="print the hidden per-issue answer key")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    start = date(2024, 1, 8)
    articles = []
    for n, issue in enumerate(ISSUES):
        updated = start + timedelta(days=n * 17)
        articles.append(dict(id=f"kb-{n:03d}", title=issue["title"], product=issue["product"],
                             text=article_text(issue, updated.isoformat()), updated_at=updated.isoformat(),
                             status="current", canonical=issue["key"]))
        # an older copy of every third article, with the old workaround
        if n % 3 == 0:
            old = updated - timedelta(days=120)
            articles.append(dict(id=f"kb-{n:03d}-v1", title=issue["title"],
                                 product=issue["product"],
                                 text=article_text(issue, old.isoformat(), status="outdated", stale=True),
                                 updated_at=old.isoformat(), status="outdated", canonical=issue["key"]))
    for pid, product, title, text in POLICIES:
        articles.append(dict(id=pid, title=title, product=product, text=f"# {title}\n\n{text}\n",
                             updated_at="2025-06-01", status="policy", canonical=title))
    for nid, title, text in NOISE:
        articles.append(dict(id=nid, title=title, product=rng.choice(PRODUCTS),
                             text=f"# {title}\n\n{text}\n", updated_at="2025-02-14", status="current",
                             canonical=title))
    # PII in a few articles: the index must never contain it
    for k, bit in enumerate(PII_BITS):
        articles[k * 5]["text"] += "\n" + bit + "\n"

    tickets = []
    pref = [rng.choice(PRODUCTS) for _ in range(300)]  # each customer mostly lives in one product
    for i in range(args.tickets):
        user = rng.randrange(300)
        pool = [x for x in ISSUES if x["product"] == pref[user]] if rng.random() < 0.8 else ISSUES
        issue = rng.choice(pool)
        q = rng.choice(issue["lex"] + issue["para"])
        plan = rng.choice(PLANS)
        created = datetime(2025, 1, 1) + timedelta(days=rng.randrange(700), minutes=rng.randrange(1440))
        body = f"Hi, {q}. " + rng.choice(NOISE_SENTENCES).format(plan=plan) + " Ticket " + f"T-{1000 + i}"
        tickets.append(dict(ticket_id=f"T-{1000 + i}", user_id=f"u-{user:03d}",
                            product=issue["product"], plan=plan, locale=rng.choice(LOCALES),
                            subject=q, body=body, created_at=created.isoformat(timespec="minutes"),
                            resolved_article=f"kb-{ISSUES.index(issue):03d}", csat=rng.choice([1, 2, 3, 4, 5]),
                            gold_issue=issue["key"]))

    # ---------------- plant defects (the messy part) ----------------
    for t in rng.sample(tickets, 8):  # wrong product label
        t["product"] = rng.choice([p for p in PRODUCTS if p != t["product"]])
    for t in rng.sample(tickets, 5):  # empty body
        t["body"] = ""
    for t in rng.sample(tickets, 3):  # giant body
        t["body"] = (t["body"] + " ") * 40
    for t in rng.sample(tickets, 4):  # future timestamps
        t["created_at"] = "2031-04-01T09:00"
    for t in rng.sample(tickets, 6):  # PII in the ticket
        t["body"] += " " + rng.choice(PII_BITS)
    for t in rng.sample(tickets, 10):  # missing plan
        t["plan"] = ""
    tickets += [dict(x) for x in rng.sample(tickets, 10)]  # duplicate rows

    # clicks: the gold article plus five distractors, with position bias
    clicks = []
    for t in tickets:
        gold = t["resolved_article"]
        pool = [f"kb-{j:03d}" for j in range(len(ISSUES)) if f"kb-{j:03d}" != gold]
        cand = [gold] + rng.sample(pool, 5)
        rng.shuffle(cand)
        for rank, aid in enumerate(cand, 1):
            p = 0.85 / rank if aid == gold else 0.02
            clicked = int(rng.random() < p)
            clicks.append(dict(ticket_id=t["ticket_id"], user_id=t["user_id"], article_id=aid,
                               rank=rank, clicked=clicked,
                               helpful=int(clicked and aid == gold and rng.random() < 0.8)))

    evals = []
    for n, issue in enumerate(ISSUES):
        for k, (kind, q) in enumerate([("lexical", "how to fix " + issue["lex"][0]),
                                      ("lexical", "how do i fix " + issue["lex"][1]),
                                      ("paraphrase", issue["para"][0] + " what should i do"),
                                      ("paraphrase", "how do i sort out: " + issue["para"][1])]):
            segment = "free" if k % 2 == 0 else "enterprise"
            text = typo(q, rng) if segment == "free" else q
            evals.append(dict(qid=f"q{n:02d}-{k}", query=text, query_type=kind, segment=segment,
                              product=issue["product"], gold_article=f"kb-{n:03d}",
                              gold_sentences=[issue["fix"][0], issue["fix"][1]], answerable=True,
                              split="dev" if (n + k) % 2 == 0 else "test"))
    off_topic = ["what is the weather in berlin tomorrow", "how do i bake sourdough bread",
                 "who won the match last night", "what is a good name for a cat",
                 "how tall is mount everest", "can you write a poem about the sea",
                 "what is the capital of peru", "recommend a movie for tonight",
                 "how many calories in an apple", "translate hello into french",
                 "what is the price of bitcoin", "how do i knit a scarf",
                 "best phone under 500 dollars", "how to grow tomatoes on a balcony",
                 "what time is it in tokyo", "explain quantum tunnelling to a child",
                 "how do i learn to play guitar", "what is the best pizza dough",
                 "how do i fix a flat bicycle tyre", "suggest a podcast about history"]
    for n, q in enumerate(off_topic):
        evals.append(dict(qid=f"qx{n:02d}", query=q, query_type="unanswerable", segment="enterprise" if n % 2 else "free",
                          product="", gold_article="", gold_sentences=[], answerable=False,
                          split="dev" if n < 10 else "test"))

    def dump_jsonl(name, rows):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump_jsonl("articles.jsonl", articles)
    dump_jsonl("tickets.jsonl", tickets)
    dump_jsonl("eval_queries.jsonl", evals)
    with open(out / "clicks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(clicks[0]))
        w.writeheader()
        w.writerows(clicks)
    meta = dict(seed=args.seed, articles=len(articles), tickets=len(tickets), clicks=len(clicks),
                eval_queries=len(evals), issues=len(ISSUES), products=PRODUCTS,
                generated_on="2026-12-21")
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    if args.truth:
        print(json.dumps({i["key"]: {"article": f"kb-{n:03d}", "answer": i["fix"][0]}
                          for n, i in enumerate(ISSUES)}, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
