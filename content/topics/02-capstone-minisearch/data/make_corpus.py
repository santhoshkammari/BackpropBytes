"""Build the capstone corpus: a small support knowledge base for a fictional API company.

    python data/make_corpus.py                     # writes data/corpus.jsonl (30 docs)
    python data/make_corpus.py --n 100000 --out /tmp/big.jsonl   # scaled corpus for benchmarks

The 30 documents are written by hand. `--n` repeats them and appends seeded noise
words, which keeps the vocabulary realistic while growing the posting lists.
"""
import argparse
import json
import random
from pathlib import Path

DOCS = [
    dict(title="Reset your password", date="2025-01-14", tags=["account", "security"],
         body="Use the Forgot password link on the sign-in page. We email a reset link that expires in 30 minutes. "
              "If the email does not arrive, check spam and confirm your address under Settings > Profile."),
    dict(title="Two-factor authentication", date="2025-01-20", tags=["account", "security"],
         body="Enable 2FA under Settings > Security. We support authenticator apps and hardware keys. "
              "Recovery codes are shown once; store them offline."),
    dict(title="Rotate an API key", date="2025-02-03", tags=["api", "security"],
         body="Create a new key, deploy it, then revoke the old one. Keys are shown once, at creation. "
              "Revoking a key takes effect within 60 seconds."),
    dict(title="Rate limits", date="2025-02-10", tags=["api", "performance"],
         body="Every plan has a requests-per-minute limit. A 429 response includes Retry-After. "
              "Back off exponentially and retry; do not hammer the endpoint."),
    dict(title="Billing cycle and invoices", date="2025-02-18", tags=["billing"],
         body="Plans renew monthly on the signup date. Invoices are emailed and available under Billing > History. "
              "Prices exclude tax."),
    dict(title="Refund policy", date="2025-03-02", tags=["billing"],
         body="We refund unused subscription time within 14 days of a charge. Hardware is refundable within 30 days "
              "if unopened. Refunds return to the original card within 5 business days."),
    dict(title="Cancel your subscription", date="2025-03-09", tags=["billing", "account"],
         body="Cancel under Billing > Plan. Access continues until the end of the paid period. "
              "Cancelling does not delete your data."),
    dict(title="Upgrade or downgrade a plan", date="2025-03-15", tags=["billing"],
         body="Changes apply immediately and are prorated. A downgrade may reduce limits, so check storage and "
              "seats first."),
    dict(title="Fix a failed card payment", date="2025-03-22", tags=["billing", "card"],
         body="A declined card is retried three times over 7 days. Update the card under Billing > Payment method. "
              "If your bank blocked the charge, ask them to allow it."),
    dict(title="Webhook retries and signatures", date="2025-04-01", tags=["api", "webhooks"],
         body="We retry failed webhooks with exponential backoff for 24 hours. Verify the X-Acme-Signature header "
              "with your endpoint secret before trusting a payload."),
    dict(title="Debug a 401 Unauthorized", date="2025-04-08", tags=["api"],
         body="A 401 means the key is missing, malformed or revoked. Check the Authorization header, then the "
              "key's status in the dashboard."),
    dict(title="Debug a 429 Too Many Requests", date="2025-04-08", tags=["api", "performance"],
         body="You are over the rate limit. Read Retry-After, slow down, or request a higher limit. "
              "Bursts count against the same window."),
    dict(title="Install the Python SDK", date="2025-04-15", tags=["api", "sdk"],
         body="pip install acme-sdk. Set ACME_API_KEY in the environment. The client reads it automatically; "
              "never commit keys to git."),
    dict(title="Install the Node SDK", date="2025-04-15", tags=["api", "sdk"],
         body="npm install @acme/sdk. The client is ESM-only from version 3. Set ACME_API_KEY in the environment."),
    dict(title="Export your data", date="2025-04-22", tags=["account", "data"],
         body="Create an export under Settings > Data. Exports are JSON lines, delivered to a signed download URL "
              "that expires in 24 hours."),
    dict(title="Delete your account", date="2025-04-29", tags=["account", "data"],
         body="Deleting an account is permanent after a 30-day grace period. Backups expire after 90 days. "
              "Cancel billing first."),
    dict(title="Team roles and permissions", date="2025-05-06", tags=["account", "teams"],
         body="Owners manage billing; admins manage members; developers use the API; viewers are read-only. "
              "A member has exactly one role."),
    dict(title="Set up SSO", date="2025-05-13", tags=["security", "teams"],
         body="SAML SSO is available on Enterprise. Add the Acme metadata URL to your identity provider, then upload "
              "its metadata under Security > SSO. Test with one user first."),
    dict(title="Read the audit log", date="2025-05-20", tags=["security", "data"],
         body="The audit log records sign-ins, key changes and permission changes. Filter by actor or date, and "
              "export CSV for the last 90 days."),
    dict(title="Status page and incidents", date="2025-05-27", tags=["support"],
         body="status.acme.example reports outages and maintenance. Subscribe there for email updates. "
              "Open a ticket if your issue is not listed."),
    dict(title="Support hours and severity levels", date="2025-06-03", tags=["support"],
         body="Support answers Monday to Friday, 9:00 to 18:00 IST. Severity 1 (service down) is paged around the "
              "clock; severity 3 waits for business hours."),
    dict(title="Ship and return hardware", date="2025-06-10", tags=["hardware", "shipping"],
         body="Hardware ships in 5 business days via our courier. Keep the box for returns. Returns need an RMA "
              "number from support; refunds follow once we receive the box."),
    dict(title="Hardware warranty", date="2025-06-17", tags=["hardware"],
         body="The device warranty is 12 months from delivery. Water damage is not covered. "
              "Open a ticket with the serial number."),
    dict(title="Regions and data residency", date="2025-06-24", tags=["data", "performance"],
         body="Data stays in the region you choose: us-east, eu-west or ap-south. Cross-region replication is "
              "opt-in. Latency is lowest near the region."),
    dict(title="Backups and restore", date="2025-07-01", tags=["data"],
         body="We snapshot daily and keep 35 days. Restores are self-service for the last 7 days; older ones need "
              "support. Test a restore quarterly."),
    dict(title="Service level agreement", date="2025-07-08", tags=["billing", "support"],
         body="The SLA promises 99.9% monthly uptime. Credits are 10% for 99.0-99.9%, 25% below 99.0%. "
              "Claim credits within 30 days."),
    dict(title="Contact sales", date="2025-07-15", tags=["support", "billing"],
         body="Email sales@acme.example for plans above 100 seats. Include team size, region and expected request "
              "volume."),
    dict(title="Onboarding checklist", date="2025-07-22", tags=["account", "support"],
         body="Create an account, invite your team, create an API key, send one request, then set alerts. "
              "Most teams finish in a day."),
    dict(title="Email delivery problems", date="2025-07-29", tags=["support", "email"],
         body="Check spam, then add noreply@acme.example to your allowlist. Transactional email leaves our queue "
              "within 5 minutes. Bounces are retried for 24 hours."),
    dict(title="Incident: elevated API errors, March 2026", date="2026-03-05", tags=["support", "api"],
         body="On 2026-03-04 a bad deploy raised API errors to 12% for 40 minutes. A rollback fixed it. "
              "Postmortem and credits were posted on the status page."),
]

QUERIES = [
    "refund",
    "card AND refund",
    '"API key"',
    "(card OR bank) AND NOT invoice",
    "429 OR \"rate limit\"",
    "webhooks AND retries",
    "password AND NOT reset",
    '"failed card"',
    "backups AND restore",
    "NOT billing",
]


def corpus():
    return [dict(doc, id=i + 1) for i, doc in enumerate(DOCS)]


def scaled(n, seed=7):
    """n documents: the hand-written ones repeated, each with seeded noise words."""
    rng = random.Random(seed)
    base = corpus()
    vocab = sorted({w for d in base for w in (d["title"] + " " + d["body"]).lower().split()})
    for i in range(n):
        doc = dict(base[i % len(base)], id=i + 1)
        doc["body"] += " " + " ".join(rng.choices(vocab, k=rng.randint(4, 24)))
        yield doc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, help="write a scaled corpus of n docs instead")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", help="output path (default: corpus.jsonl next to this file)")
    args = ap.parse_args()
    here = Path(__file__).parent
    out = Path(args.out) if args.out else here / "corpus.jsonl"
    docs = scaled(args.n, args.seed) if args.n else corpus()
    with open(out, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    if not args.n:
        with open(here / "queries.jsonl", "w", encoding="utf-8") as f:
            for q in QUERIES:
                f.write(json.dumps({"query": q}) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
