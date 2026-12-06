import os
from dotenv import load_dotenv

load_dotenv()

SENTRY_DSN = os.getenv("SENTRY_DSN")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION")
FRONTEND_URL = os.getenv("FRONTEND_URL", "https://askzavo.com")
# Phone alerts (Web Push). Unset = alerts silently off. The public half goes
# to Vercel as NEXT_PUBLIC_VAPID_PUBLIC_KEY.
VAPID_PRIVATE_KEY = os.getenv("VAPID_PRIVATE_KEY")
VAPID_SUBJECT = os.getenv("VAPID_SUBJECT", "mailto:noreply@askzavo.com")

# Indexing worker (see jobs.py / worker_main.py). All of the GCP_* values
# plus WORKER_URL must be set for jobs to go to Cloud Tasks; otherwise they
# run in a background thread on this instance. WORKER_SECRET is shared by
# both services: the worker rejects any request without it.
WORKER_URL = os.getenv("WORKER_URL")
WORKER_SECRET = os.getenv("WORKER_SECRET")
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
GCP_TASKS_LOCATION = os.getenv("GCP_TASKS_LOCATION", "asia-south1")
GCP_TASKS_QUEUE = os.getenv("GCP_TASKS_QUEUE", "indexing")
# The service account key (JSON, as one env var) used to create tasks.
GCP_SERVICE_ACCOUNT_JSON = os.getenv("GCP_SERVICE_ACCOUNT_JSON")
BACKEND_PUBLIC_URL = os.getenv("BACKEND_PUBLIC_URL", "http://localhost:8000")
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN")

WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN")
WHATSAPP_PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
WHATSAPP_VERIFY_TOKEN = os.getenv("WHATSAPP_VERIFY_TOKEN")

# Lets our own Next.js routes hand us the real visitor IP for rate-limit
# keys. Without it every anonymous caller shares one bucket, because the
# only forwarded hop we can trust is our frontend's egress address. See
# client_ip() in ratelimit.py. Unset means "fall back to that old
# behaviour", so deploying before setting it changes nothing.
INTERNAL_PROXY_SECRET = os.getenv("INTERNAL_PROXY_SECRET", "")

TELEGRAM_WEBHOOK_SECRET = os.getenv("TELEGRAM_WEBHOOK_SECRET")

META_APP_ID = os.getenv("META_APP_ID")
META_APP_SECRET = os.getenv("META_APP_SECRET")

SHOPIFY_API_KEY = os.getenv("SHOPIFY_API_KEY", "")
SHOPIFY_API_SECRET = os.getenv("SHOPIFY_API_SECRET", "")
# read_orders/write_orders added for Piece 2's order write-back (push_order_to_shopify
# in shop.py) — without these, the OAuth token Piece 1 issues has no permission to
# call orderCreate, and write-back would fail with a Shopify permissions error on
# every single order. Scopes are locked in at connect time, so changing this after a
# merchant already connected requires disconnecting and reconnecting to pick up the
# new permissions — it isn't retroactive.
SHOPIFY_APP_SCOPES = os.getenv("SHOPIFY_APP_SCOPES", "read_products,read_inventory,read_orders,write_orders")
SHOPIFY_REDIRECT_URI = os.getenv("SHOPIFY_REDIRECT_URI", f"{BACKEND_PUBLIC_URL}/shopify/oauth/callback")
SHOPIFY_API_VERSION = os.getenv("SHOPIFY_API_VERSION", "2026-07")

# Razorpay Technology Partner OAuth app credentials ("Connect with Razorpay"
# flow, backend/razorpay_oauth.py) — distinct from shop.py's
# RAZORPAY_KEY_ID/RAZORPAY_KEY_SECRET, which remain the deprecated-but-
# still-supported manual per-merchant key fallback for shops that haven't
# reconnected via OAuth yet.
RAZORPAY_PARTNER_CLIENT_ID = os.getenv("RAZORPAY_PARTNER_CLIENT_ID", "")
RAZORPAY_PARTNER_CLIENT_SECRET = os.getenv("RAZORPAY_PARTNER_CLIENT_SECRET", "")
RAZORPAY_PARTNER_REDIRECT_URI = os.getenv("RAZORPAY_PARTNER_REDIRECT_URI", f"{BACKEND_PUBLIC_URL}/razorpay/oauth/callback")
# "test" | "live" — passed as the token endpoint's `mode` param. Razorpay
# issues separate Development/Production client_id+secret pairs per
# Partner app; per their docs a Production client can only ever request
# live-mode tokens, but a Development client needs this explicit to get a
# test-mode (sandbox) token instead of silently defaulting to live. Flip to
# "live" (and swap in the Production client_id/secret) when going live.
RAZORPAY_PARTNER_MODE = os.getenv("RAZORPAY_PARTNER_MODE", "test")
# One shared secret covering every connected sub-merchant account — Razorpay
# Partner webhooks are configured once at the application level, not per
# merchant (confirmed against Razorpay's Partner OAuth docs).
RAZORPAY_WEBHOOK_SECRET = os.getenv("RAZORPAY_WEBHOOK_SECRET", "")

# Razorpay Billing — Zavo's OWN Razorpay merchant account, charging Zavo's
# OWN SaaS customers (Pro/Business subscriptions). A THIRD, distinct
# Razorpay credential concept in this codebase — do not confuse with:
#   - RAZORPAY_PARTNER_* above (backend/razorpay_oauth.py) — OAuth so
#     Zavo's Shop/Appointment merchants connect THEIR OWN account.
#   - RAZORPAY_KEY_ID/RAZORPAY_KEY_SECRET (backend/shop.py) — legacy
#     manual per-merchant fallback keys, also not Zavo's own account.
# Zavo IS the merchant here — plain Basic Auth via the razorpay-python SDK
# (razorpay.Client(auth=(id, secret))), no OAuth counterparty involved.
RAZORPAY_BILLING_KEY_ID = os.getenv("RAZORPAY_BILLING_KEY_ID", "")
RAZORPAY_BILLING_KEY_SECRET = os.getenv("RAZORPAY_BILLING_KEY_SECRET", "")
RAZORPAY_BILLING_WEBHOOK_SECRET = os.getenv("RAZORPAY_BILLING_WEBHOOK_SECRET", "")

RAZORPAY_PRO_MONTHLY = os.getenv("RAZORPAY_PRO_MONTHLY", "")
RAZORPAY_PRO_YEARLY = os.getenv("RAZORPAY_PRO_YEARLY", "")
RAZORPAY_BUSINESS_MONTHLY = os.getenv("RAZORPAY_BUSINESS_MONTHLY", "")
RAZORPAY_BUSINESS_YEARLY = os.getenv("RAZORPAY_BUSINESS_YEARLY", "")

# Server-side allowlist — /billing/subscribe resolves a {plan}/{billing} key
# to a plan_id itself; the client never sends a raw price/plan id. This is
# actually a fix over the old Stripe flow, where price_id came straight off
# the request body with no validation it was one of the known prices.
PLAN_TO_RAZORPAY_PLAN_ID = {
    ("pro", "monthly"): RAZORPAY_PRO_MONTHLY,
    ("pro", "yearly"): RAZORPAY_PRO_YEARLY,
    ("business", "monthly"): RAZORPAY_BUSINESS_MONTHLY,
    ("business", "yearly"): RAZORPAY_BUSINESS_YEARLY,
}

# Razorpay plan_id -> plan name, mirrors PRICE_TO_PLAN's old shape exactly.
# Used by the billing webhook to resolve profiles.plan from a subscription's
# current plan_id.
RAZORPAY_PLAN_TO_PLAN = {
    RAZORPAY_PRO_MONTHLY: "pro",
    RAZORPAY_PRO_YEARLY: "pro",
    RAZORPAY_BUSINESS_MONTHLY: "business",
    RAZORPAY_BUSINESS_YEARLY: "business",
}

PLAN_LIMITS = {
    # maxFileMB: a plan-tiered replacement for exposing MAX_CHUNKS_PER_INGEST
    # to users as "pages" — that number is a flat internal safety backstop
    # (see below), not something a merchant can judge before uploading, and
    # its real dollar cost is trivial either way. File size is the metric
    # every comparable product (Chatbase, Voiceflow, Intercom Fin) actually
    # surfaces, and unlike the chunk cap, it's a legitimate free->pro lever:
    # free's 10MB comfortably fits a real single scanned catalog/menu (2-8MB
    # typical) so ordinary usage is never rejected, while a genuinely large
    # PDF hits a real wall. Business stays at 49MB -- the Storage bucket's
    # own existing hard file_size_limit, so it's effectively uncapped beyond
    # the technical ceiling that already existed before this.
    #
    # items: ONE shared limit on everything in the knowledge base — uploaded
    # documents, text notes, Google Sheets, Excel files, websites and
    # databases together (see usage.count_knowledge_items). Separate
    # "25 documents / 3 sources" counters were confusing to merchants, and a
    # typical small business needs ~5-10 items (menu/price list, FAQ note,
    # website, a sheet, a few PDFs), so Pro covers that with room to spare.
    # reminderCustomers: rows on the Reminders tab (customer_plans).
    "free":     {"conversations": 300,   "seats": 1,   "items": 3,  "maxFileMB": 10, "reminderCustomers": 25},
    "pro":      {"conversations": 5000,  "seats": 5,   "items": 15, "maxFileMB": 25, "reminderCustomers": 2000},
    "business": {"conversations": 25000, "seats": 100, "items": 50, "maxFileMB": 49, "reminderCustomers": 20000},
}

# Hard ceilings that apply on EVERY plan, including business. Embedding is
# billed per chunk against our own OpenAI key, so without these a single
# 5,000-page PDF or a 100k-row sheet is one unbounded bill that no
# per-plan document count would catch.
MAX_CHUNKS_PER_INGEST = 3000
MAX_SHEET_ROWS = 5000

# /public/leads is unauthenticated by design (a visitor filling the widget's
# lead form has no account), and nothing in PLAN_LIMITS bounds the leads
# table. Without a ceiling, a scripted submitter could grow one project's
# contact list without limit — and campaigns.py sends a PAID WhatsApp
# template to every row with a phone number.
MAX_LEADS_PER_PROJECT = 50000

# A flow's "time delay" node parks a customer and resumes them later, held
# open by a sleeping thread for up to 22 hours. One per customer per delay
# node, previously unbounded — a slow memory leak that a busy flow turns
# into a fast one. Past this ceiling flows.py advances immediately instead
# of sleeping, so customers still progress; they just progress early.
MAX_FLOW_DELAY_THREADS = 200

# Every campaign recipient is one WhatsApp template message billed by Meta,
# and resolve_contacts will return every lead in the project — up to
# MAX_LEADS_PER_PROJECT above. So one request meant up to 50,000 paid
# messages, with no rate limit and no confirmation step. This is the hard
# ceiling on what a single campaign (or a single stolen session) can spend.
MAX_CAMPAIGN_RECIPIENTS = 1000
# A campaign is a unit of work worth up to MAX_CAMPAIGN_RECIPIENTS paid
# messages, so this is deliberately per-hour, not per-minute.
MAX_CAMPAIGNS_PER_HOUR = 10

# Fail fast at boot, not on the first real request. Limited to vars that
# every request path needs regardless of which channel/feature a merchant
# uses (DB, embeddings, vector store) — WhatsApp/Telegram/Shopify/Razorpay
# credentials are deliberately excluded, since those are per-feature and
# already degrade gracefully (e.g. a merchant simply can't connect that
# channel) rather than breaking the whole app.
_REQUIRED_ENV_VARS = {
    "SUPABASE_URL": SUPABASE_URL,
    "SUPABASE_SERVICE_ROLE_KEY": SUPABASE_SERVICE_ROLE_KEY,
    "OPENAI_API_KEY": OPENAI_API_KEY,
    "QDRANT_URL": QDRANT_URL,
    "QDRANT_API_KEY": QDRANT_API_KEY,
    "QDRANT_COLLECTION": QDRANT_COLLECTION,
}
_missing_env_vars = [name for name, value in _REQUIRED_ENV_VARS.items() if not value]
if _missing_env_vars:
    raise RuntimeError(
        f"Missing required environment variable(s): {', '.join(_missing_env_vars)}. "
        "Set them before starting the app."
    )