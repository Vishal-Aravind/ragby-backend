import sentry_sdk
from sentry_sdk.scrubber import EventScrubber, DEFAULT_DENYLIST
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

from config import FRONTEND_URL, SENTRY_DSN

# init() quietly does nothing until SENTRY_DSN is actually set — safe to
# deploy either way. Once set, auto-captures unhandled exceptions (the raw
# 500s that, until now, only ever showed up as a print() in a console
# nobody was watching in real time). Must run before the FastAPI app is
# created. capture_exception() calls elsewhere in this codebase (for
# exceptions that are already caught and handled, not just left to crash)
# are themselves safe no-ops if init() was never called — that's why the
# import above stays unconditional even though init() is not.
if SENTRY_DSN:
    sentry_sdk.init(
        dsn=SENTRY_DSN,
        traces_sample_rate=0.1,
        send_default_pii=False,
        # Shop customer tokens and order receipts are bearer credentials that
        # ride in public request bodies; the default list only matches exact
        # key names like "token", so name them explicitly.
        event_scrubber=EventScrubber(
            denylist=DEFAULT_DENYLIST + ["customer_token", "receipt", "t", "r"], recursive=True),
    )
else:
    # Say so out loud. Every capture_exception() in this codebase is a
    # silent no-op without init(), so an unset DSN doesn't degrade error
    # reporting — it removes it entirely, with no symptom to notice.
    print(
        "WARNING: SENTRY_DSN is not set - exception logging is DISABLED. "
        "Errors will not be reported anywhere."
    )

# Import all routers
from usage import router as usage_router
from chat import router as chat_router
from ingest import router as ingest_router
from source_routes import router as source_router
from leads import router as leads_router
from telegram import router as telegram_router
from whatsapp import router as whatsapp_router
from billing import router as billing_router
from campaigns import router as campaigns_router
from template_library import router as template_library_router
from wa_templates import router as wa_templates_router
from shop import router as shop_router
from shop_store import router as shop_store_router
from shop_offers import router as shop_offers_router
from shop_invoice import router as shop_invoice_router
from appointments import router as appointments_router
from events import router as events_router
from reminders import router as reminders_router
from content_gaps import router as content_gaps_router
from auth import router as auth_router
from shopify_oauth import router as shopify_router
from razorpay_oauth import router as razorpay_oauth_router
from media_check import router as media_check_router
from web_flows.routes import router as web_flows_router


# -------------------------------------------------
# BACKGROUND SCHEDULER — appointment reminders + scheduled campaigns
# -------------------------------------------------
# How long a job_runs row is kept. The only reader is the admin System
# Health tab, which shows recent runs — nothing looks further back.
JOB_RUN_RETENTION_DAYS = 14

# Chance, per write, of also running the retention delete. Campaign dispatch
# alone writes every 30 seconds, so at 2% the sweep runs roughly hourly
# without needing a scheduled job of its own. Same shape as the prune in
# webhook_dedup.py.
_JOB_RUN_PRUNE_PROBABILITY = 0.02

# _record_job_run is called from every scheduler tick across five jobs —
# as often as every 30 seconds from campaign dispatch, so up to ~3,650
# times a day. A capture_exception on every failed write here (or every
# failed prune, gated at 2% of those same calls) could still mean dozens
# to low hundreds of events a day if the underlying cause is persistent —
# not a single-call loop like the others in this sweep, but a background
# job ticking over the LIFETIME of the process. This cools each distinct
# failure down to at most one Sentry event per hour, however often the
# scheduler itself ticks in that window.
_JOB_RUN_FAILURE_COOLDOWN_SECONDS = 3600
_last_reported = {"insert": None, "prune": None}


def _capture_with_cooldown(kind: str, e: Exception):
    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    last = _last_reported.get(kind)
    if last is None or (now - last) > timedelta(seconds=_JOB_RUN_FAILURE_COOLDOWN_SECONDS):
        sentry_sdk.capture_exception(e)
        _last_reported[kind] = now


def _maybe_prune_job_runs():
    """Deletes job_runs rows past the retention window.

    Nothing pruned this table. Campaign dispatch alone writes 2,880 rows a
    day and the five jobs together about 3,650 — roughly 1.3 million rows a
    year, kept for a tab that only ever shows the last few.
    """
    import random
    if random.random() >= _JOB_RUN_PRUNE_PROBABILITY:
        return
    try:
        from datetime import datetime, timezone, timedelta
        from clients import supabase
        cutoff = (datetime.now(timezone.utc) - timedelta(days=JOB_RUN_RETENTION_DAYS)).isoformat()
        supabase.table("job_runs").delete().lt("created_at", cutoff).execute()
    except Exception as e:
        # Silently losing this means job_runs quietly starts growing
        # unbounded again with nothing telling anyone the prune broke.
        _capture_with_cooldown("prune", e)


def _record_job_run(job_name: str, started_at, status: str, detail: dict = None):
    """Best-effort write to job_runs, powering the admin System Health tab's
    last-run/success view. Never allowed to break the job itself — a failed
    write here is swallowed, not raised."""
    try:
        from datetime import datetime, timezone
        from clients import supabase
        supabase.table("job_runs").insert({
            "job_name": job_name,
            "status": status,
            "started_at": started_at.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "detail": detail or {},
        }).execute()
    except Exception as e:
        # If writes here are broken, System Health silently goes blank for
        # every job at once — worth knowing, but this function is called on
        # every scheduler tick, so a persistent cause must not spend a
        # Sentry event per tick.
        _capture_with_cooldown("insert", e)
    _maybe_prune_job_runs()


def run_appointment_reminders():
    """Runs every hour — sends WhatsApp reminders for upcoming appointments."""
    from datetime import datetime, timezone
    started_at = datetime.now(timezone.utc)
    try:
        from appointments import send_reminders_job
        send_reminders_job()
        _record_job_run("appointment_reminders", started_at, "success")
    except Exception as e:
        sentry_sdk.capture_exception(e)
        print(f"Scheduler: reminder job error: {e}")
        _record_job_run("appointment_reminders", started_at, "failure", {"error": str(e)})


def run_service_reminders():
    """Runs every hour - Service, membership & AMC reminders (Reminders tab)."""
    from datetime import datetime, timezone
    started_at = datetime.now(timezone.utc)
    try:
        from reminders import run_service_reminders as job
        job()
        _record_job_run("service_reminders", started_at, "success")
    except Exception as e:
        sentry_sdk.capture_exception(e)
        print(f"Scheduler: service reminder job error: {e}")
        _record_job_run("service_reminders", started_at, "failure", {"error": str(e)})


def run_appointment_followups():
    """Runs every hour — the optional thank-you message after an appointment."""
    from datetime import datetime, timezone
    started_at = datetime.now(timezone.utc)
    try:
        from appointments import send_followups_job
        send_followups_job()
        _record_job_run("appointment_followups", started_at, "success")
    except Exception as e:
        sentry_sdk.capture_exception(e)
        print(f"Scheduler: follow-up job error: {e}")
        _record_job_run("appointment_followups", started_at, "failure", {"error": str(e)})


def run_scheduled_campaigns():
    """Runs every 30 seconds — sends any campaign whose scheduled time has arrived."""
    from datetime import datetime, timezone
    started_at = datetime.now(timezone.utc)
    try:
        from campaigns import dispatch_scheduled_campaigns
        dispatch_scheduled_campaigns()
        _record_job_run("scheduled_campaigns", started_at, "success")
    except Exception as e:
        sentry_sdk.capture_exception(e)
        print(f"Scheduler: campaign dispatch error: {e}")
        _record_job_run("scheduled_campaigns", started_at, "failure", {"error": str(e)})


def run_release_expired_holds():
    """Runs every 2 minutes — releases unpaid 'hold_to_confirm' appointment
    bookings whose hold window has expired, freeing the slot back up."""
    from datetime import datetime, timezone
    started_at = datetime.now(timezone.utc)
    try:
        from appointments import release_expired_holds
        release_expired_holds()
        from events import release_expired_registration_holds
        release_expired_registration_holds()
        _record_job_run("appointment_hold_release", started_at, "success")
    except Exception as e:
        sentry_sdk.capture_exception(e)
        print(f"Scheduler: hold-release job error: {e}")
        _record_job_run("appointment_hold_release", started_at, "failure", {"error": str(e)})


def run_shopify_reconciliation():
    """Runs every 6 hours — backstop for Shopify's product webhooks, which
    aren't 100% guaranteed to deliver (per Shopify's own docs). Webhooks are
    the fast primary path (see shopify_oauth.py); this just catches anything
    missed. One merchant's failure must never abort the loop for the rest."""
    from datetime import datetime, timezone
    started_at = datetime.now(timezone.utc)
    failed_count = 0
    total_count = 0
    try:
        from clients import supabase, qdrant, embeddings
        from config import QDRANT_COLLECTION
        from sources.shopify import sync_products

        integrations = supabase.table("shopify_integrations").select("project_id").execute()
        for integration in (integrations.data or []):
            project_id = integration["project_id"]
            total_count += 1
            try:
                source_res = supabase.table("data_sources").select("id").eq("project_id", project_id).eq("type", "shopify").maybe_single().execute()
                source_id = (source_res.data or {}).get("id") if source_res else None
                if source_id:
                    sync_products(project_id, source_id, qdrant, embeddings, QDRANT_COLLECTION)
            except Exception as e:
                # NOT captured per merchant — this loop runs once every 6
                # hours per Shopify-connected project, and a systemic cause
                # (a Shopify API version bump, a rate limit) fails every
                # merchant identically. Missed when this function was first
                # hardened: only the run-level status (below) was fixed to
                # stop reporting failure for one broken store, while this
                # per-iteration capture kept the same quota exposure the
                # rest of this sweep has been removing elsewhere. One
                # capture_message after the loop reports the count instead.
                failed_count += 1
                print(f"Scheduler: Shopify reconciliation error for project {project_id}: {e}")
        if failed_count:
            sentry_sdk.capture_message(
                f"run_shopify_reconciliation: {failed_count} of {total_count} project(s) failed in one run",
                level="warning",
            )
        # One merchant's broken integration is not this job failing — it did
        # its work and recorded the outcome. Reporting run-level failure for
        # that meant a single permanently-broken store painted System Health
        # red for ever, so a real failure of the job itself became invisible.
        _record_job_run("shopify_reconciliation", started_at, "success",
                         {"total": total_count, "failed": failed_count})
    except Exception as e:
        sentry_sdk.capture_exception(e)
        print(f"Scheduler: Shopify reconciliation job error: {e}")
        _record_job_run("shopify_reconciliation", started_at, "failure", {"error": str(e)})


def run_whatsapp_sync_monitor():
    """Runs every 30 minutes — surfaces WhatsApp Coexistence history syncs
    that have been stuck in 'pending'/'in_progress' for a while. Meta gives
    a hard 24-hour window to complete a sync or the client must be fully
    offboarded and redo signup — this is the manual-intervention buffer
    before that cliff, since there's no on-call/paging setup here, only
    the admin System Health tab this surfaces into."""
    from datetime import datetime, timezone, timedelta
    started_at = datetime.now(timezone.utc)
    try:
        from clients import supabase
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=12)).isoformat()
        stalled = supabase.table("whatsapp_integrations") \
            .select("project_id, history_sync_status, history_sync_requested_at") \
            .in_("history_sync_status", ["pending", "in_progress"]) \
            .lt("history_sync_requested_at", cutoff) \
            .execute()
        count = len(stalled.data or [])
        # Finding a stalled sync means the detector WORKED. Recording that as
        # a job failure made a healthy detector indistinguishable from a
        # broken one — the count is the signal, and the System Health tab
        # reads it from detail.
        _record_job_run("whatsapp_sync_monitor", started_at, "success",
                         {"stalled_count": count})
    except Exception as e:
        sentry_sdk.capture_exception(e)
        print(f"Scheduler: WhatsApp sync monitor error: {e}")
        _record_job_run("whatsapp_sync_monitor", started_at, "failure", {"error": str(e)})


def run_web_flow_prune():
    """Daily: drop finished website-flow sessions and analytics older than 90 days."""
    from web_flows.store import prune_expired
    prune_expired()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start scheduler on app startup
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        scheduler = BackgroundScheduler()
        scheduler.add_job(run_appointment_reminders, 'interval', hours=1, id='appointment_reminders')
        scheduler.add_job(run_appointment_followups, 'interval', hours=1, id='appointment_followups')
        scheduler.add_job(run_service_reminders, 'interval', hours=1, id='service_reminders')
        scheduler.add_job(run_scheduled_campaigns, 'interval', seconds=30, id='scheduled_campaigns')
        scheduler.add_job(run_shopify_reconciliation, 'interval', hours=6, id='shopify_reconciliation')
        scheduler.add_job(run_release_expired_holds, 'interval', minutes=2, id='appointment_hold_release')
        scheduler.add_job(run_whatsapp_sync_monitor, 'interval', minutes=30, id='whatsapp_sync_monitor')
        scheduler.add_job(run_web_flow_prune, 'interval', hours=24, id='web_flow_prune')
        scheduler.start()
        print("Schedulers started — appointment reminders hourly, campaign dispatch every 30s, Shopify reconciliation every 6h, appointment hold release every 2m, WhatsApp sync monitor every 30m")
    except Exception as e:
        sentry_sdk.capture_exception(e)
        print(f"Scheduler failed to start: {e}")
        # Otherwise every timed job is dead and the only trace is a line in a
        # log nobody is reading. System Health shows a row per job, so write
        # the failure against each one: the tab is where someone would look.
        from datetime import datetime, timezone
        _failed_at = datetime.now(timezone.utc)
        for _job in ("appointment_reminders", "scheduled_campaigns",
                     "shopify_reconciliation", "appointment_hold_release",
                     "whatsapp_sync_monitor"):
            _record_job_run(_job, _failed_at, "failure",
                            {"error": f"scheduler failed to start: {e}"})

    yield  # app runs here

    # Shutdown scheduler on app stop
    try:
        scheduler.shutdown()
    except Exception as e:
        # Fires at most once per process lifetime (on shutdown/redeploy),
        # so there is no quota concern here — captured for completeness.
        sentry_sdk.capture_exception(e)


# -------------------------------------------------
# APP
# -------------------------------------------------
app = FastAPI(lifespan=lifespan)

# Gzip for the widget scripts only (widget.js / widget-flows.js). API
# responses are left as they were.
from starlette.middleware.gzip import GZipMiddleware  # noqa: E402
app.mount("/static", GZipMiddleware(StaticFiles(directory="static"), minimum_size=1000), name="static")

# CORS is scoped by path rather than applied globally. The only routes ever
# called by real cross-origin browser JS are under /public/* (the embeddable
# chat widget, loaded on arbitrary merchant sites whose origin can't be
# known in advance — so that half stays a real wildcard). Every other route
# is only ever called server-to-server from the Next.js frontend's own API
# routes (not subject to browser CORS at all), so it gets a real allowlist
# instead of "*" — pure defense-in-depth, doesn't change any real traffic.
# allow_credentials is False on both: the backend never sets cookies (auth
# is Bearer-token only), so there's no session for CORS to guard,
# and dropping it avoids Starlette's spec-mandated origin-reflection that
# kicks in when "*" is combined with allow_credentials=True.
class PathScopedCORSMiddleware:
    def __init__(self, app):
        self.public = CORSMiddleware(
            app,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )
        self.restricted = CORSMiddleware(
            app,
            allow_origins=[FRONTEND_URL],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith("/public/"):
            await self.public(scope, receive, send)
        else:
            await self.restricted(scope, receive, send)


app.add_middleware(PathScopedCORSMiddleware)

# -------------------------------------------------
# ROUTERS
# -------------------------------------------------
app.include_router(usage_router)
app.include_router(chat_router)
app.include_router(ingest_router)
app.include_router(source_router)
app.include_router(leads_router)
app.include_router(telegram_router)
app.include_router(whatsapp_router)
app.include_router(billing_router)
# flows exposes no HTTP routes any more — its CRUD endpoints were an
# unused duplicate of the Next.js routes under src/app/api/flows/, with
# weaker authorization. The module is still imported by whatsapp.py for
# the WhatsApp flow runtime.
app.include_router(campaigns_router)
app.include_router(template_library_router)
app.include_router(wa_templates_router)
app.include_router(shop_router)
app.include_router(shop_store_router)
app.include_router(shop_offers_router)
app.include_router(shop_invoice_router)
app.include_router(appointments_router)
app.include_router(events_router)
app.include_router(reminders_router)
app.include_router(content_gaps_router)
app.include_router(auth_router)
app.include_router(shopify_router)
app.include_router(razorpay_oauth_router)
app.include_router(media_check_router)
app.include_router(web_flows_router)


# -------------------------------------------------
# HEALTH
# -------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


# Google Search Console ownership proof for ragby-backend.onrender.com. The
# Google Calendar OAuth redirect lives on this host, so it is an authorized
# domain that Google's app verification requires us to own. Keep it.
@app.get("/google96cfd1acb40914b3.html", include_in_schema=False)
def google_site_verification():
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse("google-site-verification: google96cfd1acb40914b3.html")

# Before the threadpool starts: cap glibc malloc arenas so worker threads
# don't each hoard freed memory (see memlog.py).
from memlog import mem_summary as _mem_summary, limit_malloc_arenas as _limit_malloc_arenas
_limit_malloc_arenas()
print(f"[mem] app loaded: {_mem_summary()}")
