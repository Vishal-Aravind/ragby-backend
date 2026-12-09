"""Service, membership & AMC reminders (the Reminders tab).

A merchant defines plans ("RO service every 90 days", "AMC 1 year, 2,500",
"Gym monthly, 1,500"), puts customers on them, and an hourly job sends
WhatsApp reminders before a service is due and before a plan ends. The
reminder buttons book a visit, mark the service done, pay the renewal (and
optionally switch to another pack), say "Not now" (one follow-up later), ask
for a call, or stop reminders - all inside the same WhatsApp chat. Early
each month the owner gets a phone alert with who has to pay.

Tables: service_plans, customer_plans, customer_plan_events
(supabase/migrations/20261204120000_service_reminders.sql,
20261206140000_reminder_packs_winback.sql).
"""
import time as time_module
from datetime import date, datetime, timedelta
from typing import List, Optional
from zoneinfo import ZoneInfo

import sentry_sdk
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

import phones
from auth import verify_token, require_project_access
from clients import supabase
from config import FRONTEND_URL, WHATSAPP_TOKEN
from ratelimit import is_rate_limited

router = APIRouter()

DEFAULT_TIMEZONE = "Asia/Kolkata"
SEND_FROM_HOUR = 9    # never message customers at night
SEND_UNTIL_HOUR = 20
MAX_PER_RUN = 500     # rows per page in the hourly job
MAX_PAGES = 40        # 20,000 rows: the Business plan's customer cap
MAX_IMPORT_ROWS = 2000

# Template names depend on the plan's "Not now" / "Stop" switches:
# template_library.reminder_template().

# Button payload prefixes. Every handler re-checks that the customer_plan
# belongs to the tapping phone and project, so a forged id does nothing.
P_BOOK, P_DONE, P_STOP, P_RENEW, P_CALL = "svc_book_", "svc_done_", "rem_stop_", "amc_renew_", "amc_call_"
P_LATER = "rem_later_"
P_PACK = "rem_pack_"   # rem_pack_<customer_plan_id>_<service_plan_id>, from the pack list
PAYLOAD_PREFIXES = (P_BOOK, P_DONE, P_STOP, P_RENEW, P_CALL, P_LATER, P_PACK)
MAX_SWITCH_PLANS = 9   # + the current plan = WhatsApp's 10-row list limit

DEFAULT_SERVICE_OFFSETS = [7, 1, -3]
DEFAULT_RENEWAL_OFFSETS = [30, 7, 1, -3]


# -------------------------------------------------
# Pure helpers (unit-tested in tests/test_reminders.py)
# -------------------------------------------------
def clean_offsets(raw, default: list) -> list:
    """Days before the date, largest first; negative = days overdue.
    At most 5, each within a year either way."""
    try:
        offs = sorted({int(o) for o in (raw or []) if -365 <= int(o) <= 365}, reverse=True)[:5]
    except (TypeError, ValueError):
        offs = []
    return offs or list(default)


def renewal_offsets_for(plan: dict) -> list:
    """A reminder "30 days before" a 1-month plan ends would fire the day
    the member joins, so offsets as long as the plan itself are dropped."""
    offs = clean_offsets(plan.get("renewal_offsets"), DEFAULT_RENEWAL_OFFSETS)
    length = plan.get("contract_days")
    return [o for o in offs if not length or o < length] or offs


def stage_due(offsets: list, days_until: int, stage: int) -> int:
    """How many reminders (largest offset first) should have gone out by
    now. Several falling due at once (customer added late) collapse into a
    single message. Returns `stage` unchanged when nothing new is due."""
    due = sum(1 for o in offsets if days_until <= o)
    return due if due > stage else stage


NOT_NOW_KEEP_LAST = 2


def stage_after_not_now(offsets: list, stage: int) -> int:
    """Skip every renewal reminder except the last NOT_NOW_KEEP_LAST: the
    customer said no, but still gets a final nudge near (and after) the end."""
    return max(stage, len(offsets) - NOT_NOW_KEEP_LAST)


def next_service_after(done_on: date, interval_days: Optional[int]) -> Optional[date]:
    return done_on + timedelta(days=interval_days) if interval_days else None


def extend_contract(end: Optional[date], today: date, contract_days: int) -> date:
    """A renewal paid early extends from the current end; one paid after
    expiry starts from today, so the customer never pays for lapsed days."""
    base = end if end and end > today else today
    return base + timedelta(days=contract_days)


def winback_due_date(today: date, contract_end: Optional[date], winback_days: Optional[int]) -> Optional[date]:
    """The follow-up after "Not now" goes out winback_days after the plan
    ends - never while the customer is still on a paid plan."""
    if not winback_days:
        return None
    base = contract_end if contract_end and contract_end > today else today
    return base + timedelta(days=winback_days)


def fmt_duration(days: Optional[int]) -> str:
    if not days:
        return ""
    for unit, size in (("year", 365), ("month", 30), ("week", 7)):
        if days % size == 0:
            n = days // size
            return f"{n} {unit}" + ("" if n == 1 else "s")
    return f"{days} days"


def renewable(plan: Optional[dict]) -> bool:
    return bool(plan and plan.get("is_active") and plan.get("contract_days")
                and float(plan.get("renewal_price") or 0) > 0)


def split_pack_payload(payload: str) -> tuple:
    """rem_pack_<customer_plan_id>_<service_plan_id> -> (cp_id, plan_id).
    UUIDs contain hyphens, never underscores."""
    cid, _, pid = payload[len(P_PACK):].partition("_")
    return cid[:64], pid[:64]


def in_send_window(now: datetime) -> bool:
    return SEND_FROM_HOUR <= now.hour < SEND_UNTIL_HOUR


def fmt_date(d) -> str:
    if isinstance(d, str):
        d = date.fromisoformat(d[:10])
    return d.strftime("%d %b %Y")


def fmt_money(amount) -> str:
    try:
        value = float(amount)
    except (TypeError, ValueError):
        return ""
    return f"₹{value:,.0f}" if value == int(value) else f"₹{value:,.2f}"


def _as_date(value) -> Optional[date]:
    if not value:
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _project_now(project_id: str) -> datetime:
    tz = DEFAULT_TIMEZONE
    try:
        res = supabase.table("appointment_settings").select("timezone") \
            .eq("project_id", project_id).maybe_single().execute()
        tz = ((res.data if res else None) or {}).get("timezone") or DEFAULT_TIMEZONE
        return datetime.now(ZoneInfo(tz)).replace(tzinfo=None)
    except Exception:
        return datetime.now(ZoneInfo(DEFAULT_TIMEZONE)).replace(tzinfo=None)


# -------------------------------------------------
# Data access
# -------------------------------------------------
def _log(customer_plan: dict, kind: str, detail: Optional[dict] = None) -> None:
    try:
        supabase.table("customer_plan_events").insert({
            "customer_plan_id": customer_plan["id"],
            "project_id": customer_plan["project_id"],
            "kind": kind,
            "detail": detail or {},
        }).execute()
    except Exception as e:
        sentry_sdk.capture_exception(e)


def _get_plan(plan_id: str) -> Optional[dict]:
    res = supabase.table("service_plans").select("*").eq("id", plan_id).maybe_single().execute()
    return res.data if res else None


def _get_customer(customer_id: str) -> Optional[dict]:
    res = supabase.table("customer_plans").select("*").eq("id", customer_id).maybe_single().execute()
    return res.data if res else None


def _wa_for(project_id: str) -> Optional[dict]:
    res = supabase.table("whatsapp_integrations").select("phone_number_id, access_token") \
        .eq("project_id", project_id).maybe_single().execute()
    data = res.data if res else None
    if not data or not data.get("phone_number_id"):
        return None
    return {"phone_number_id": data["phone_number_id"], "token": data.get("access_token") or WHATSAPP_TOKEN}


def _customer_limit(project_id: str) -> int:
    from usage import get_plan_limits
    return int(get_plan_limits(project_id).get("reminderCustomers") or 0)


def _count_customers(project_id: str) -> int:
    res = supabase.table("customer_plans").select("id", count="exact") \
        .eq("project_id", project_id).neq("status", "cancelled").limit(1).execute()
    return res.count or 0


def _initial_dates(plan: dict, start: date, last_service: Optional[date]) -> dict:
    interval = plan.get("service_interval_days")
    return {
        "next_service_date": (next_service_after(last_service or start, interval).isoformat()
                              if interval else None),
        "contract_end_date": ((start + timedelta(days=plan["contract_days"])).isoformat()
                              if plan.get("contract_days") else None),
    }


# -------------------------------------------------
# Sending
# -------------------------------------------------
def _label(customer: dict, plan: dict) -> str:
    return (customer.get("item_note") or plan.get("name") or "service").strip()[:60]


_PREFIX_FOR = {"book": P_BOOK, "done": P_DONE, "stop": P_STOP, "renew": P_RENEW, "later": P_LATER, "call": P_CALL}


_SETTINGS_TTL = 60
_settings_cache: dict = {}


def reminder_settings(project_id: str) -> dict:
    """The business-wide reminder buttons ("Not now", "Stop") and the reply
    to "Not now" (projects.reminders_*). Cached briefly: the hourly job asks
    once per customer."""
    hit = _settings_cache.get(project_id)
    if hit and time_module.time() - hit[0] < _SETTINGS_TTL:
        return hit[1]
    res = supabase.table("projects").select("reminders_not_now, reminders_stop, reminders_sorry_message") \
        .eq("id", project_id).maybe_single().execute()
    data = (res.data if res else None) or {}
    settings = {"not_now": bool(data.get("reminders_not_now")), "stop": bool(data.get("reminders_stop")),
                "sorry_message": data.get("reminders_sorry_message") or ""}
    _settings_cache[project_id] = (time_module.time(), settings)
    return settings


def _send_reminder(kind: str, customer: dict, plan: dict, wa: dict, params: list, fallback_text: str) -> None:
    """Template with the buttons the business switched on ("Not now", "Stop");
    without an approved template, the same buttons as an interactive message,
    which only arrives inside WhatsApp's 24-hour window."""
    from appointments import _send_appt_template
    from template_library import reminder_template, REMINDER_BUTTON_LABELS
    from whatsapp import send_whatsapp_buttons
    settings = reminder_settings(customer["project_id"])
    name, keys = reminder_template(kind, settings["not_now"], settings["stop"])
    cid = customer["id"]
    if _send_appt_template(name, customer["customer_phone"], params, wa["phone_number_id"], wa["token"],
                           button_payloads=[_PREFIX_FOR[k] + cid for k in keys]):
        return
    if len(keys) > 3:   # interactive messages allow 3 buttons; replying reaches the team anyway
        keys = [k for k in keys if k != "call"]
    send_whatsapp_buttons(
        customer["customer_phone"], fallback_text,
        [{"id": _PREFIX_FOR[k] + cid,
          "title": "Stop messages" if (kind == "comeback" and k == "stop") else REMINDER_BUTTON_LABELS[k]}
         for k in keys],
        wa["phone_number_id"], wa["token"],
    )


def _first_name(customer: dict) -> str:
    return (customer.get("customer_name") or "there").strip() or "there"


def _send_service_reminder(customer: dict, plan: dict, wa: dict) -> None:
    name, label, due = _first_name(customer), _label(customer, plan), fmt_date(customer["next_service_date"])
    _send_reminder("service", customer, plan, wa, [name, label, due],
                   f"Hi {name}! Your {label} service is due on {due}. Tap below to book a visit.")


def _send_renewal_reminder(customer: dict, plan: dict, wa: dict) -> None:
    name, label = _first_name(customer), _label(customer, plan)
    end = fmt_date(customer["contract_end_date"])
    price = fmt_money(plan.get("renewal_price")) or "the renewal amount"
    _send_reminder("renewal", customer, plan, wa, [name, label, end, price],
                   f"Hi {name}! Your {label} plan ends on {end}. Renew for {price} to continue.")


def _send_winback(customer: dict, plan: dict, wa: dict) -> None:
    name, label = _first_name(customer), _label(customer, plan)
    price = fmt_money(plan.get("renewal_price")) or "the usual price"
    _send_reminder("comeback", customer, plan, wa, [name, label, price],
                   f"Hi {name}! We'd love to have you back. Restart your {label} plan for {price} anytime - tap below.")


def month_bounds(today: date) -> tuple:
    start = today.replace(day=1)
    nxt = (start + timedelta(days=32)).replace(day=1)
    return start, nxt - timedelta(days=1)


def _month_due(project_id: str, today: date) -> tuple:
    """Customers whose plan ends this calendar month and haven't renewed
    (a renewal moves the end date out of the month), and the amount due."""
    start, end = month_bounds(today)
    rows = supabase.table("customer_plans").select("*").eq("project_id", project_id) \
        .neq("status", "cancelled").gte("contract_end_date", start.isoformat()) \
        .lte("contract_end_date", end.isoformat()).order("contract_end_date").limit(5000).execute().data or []
    prices = {p["id"]: float(p.get("renewal_price") or 0) for p in
              (supabase.table("service_plans").select("id, renewal_price")
               .eq("project_id", project_id).execute().data or [])}
    return rows, round(sum(prices.get(r["plan_id"], 0) for r in rows), 2)


def _send_monthly_digest(project_id: str, today: date) -> None:
    month = today.strftime("%Y-%m")
    # Claim the month first so overlapping runs alert once.
    claim = supabase.table("projects").update({"reminder_digest_month": month}).eq("id", project_id) \
        .or_(f"reminder_digest_month.is.null,reminder_digest_month.neq.{month}").execute()
    if not claim.data:
        return
    rows, amount = _month_due(project_id, today)
    if not rows:
        return
    from push import notify
    n = len(rows)
    notify(project_id, "reminders", f"💰 {n} renewal{'' if n == 1 else 's'} due this month",
           (f"{fmt_money(amount)} to collect. " if amount else "") + "Tap to see who has to pay.",
           path=f"/dashboard/{project_id}/reminders?view=month", tag=f"digest-{month}")


def run_service_reminders() -> None:
    """Hourly (main.py scheduler). Claims each reminder with a conditional
    update BEFORE sending, so overlapping runs (Render's zero-downtime
    deploys overlap two instances) can't send - and bill - twice; same
    pattern as appointments.send_reminders_job."""
    sent = failed = 0
    try:
        today = datetime.now(ZoneInfo(DEFAULT_TIMEZONE)).date()
        horizon = (today + timedelta(days=366)).isoformat()
        # Paged by id rather than one capped page: rows that are never due
        # would otherwise fill the first page every run and starve the rest.
        rows = []
        for page in range(MAX_PAGES):
            chunk = supabase.table("customer_plans").select("*") \
                .eq("status", "active").eq("opted_out", False) \
                .or_(f"next_service_date.lte.{horizon},contract_end_date.lte.{horizon}") \
                .order("id").range(page * MAX_PER_RUN, (page + 1) * MAX_PER_RUN - 1).execute().data or []
            rows.extend(chunk)
            if len(chunk) < MAX_PER_RUN:
                break

        plans, wa_cache, now_cache = {}, {}, {}
        for c in rows:
            try:
                pid = c["project_id"]
                if c["plan_id"] not in plans:
                    plans[c["plan_id"]] = _get_plan(c["plan_id"])
                plan = plans[c["plan_id"]]
                if not plan or not plan.get("is_active"):
                    continue
                if pid not in now_cache:
                    now_cache[pid] = _project_now(pid)
                now = now_cache[pid]
                if not in_send_window(now):
                    continue
                local_today = now.date()

                if pid not in wa_cache:
                    wa_cache[pid] = _wa_for(pid)
                wa = wa_cache[pid]

                # --- service due ---
                nsd = _as_date(c.get("next_service_date"))
                if nsd and wa:
                    offs = clean_offsets(plan.get("service_offsets"), DEFAULT_SERVICE_OFFSETS)
                    stage = c.get("service_stage") or 0
                    new = stage_due(offs, (nsd - local_today).days, stage)
                    if new > stage:
                        claim = supabase.table("customer_plans").update({"service_stage": new}) \
                            .eq("id", c["id"]).eq("service_stage", stage).execute()
                        if claim.data:
                            _send_service_reminder(c, plan, wa)
                            _log(c, "reminder_sent", {"type": "service", "stage": new, "due": nsd.isoformat()})
                            sent += 1

                # --- contract renewal ---
                ced = _as_date(c.get("contract_end_date"))
                if ced:
                    offs = renewal_offsets_for(plan)
                    stage = c.get("renewal_stage") or 0
                    days_until = (ced - local_today).days
                    new = stage_due(offs, days_until, stage)
                    if new > stage and wa:
                        claim = supabase.table("customer_plans").update({"renewal_stage": new}) \
                            .eq("id", c["id"]).eq("renewal_stage", stage).execute()
                        if claim.data:
                            _send_renewal_reminder(c, plan, wa)
                            _log(c, "reminder_sent", {"type": "renewal", "stage": new, "end": ced.isoformat()})
                            sent += 1
                            stage = new
                    # Every nudge used up and the end date passed: lapsed.
                    if days_until < 0 and stage >= len(offs):
                        update = {"status": "expired"}
                        # Customers who simply never answered ("ghosts") get
                        # the same one follow-up as "Not now", unless one is
                        # already planned. Stop (opted_out) is never in here.
                        if not c.get("winback_due") and not c.get("winback_sent_at"):
                            due = winback_due_date(local_today, ced, plan.get("winback_days"))
                            if due:
                                update["winback_due"] = due.isoformat()
                        expired = supabase.table("customer_plans").update(update) \
                            .eq("id", c["id"]).eq("status", "active").execute()
                        if expired.data:
                            _log(c, "expired", {"end": ced.isoformat(), "follow_up_on": update.get("winback_due")})
            except Exception as e:
                print(f"Service reminder error for {c.get('id')}: {e}")
                failed += 1

        # --- the one follow-up after "Not now" ---
        winbacks = supabase.table("customer_plans").select("*") \
            .lte("winback_due", (today + timedelta(days=1)).isoformat()) \
            .is_("winback_sent_at", "null").eq("opted_out", False).neq("status", "cancelled") \
            .order("winback_due").limit(MAX_PER_RUN).execute().data or []
        for c in winbacks:
            try:
                pid = c["project_id"]
                if pid not in now_cache:
                    now_cache[pid] = _project_now(pid)
                now = now_cache[pid]
                if not in_send_window(now) or _as_date(c["winback_due"]) > now.date():
                    continue
                if pid not in wa_cache:
                    wa_cache[pid] = _wa_for(pid)
                if c["plan_id"] not in plans:
                    plans[c["plan_id"]] = _get_plan(c["plan_id"])
                plan = plans[c["plan_id"]]
                if not wa_cache[pid] or not plan:
                    continue
                claim = supabase.table("customer_plans").update({"winback_sent_at": datetime.utcnow().isoformat()}) \
                    .eq("id", c["id"]).is_("winback_sent_at", "null").execute()
                if claim.data:
                    _send_winback(c, plan, wa_cache[pid])
                    _log(c, "winback_sent")
                    sent += 1
            except Exception as e:
                print(f"Win-back error for {c.get('id')}: {e}")
                failed += 1

        # --- owner: who has to pay this month (first days of the month) ---
        for pid in {c["project_id"] for c in rows}:
            try:
                now = now_cache.get(pid) or _project_now(pid)
                if now.day <= 3 and in_send_window(now):
                    _send_monthly_digest(pid, now.date())
            except Exception as e:
                print(f"Monthly digest error for {pid}: {e}")
                failed += 1

        if failed:
            sentry_sdk.capture_message(f"run_service_reminders: {failed} of {sent + failed} failed in one run",
                                       level="warning")
        print(f"Service reminders done - sent: {sent}, failed: {failed}")
    except Exception as e:
        sentry_sdk.capture_exception(e)
        print(f"Service reminders fatal error: {e}")


# -------------------------------------------------
# Customer taps a reminder button (whatsapp.py routes here)
# -------------------------------------------------
def is_reminder_payload(payload: str) -> bool:
    return bool(payload) and payload.startswith(PAYLOAD_PREFIXES)


def _handoff(customer: dict, phone: str, project_id: str, phone_number_id: str, token: str,
             chat_id: Optional[str], reason: str, text: str) -> None:
    """Pause the bot for this chat so it shows under Conversations > Needs
    reply, and tell the customer someone will get back to them."""
    from flows import upsert_session, send_handoff_message
    upsert_session(project_id, phone, {"mode": "human"})
    send_handoff_message(phone, text, phone_number_id, token, project_id=project_id)
    if chat_id:
        from chat import save_message
        save_message(chat_id, "assistant", text)
    _log(customer, "handoff", {"reason": reason})


def renewal_options(plan: dict) -> list:
    """Packs the customer may renew into: their own plan first, then the
    plans the merchant allowed switching to. Only renewable ones (active,
    with a length and a price) - anything else can't produce a payment link."""
    if not plan:
        return []
    options = [plan] if renewable(plan) else []
    ids = [i for i in (plan.get("switch_plan_ids") or []) if i != plan.get("id")][:MAX_SWITCH_PLANS]
    if ids:
        others = supabase.table("service_plans").select("*").in_("id", ids) \
            .eq("project_id", plan["project_id"]).execute().data or []
        by_id = {p["id"]: p for p in others}
        options += [by_id[i] for i in ids if renewable(by_id.get(i))]
    return options


def _decline(customer: dict, plan: dict, phone: str, phone_number_id: str, token: str) -> None:
    """"Not now": a kind reply, the reminders in between skipped (the last
    two - e.g. the day before and after the end - still go out), and one
    follow-up later if the plan has one. Unlike Stop, the customer can still
    hear from the business."""
    from whatsapp import send_whatsapp_message
    today = _project_now(customer["project_id"]).date()
    due = winback_due_date(today, _as_date(customer.get("contract_end_date")), plan.get("winback_days"))
    offs = renewal_offsets_for(plan)
    supabase.table("customer_plans").update({
        "declined_at": datetime.utcnow().isoformat(),
        "renewal_stage": stage_after_not_now(offs, customer.get("renewal_stage") or 0),
        "winback_due": due.isoformat() if due else None,
        "winback_sent_at": None,
        "updated_at": datetime.utcnow().isoformat(),
    }).eq("id", customer["id"]).execute()
    _log(customer, "declined", {"follow_up_on": due.isoformat() if due else None})
    name = (customer.get("customer_name") or "").strip()
    text = reminder_settings(customer["project_id"])["sorry_message"].strip() or (
        f"No problem{', ' + name if name else ''}! We'll miss you 🙏 "
        "Whenever you're ready, just message us here.")
    send_whatsapp_message(phone, text[:1000], phone_number_id, token)


def handle_tap(payload: str, phone: str, project_id: str, phone_number_id: str, token: str,
               chat_id: Optional[str] = None) -> None:
    from whatsapp import send_whatsapp_message, send_whatsapp_cta_url

    prefix = next(p for p in PAYLOAD_PREFIXES if payload.startswith(p))
    picked_plan_id = None
    if prefix == P_PACK:
        cid, picked_plan_id = split_pack_payload(payload)
    else:
        cid = payload[len(prefix):][:64]
    customer = _get_customer(cid)
    # Same rule as cancel_appt_: the tapping phone must own this row.
    if not customer or customer["project_id"] != project_id or customer["customer_phone"] != phone:
        send_whatsapp_message(phone, "Sorry, that reminder is no longer valid.", phone_number_id, token)
        return
    plan = _get_plan(customer["plan_id"]) or {}
    if chat_id:
        from chat import save_message
        save_message(chat_id, "user", f"[tapped: {prefix.rstrip('_')}]")

    if prefix == P_STOP:
        supabase.table("customer_plans").update({"opted_out": True}).eq("id", customer["id"]).execute()
        _log(customer, "opted_out")
        send_whatsapp_message(phone, "Done - we won't send you these reminders any more.", phone_number_id, token)
        return

    if prefix == P_DONE:
        nxt = mark_service_done(customer, plan, source="customer")
        msg = "Thanks for letting us know! ✅"
        if nxt:
            msg += f"\nYour next service is due on {fmt_date(nxt)}."
        send_whatsapp_message(phone, msg, phone_number_id, token)
        return

    if prefix == P_BOOK:
        service_id = plan.get("appointment_service_id")
        if service_id:
            url = f"{FRONTEND_URL}/book/{project_id}?phone={phone}&service={service_id}"
            send_whatsapp_cta_url(phone, "Tap below to pick a date and time for your service visit \U0001f4c5",
                                  "Book visit", url, phone_number_id, token)
            _log(customer, "book_link_sent")
            return
        _handoff(customer, phone, project_id, phone_number_id, token, chat_id, "book",
                 "Thanks! Our team will message you shortly to fix a time for your service visit.")
        return

    if prefix == P_LATER:
        _decline(customer, plan, phone, phone_number_id, token)
        return

    if prefix in (P_RENEW, P_PACK):
        options = renewal_options(plan)
        if prefix == P_PACK:
            chosen = next((p for p in options if p["id"] == picked_plan_id), None)
        elif len(options) > 1:
            from whatsapp import send_whatsapp_list
            send_whatsapp_list(
                phone, "Which plan would you like? 👇", "Choose plan",
                [{"rows": [{"id": f"{P_PACK}{customer['id']}_{p['id']}", "title": p["name"][:24],
                            "description": f"{fmt_money(p['renewal_price'])} · {fmt_duration(p['contract_days'])}"
                                           + (" (current)" if p["id"] == plan.get("id") else "")}
                           for p in options]}],
                phone_number_id, token,
            )
            _log(customer, "packs_offered", {"count": len(options)})
            return
        else:
            chosen = options[0] if options else None
        link = create_renewal_link(customer, chosen) if chosen else None
        if link:
            switching = chosen["id"] != plan.get("id")
            what = chosen["name"] if switching else f"{_label(customer, plan)} plan"
            send_whatsapp_cta_url(phone, f"{'Switch to' if switching else 'Renew your'} {what} for "
                                         f"{fmt_money(chosen.get('renewal_price'))}"
                                         f" ({fmt_duration(chosen.get('contract_days'))}). Tap below to pay securely.",
                                  "Pay now", link, phone_number_id, token)
            return
        _handoff(customer, phone, project_id, phone_number_id, token, chat_id, "renew",
                 "Thanks! Our team will message you shortly to complete your renewal.")
        return

    if prefix == P_CALL:
        _handoff(customer, phone, project_id, phone_number_id, token, chat_id, "call",
                 "Sure! Our team will contact you shortly.")


# -------------------------------------------------
# Service done / renewal payment
# -------------------------------------------------
def mark_service_done(customer: dict, plan: dict, source: str = "merchant",
                      done_on: Optional[date] = None) -> Optional[date]:
    done_on = done_on or _project_now(customer["project_id"]).date()
    nxt = next_service_after(done_on, plan.get("service_interval_days"))
    supabase.table("customer_plans").update({
        "last_service_date": done_on.isoformat(),
        "next_service_date": nxt.isoformat() if nxt else None,
        "service_stage": 0,
        "updated_at": datetime.utcnow().isoformat(),
    }).eq("id", customer["id"]).execute()
    _log(customer, "service_done", {"on": done_on.isoformat(), "by": source})
    return nxt


def create_renewal_link(customer: dict, plan: dict) -> Optional[str]:
    """Razorpay Payment Link on the merchant's connected account (OAuth),
    same shape as appointments.generate_appointment_payment_link. None when
    there's no price, no contract length, or Razorpay isn't connected."""
    from razorpay_oauth import _razorpay_api_request
    price = plan.get("renewal_price") or 0
    if price <= 0 or not plan.get("contract_days"):
        return None
    switching = plan.get("id") != customer.get("plan_id")
    payload = {
        "amount": int(round(float(price) * 100)),
        "currency": "INR",
        "description": f"{plan.get('name') if switching else _label(customer, plan)} renewal"[:200],
        "customer": {"contact": f"+{customer['customer_phone']}"},
        "notify": {"sms": False, "email": False},
        "reminder_enable": False,
        "expire_by": int(time_module.time()) + 7 * 24 * 3600,
    }
    try:
        res = _razorpay_api_request("POST", "/payment_links", customer["project_id"], json=payload)
    except ValueError:
        return None
    except Exception as e:
        sentry_sdk.capture_exception(e)
        return None
    if res.status_code >= 300:
        sentry_sdk.capture_message(f"Renewal payment_link.create failed ({res.status_code}) "
                                   f"for customer_plan {customer['id']}: {res.text[:300]}")
        return None
    link = res.json()
    supabase.table("customer_plans").update({
        "renewal_payment_id": link["id"], "renewal_payment_status": "link_sent",
        "renewal_plan_id": plan.get("id"),
    }).eq("id", customer["id"]).execute()
    _log(customer, "renewal_link_sent", {"amount": float(price), "plan": plan.get("name")})
    return link["short_url"]


def handle_renewal_paid(customer: dict, paid_paise: int) -> None:
    """Called from shop.razorpay_webhook after the signature and dedup checks."""
    from whatsapp import send_whatsapp_message
    plan = _get_plan(customer["plan_id"]) or {}
    # The link may be for a different pack the customer picked (Monthly ->
    # 6 months): they move onto it and the next reminder follows its length.
    picked = customer.get("renewal_plan_id")
    if picked and picked != customer["plan_id"]:
        new_plan = _get_plan(picked)
        if new_plan and new_plan["project_id"] == customer["project_id"]:
            plan = new_plan
    switched = plan.get("id") and plan["id"] != customer["plan_id"]
    today = _project_now(customer["project_id"]).date()
    new_end = extend_contract(_as_date(customer.get("contract_end_date")), today,
                              plan.get("contract_days") or 365)
    update = {
        "contract_end_date": new_end.isoformat(),
        "renewal_stage": 0,
        "status": "active",
        "renewal_payment_status": "paid",
        "renewal_plan_id": None,
        "declined_at": None,
        "winback_due": None,
        "winback_sent_at": None,
        "updated_at": datetime.utcnow().isoformat(),
    }
    if switched:
        update["plan_id"] = plan["id"]
    supabase.table("customer_plans").update(update).eq("id", customer["id"]).execute()
    _log(customer, "renewed", {"amount": round(paid_paise / 100, 2), "until": new_end.isoformat(),
                               **({"plan": plan.get("name")} if switched else {})})
    label = plan.get("name") if switched else _label(customer, plan)
    wa = _wa_for(customer["project_id"])
    if wa:
        try:
            send_whatsapp_message(customer["customer_phone"],
                                  f"Payment received ✅ Your {label} plan is active "
                                  f"till {fmt_date(new_end)}. Thank you!",
                                  wa["phone_number_id"], wa["token"])
        except Exception as e:
            sentry_sdk.capture_exception(e)


def note_appointment_booked(project_id: str, phone: str, service_id: Optional[str]) -> None:
    """A customer booked the service their plan links to: stop the due
    reminders for this cycle. Best-effort; never blocks a booking."""
    if not service_id or not phone:
        return
    try:
        plans = supabase.table("service_plans").select("id, service_offsets") \
            .eq("project_id", project_id).eq("appointment_service_id", service_id).execute().data or []
        if not plans:
            return
        soon = (datetime.now(ZoneInfo(DEFAULT_TIMEZONE)).date() + timedelta(days=30)).isoformat()
        offs_by_plan = {p["id"]: clean_offsets(p.get("service_offsets"), DEFAULT_SERVICE_OFFSETS) for p in plans}
        rows = supabase.table("customer_plans").select("*") \
            .eq("project_id", project_id).eq("customer_phone", phone).eq("status", "active") \
            .in_("plan_id", list(offs_by_plan)).lte("next_service_date", soon).execute().data or []
        for c in rows:
            supabase.table("customer_plans").update({"service_stage": len(offs_by_plan[c["plan_id"]])}) \
                .eq("id", c["id"]).execute()
            _log(c, "booked", {"service_id": service_id})
    except Exception as e:
        sentry_sdk.capture_exception(e)


# -------------------------------------------------
# Merchant API (dashboard)
# -------------------------------------------------
class PlanIn(BaseModel):
    project_id: str = Field(max_length=64)
    name: str = Field(min_length=1, max_length=80)
    service_interval_days: Optional[int] = Field(default=None, ge=1, le=3650)
    contract_days: Optional[int] = Field(default=None, ge=1, le=3650)
    renewal_price: Optional[float] = Field(default=None, ge=0, le=10_000_000)
    appointment_service_id: Optional[str] = Field(default=None, max_length=64)
    service_offsets: Optional[List[int]] = None
    renewal_offsets: Optional[List[int]] = None
    switch_plan_ids: List[str] = Field(default_factory=list, max_length=MAX_SWITCH_PLANS)
    winback_days: Optional[int] = Field(default=None, ge=1, le=730)
    is_active: bool = True


class SettingsIn(BaseModel):
    project_id: str = Field(max_length=64)
    not_now: bool = False
    stop: bool = False
    sorry_message: Optional[str] = Field(default=None, max_length=500)


class CustomerIn(BaseModel):
    project_id: str = Field(max_length=64)
    plan_id: str = Field(max_length=64)
    customer_name: str = Field(default="", max_length=120)
    customer_phone: str = Field(min_length=4, max_length=32)
    item_note: Optional[str] = Field(default=None, max_length=120)
    start_date: Optional[str] = Field(default=None, max_length=10)
    last_service_date: Optional[str] = Field(default=None, max_length=10)
    next_service_date: Optional[str] = Field(default=None, max_length=10)
    contract_end_date: Optional[str] = Field(default=None, max_length=10)
    notes: Optional[str] = Field(default=None, max_length=1000)


class ImportIn(BaseModel):
    project_id: str = Field(max_length=64)
    plan_id: str = Field(max_length=64)
    rows: list


class ProjectBody(BaseModel):
    project_id: str = Field(max_length=64)


def _parse_date(value, field: str) -> Optional[date]:
    if value in (None, ""):
        return None
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError:
        raise HTTPException(status_code=400, detail=f"{field} must be a date like 2026-12-31.")


def _plan_payload(body: PlanIn, plan_id: Optional[str] = None) -> dict:
    if not body.service_interval_days and not body.contract_days:
        raise HTTPException(status_code=400, detail="Set a service interval, a plan length, or both.")
    switch_ids = list(dict.fromkeys(i for i in body.switch_plan_ids if i and i != plan_id))
    if switch_ids:
        found = supabase.table("service_plans").select("id").eq("project_id", body.project_id) \
            .in_("id", switch_ids).execute().data or []
        if len(found) != len(switch_ids):
            raise HTTPException(status_code=400, detail="One of the plans to switch to isn't in this project.")
    if body.appointment_service_id:
        svc = supabase.table("appointment_services").select("project_id") \
            .eq("id", body.appointment_service_id).maybe_single().execute()
        if not svc or not svc.data or svc.data["project_id"] != body.project_id:
            raise HTTPException(status_code=400, detail="That booking service isn't in this project.")
    return {
        "project_id": body.project_id,
        "name": body.name.strip(),
        "service_interval_days": body.service_interval_days,
        "contract_days": body.contract_days,
        "renewal_price": body.renewal_price,
        "appointment_service_id": body.appointment_service_id or None,
        "service_offsets": clean_offsets(body.service_offsets, DEFAULT_SERVICE_OFFSETS),
        "renewal_offsets": clean_offsets(body.renewal_offsets, DEFAULT_RENEWAL_OFFSETS),
        "switch_plan_ids": switch_ids if body.contract_days else [],
        "winback_days": body.winback_days if body.contract_days else None,
        "is_active": body.is_active,
    }


def _plan_for_project(plan_id: str, project_id: str) -> dict:
    plan = _get_plan(plan_id)
    if not plan or plan["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="Plan not found")
    return plan


def _customer_for_user(user_id: str, customer_id: str) -> dict:
    c = _get_customer(customer_id)
    if not c:
        raise HTTPException(status_code=404, detail="Customer not found")
    require_project_access(user_id, c["project_id"], tab="reminders")
    return c


@router.get("/reminders/settings")
def get_settings(project_id: str, user=Depends(verify_token)):
    require_project_access(user.id, project_id, tab="reminders")
    _settings_cache.pop(project_id, None)
    return reminder_settings(project_id)


@router.put("/reminders/settings")
def put_settings(body: SettingsIn, user=Depends(verify_token)):
    require_project_access(user.id, body.project_id, tab="reminders", min_role="admin")
    supabase.table("projects").update({
        "reminders_not_now": body.not_now,
        "reminders_stop": body.stop,
        "reminders_sorry_message": (body.sorry_message or "").strip() or None,
    }).eq("id", body.project_id).execute()
    _settings_cache.pop(body.project_id, None)
    return reminder_settings(body.project_id)


@router.get("/reminders/plans")
def list_plans(project_id: str, user=Depends(verify_token)):
    require_project_access(user.id, project_id, tab="reminders")
    return supabase.table("service_plans").select("*").eq("project_id", project_id) \
        .order("created_at").execute().data or []


@router.post("/reminders/plans")
def create_plan(body: PlanIn, user=Depends(verify_token)):
    require_project_access(user.id, body.project_id, tab="reminders", min_role="admin")
    res = supabase.table("service_plans").insert(_plan_payload(body)).execute()
    return res.data[0]


@router.put("/reminders/plans/{plan_id}")
def update_plan(plan_id: str, body: PlanIn, user=Depends(verify_token)):
    require_project_access(user.id, body.project_id, tab="reminders", min_role="admin")
    _plan_for_project(plan_id, body.project_id)
    res = supabase.table("service_plans").update(_plan_payload(body, plan_id)).eq("id", plan_id).execute()
    return res.data[0] if res.data else {}


@router.delete("/reminders/plans/{plan_id}")
def delete_plan(plan_id: str, project_id: str, user=Depends(verify_token)):
    require_project_access(user.id, project_id, tab="reminders", min_role="admin")
    _plan_for_project(plan_id, project_id)
    used = supabase.table("customer_plans").select("id", count="exact").eq("plan_id", plan_id).limit(1).execute()
    if used.count:
        # Deleting would cascade away every customer's history.
        supabase.table("service_plans").update({"is_active": False}).eq("id", plan_id).execute()
        return {"status": "deactivated"}
    supabase.table("service_plans").delete().eq("id", plan_id).execute()
    return {"status": "deleted"}


@router.get("/reminders/customers")
def list_customers(project_id: str, view: str = "all", user=Depends(verify_token)):
    require_project_access(user.id, project_id, tab="reminders")
    today = _project_now(project_id).date()
    if view == "month":
        return _month_due(project_id, today)[0]
    q = supabase.table("customer_plans").select("*").eq("project_id", project_id)
    if view == "due":
        q = q.eq("status", "active").gte("next_service_date", today.isoformat()) \
             .lte("next_service_date", (today + timedelta(days=7)).isoformat())
    elif view == "overdue":
        q = q.eq("status", "active").lt("next_service_date", today.isoformat())
    elif view == "renewals":
        q = q.neq("status", "cancelled").lte("contract_end_date", (today + timedelta(days=30)).isoformat())
    rows = q.order("created_at", desc=True).limit(2000).execute().data or []
    return rows


def _insert_customer(plan: dict, project_id: str, name: str, phone: str, item: Optional[str],
                     start: Optional[date], last: Optional[date], nxt: Optional[date],
                     end: Optional[date], notes: Optional[str] = None) -> dict:
    start = start or _project_now(project_id).date()
    row = {
        "project_id": project_id, "plan_id": plan["id"],
        "customer_name": (name or "").strip()[:120], "customer_phone": phone,
        "item_note": (item or "").strip()[:120] or None,
        "start_date": start.isoformat(),
        "last_service_date": last.isoformat() if last else None,
        "notes": notes,
        **_initial_dates(plan, start, last),
    }
    if nxt:
        row["next_service_date"] = nxt.isoformat()
    if end:
        row["contract_end_date"] = end.isoformat()
    return row


@router.post("/reminders/customers")
def create_customer(body: CustomerIn, user=Depends(verify_token)):
    require_project_access(user.id, body.project_id, tab="reminders")
    plan = _plan_for_project(body.plan_id, body.project_id)
    if _count_customers(body.project_id) >= _customer_limit(body.project_id):
        raise HTTPException(status_code=403, detail="You've reached your plan's limit for reminder customers. Upgrade to add more.")
    region = phones.default_region_for_project(body.project_id)
    phone, reason = phones.normalize(body.customer_phone, region)
    if not phone:
        raise HTTPException(status_code=400, detail=f"Phone number: {reason}")
    row = _insert_customer(
        plan, body.project_id, body.customer_name, phone, body.item_note,
        _parse_date(body.start_date, "Start date"), _parse_date(body.last_service_date, "Last service date"),
        _parse_date(body.next_service_date, "Next service date"),
        _parse_date(body.contract_end_date, "Plan end date"), body.notes,
    )
    res = supabase.table("customer_plans").insert(row).execute()
    return res.data[0]


@router.put("/reminders/customers/{customer_id}")
def update_customer(customer_id: str, body: CustomerIn, user=Depends(verify_token)):
    c = _customer_for_user(user.id, customer_id)
    if c["project_id"] != body.project_id:
        raise HTTPException(status_code=404, detail="Customer not found")
    _plan_for_project(body.plan_id, body.project_id)
    phone, reason = phones.normalize(body.customer_phone, phones.default_region_for_project(body.project_id))
    if not phone:
        raise HTTPException(status_code=400, detail=f"Phone number: {reason}")
    update = {
        "plan_id": body.plan_id,
        "customer_name": body.customer_name.strip(),
        "customer_phone": phone,
        "item_note": (body.item_note or "").strip() or None,
        "notes": body.notes,
        "updated_at": datetime.utcnow().isoformat(),
    }
    for field, label in (("start_date", "Start date"), ("last_service_date", "Last service date")):
        d = _parse_date(getattr(body, field), label)
        if d:
            update[field] = d.isoformat()
    nxt = _parse_date(body.next_service_date, "Next service date")
    if nxt and nxt.isoformat() != (c.get("next_service_date") or "")[:10]:
        update.update({"next_service_date": nxt.isoformat(), "service_stage": 0})
    end = _parse_date(body.contract_end_date, "Plan end date")
    if end and end.isoformat() != (c.get("contract_end_date") or "")[:10]:
        update.update({"contract_end_date": end.isoformat(), "renewal_stage": 0, "status": "active",
                       "declined_at": None, "winback_due": None, "winback_sent_at": None})
    res = supabase.table("customer_plans").update(update).eq("id", customer_id).execute()
    return res.data[0] if res.data else {}


@router.delete("/reminders/customers/{customer_id}")
def delete_customer(customer_id: str, user=Depends(verify_token)):
    _customer_for_user(user.id, customer_id)
    supabase.table("customer_plans").delete().eq("id", customer_id).execute()
    return {"status": "deleted"}


@router.post("/reminders/customers/import")
def import_customers(body: ImportIn, user=Depends(verify_token)):
    require_project_access(user.id, body.project_id, tab="reminders")
    plan = _plan_for_project(body.plan_id, body.project_id)
    if not isinstance(body.rows, list) or not body.rows:
        raise HTTPException(status_code=400, detail="The file has no rows.")
    if len(body.rows) > MAX_IMPORT_ROWS:
        raise HTTPException(status_code=400, detail=f"Import at most {MAX_IMPORT_ROWS} rows at a time.")
    room = max(0, _customer_limit(body.project_id) - _count_customers(body.project_id))
    region = phones.default_region_for_project(body.project_id)
    existing = {r["customer_phone"] + "|" + (r.get("item_note") or "").lower()
                for r in (supabase.table("customer_plans").select("customer_phone, item_note")
                          .eq("plan_id", plan["id"]).limit(20000).execute().data or [])}
    to_insert, skipped = [], []
    for i, raw in enumerate(body.rows, start=1):
        if not isinstance(raw, dict):
            skipped.append({"row": i, "reason": "Unreadable row"})
            continue
        phone, reason = phones.normalize(raw.get("phone"), region)
        if not phone:
            skipped.append({"row": i, "phone": str(raw.get("phone") or "")[:32], "reason": reason})
            continue
        item = str(raw.get("item") or "").strip()[:120]
        key = phone + "|" + item.lower()
        if key in existing:
            skipped.append({"row": i, "phone": phone, "reason": "Already on this plan"})
            continue
        try:
            start = _parse_date(raw.get("start_date"), "start_date")
            last = _parse_date(raw.get("last_service_date"), "last_service_date")
        except HTTPException as e:
            skipped.append({"row": i, "phone": phone, "reason": e.detail})
            continue
        if len(to_insert) >= room:
            skipped.append({"row": i, "phone": phone, "reason": "Plan limit reached"})
            continue
        existing.add(key)
        to_insert.append(_insert_customer(plan, body.project_id, str(raw.get("name") or ""), phone,
                                          item, start, last, None, None))
    for chunk in range(0, len(to_insert), 500):
        supabase.table("customer_plans").insert(to_insert[chunk:chunk + 500]).execute()
    return {"added": len(to_insert), "skipped": skipped[:200], "skipped_count": len(skipped)}


@router.post("/reminders/customers/{customer_id}/service-done")
def service_done(customer_id: str, body: ProjectBody, user=Depends(verify_token)):
    c = _customer_for_user(user.id, customer_id)
    nxt = mark_service_done(c, _get_plan(c["plan_id"]) or {}, source="merchant")
    return {"next_service_date": nxt.isoformat() if nxt else None}


@router.post("/reminders/customers/{customer_id}/send-now")
def send_now(customer_id: str, body: ProjectBody, user=Depends(verify_token)):
    c = _customer_for_user(user.id, customer_id)
    if is_rate_limited(f"rem-send-now:{c['project_id']}", limit=30, window_seconds=3600):
        raise HTTPException(status_code=429, detail="Too many manual reminders - please wait a little.")
    if c.get("opted_out"):
        raise HTTPException(status_code=400, detail="This customer turned reminders off.")
    plan = _get_plan(c["plan_id"]) or {}
    wa = _wa_for(c["project_id"])
    if not wa:
        raise HTTPException(status_code=400, detail="Connect WhatsApp first (Integrations).")
    today = _project_now(c["project_id"]).date()
    ced = _as_date(c.get("contract_end_date"))
    nsd = _as_date(c.get("next_service_date"))
    # The more urgent of the two: a renewal within 30 days, else the service.
    if ced and (ced - today).days <= 30 or (ced and not nsd):
        _send_renewal_reminder(c, plan, wa)
        kind = "renewal"
    elif nsd:
        _send_service_reminder(c, plan, wa)
        kind = "service"
    else:
        raise HTTPException(status_code=400, detail="This customer has no service date or plan end date.")
    _log(c, "reminder_sent", {"type": kind, "manual": True})
    return {"status": "sent", "type": kind}


@router.get("/reminders/customers/{customer_id}/history")
def customer_history(customer_id: str, user=Depends(verify_token)):
    _customer_for_user(user.id, customer_id)
    return supabase.table("customer_plan_events").select("kind, detail, created_at") \
        .eq("customer_plan_id", customer_id).order("created_at", desc=True).limit(50).execute().data or []


@router.get("/reminders/summary")
def summary(project_id: str, user=Depends(verify_token)):
    require_project_access(user.id, project_id, tab="reminders")
    today = _project_now(project_id).date()
    t = today.isoformat()

    def count(q):
        return q.limit(1).execute().count or 0

    base = lambda: supabase.table("customer_plans").select("id", count="exact").eq("project_id", project_id)
    month_start = today.replace(day=1).isoformat()
    renewed = supabase.table("customer_plan_events").select("detail").eq("project_id", project_id) \
        .eq("kind", "renewed").gte("created_at", month_start).limit(5000).execute().data or []
    due_rows, due_amount = _month_due(project_id, today)
    return {
        "due_this_month": len(due_rows),
        "due_amount_this_month": due_amount,
        "due_this_week": count(base().eq("status", "active").gte("next_service_date", t)
                               .lte("next_service_date", (today + timedelta(days=7)).isoformat())),
        "overdue": count(base().eq("status", "active").lt("next_service_date", t)),
        "renewals_30d": count(base().neq("status", "cancelled")
                              .lte("contract_end_date", (today + timedelta(days=30)).isoformat())),
        "renewed_this_month": len(renewed),
        "renewed_amount_this_month": round(sum(float((r.get("detail") or {}).get("amount") or 0) for r in renewed), 2),
        "customers": count(base().neq("status", "cancelled")),
        "limit": _customer_limit(project_id),
    }
