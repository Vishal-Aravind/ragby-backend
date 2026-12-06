"""Phone alerts (Web Push) to the merchant's team: new order, new booking,
customer waiting for a human.

Best-effort and fire-and-forget: alerts are sent on a background thread so
a slow push service never delays a WhatsApp reply, and every failure is
swallowed. Subscriptions live in push_subscriptions (one row per browser /
installed app); dead ones (404/410 from the push service) are deleted.
Off entirely until VAPID_PRIVATE_KEY is set.
"""
import json
import threading

import sentry_sdk

from clients import supabase
from config import VAPID_PRIVATE_KEY, VAPID_SUBJECT, FRONTEND_URL

_ALWAYS_ALLOWED_TABS = {"leads", "conversations"}


def _can_see_tab(role: str, permissions: list, tab: str) -> bool:
    # Same rules as auth.require_project_access.
    if role in ("owner", "admin") or tab in _ALWAYS_ALLOWED_TABS:
        return True
    return tab in (permissions or [])


def _recipients(project_id: str, tab: str) -> set:
    """User ids on this project who can see `tab`."""
    proj = supabase.table("projects").select("user_id").eq("id", project_id).maybe_single().execute()
    owner = ((proj.data if proj else None) or {}).get("user_id")
    users = {owner} if owner else set()
    members = supabase.table("project_members").select("user_id, role, permissions") \
        .eq("project_id", project_id).eq("status", "active").execute().data or []
    for m in members:
        if m.get("user_id") and _can_see_tab(m.get("role"), m.get("permissions"), tab):
            users.add(m["user_id"])
    return users


def _send_now(project_id: str, tab: str, title: str, body: str, path: str, tag: str):
    try:
        from pywebpush import webpush, WebPushException

        users = _recipients(project_id, tab)
        if not users:
            return
        subs = supabase.table("push_subscriptions").select("id, user_id, endpoint, p256dh, auth") \
            .eq("project_id", project_id).execute().data or []
        payload = json.dumps({"title": title, "body": body[:180], "url": f"{FRONTEND_URL}{path}", "tag": tag})
        for sub in subs:
            if sub["user_id"] not in users:
                continue
            try:
                webpush(
                    subscription_info={"endpoint": sub["endpoint"], "keys": {"p256dh": sub["p256dh"], "auth": sub["auth"]}},
                    data=payload,
                    vapid_private_key=VAPID_PRIVATE_KEY,
                    vapid_claims={"sub": VAPID_SUBJECT},
                    ttl=3600,
                    timeout=10,
                )
            except WebPushException as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status in (404, 410):  # unsubscribed / app uninstalled
                    supabase.table("push_subscriptions").delete().eq("id", sub["id"]).execute()
                else:
                    print(f"push failed ({status}): {e}")
            except Exception as e:
                print(f"push failed: {e}")
    except Exception as e:
        sentry_sdk.capture_exception(e)
        print(f"push alert error: {e}")


def notify(project_id: str, tab: str, title: str, body: str, path: str = "", tag: str = None):
    """Alert everyone on the project who can see `tab`. Never raises, never blocks."""
    if not VAPID_PRIVATE_KEY or not project_id:
        return
    path = path or f"/dashboard/{project_id}/{tab}"
    threading.Thread(target=_send_now, args=(project_id, tab, title, body, path, tag), daemon=True).start()
