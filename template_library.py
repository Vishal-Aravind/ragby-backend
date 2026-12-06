"""
Pre-approved WhatsApp template library.
These are common business templates that Meta typically approves quickly.
Businesses can add these to their WABA with one click.
"""
from fastapi import APIRouter, Depends, HTTPException
from auth import verify_token, require_project_access
from campaigns import _wa_integration
from whatsapp import http

router = APIRouter()

# -------------------------------------------------
# PRE-BUILT TEMPLATE LIBRARY
# -------------------------------------------------
TEMPLATE_LIBRARY = [
    {
        "id": "appointment_reminder",
        "category": "UTILITY",
        "industry": "Appointments",
        "also_in": ["Healthcare / Services", "Hotels / Travel / Services", "B2B / Services"],
        "name": "appointment_reminder",
        "display_name": "Appointment Reminder",
        "description": "Remind customers about upcoming appointments",
        "preview": "Hi {Name}! Your appointment is confirmed for {Date} at {Time}. Reply CONFIRM to confirm or CANCEL to cancel.",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}! Your appointment is confirmed for {{2}} at {{3}}. Reply CONFIRM to confirm or CANCEL to cancel.",
            }
        ],
        "example_body": ["John", "25 Dec 2026", "10:00 AM"],
        "variables": ["Customer name", "Date", "Time"],
        "language": "en_US",
    },
    {
        "id": "order_confirmation",
        "category": "UTILITY",
        "industry": "E-commerce / Retail",
        "name": "order_confirmation",
        "display_name": "Order Confirmation",
        "description": "Confirm customer orders automatically",
        "preview": "Hi {Name}! Your order {Order ID} has been confirmed. Total: ₹{Amount}. We will notify you when it ships!",
        "components": [
            {
                "type": "BODY",
                # Removed # before {{2}} — Meta rejects #{{ pattern
                "text": "Hi {{1}}! Your order {{2}} has been confirmed. Total amount: {{3}}. We will notify you when it ships!",
            }
        ],
        "example_body": ["John", "ORD123", "500"],
        "variables": ["Customer name", "Order ID", "Amount"],
        "language": "en_US",
    },
    {
        "id": "payment_received",
        "category": "UTILITY",
        "industry": "All businesses",
        "name": "payment_received",
        "display_name": "Payment Received",
        "description": "Confirm payment receipt to customers",
        "preview": "Hi {Name}! We have received your payment of ₹{Amount}. Transaction ID: {Transaction ID}. Thank you!",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}! We have received your payment. Amount: {{2}}. Transaction ID: {{3}}. Thank you for your business!",
            }
        ],
        "example_body": ["John", "500", "TXN123456"],
        "variables": ["Customer name", "Amount", "Transaction ID"],
        "language": "en_US",
    },
    {
        "id": "delivery_update",
        "category": "UTILITY",
        "industry": "E-commerce / Delivery",
        "name": "delivery_update",
        "display_name": "Delivery Update",
        "description": "Keep customers updated on their delivery",
        "preview": "Hi {Name}! Your order {Order ID} is out for delivery. Expected by {Time}. Please be available to receive it.",
        "components": [
            {
                "type": "BODY",
                # Removed #{{ and URL variable — both cause Meta rejections
                "text": "Hi {{1}}! Your order {{2}} is out for delivery. Expected by {{3}}. Please be available to receive it.",
            }
        ],
        "example_body": ["John", "ORD123", "5:00 PM"],
        "variables": ["Customer name", "Order ID", "Expected time"],
        "language": "en_US",
    },
    {
        "id": "booking_confirmation",
        "category": "UTILITY",
        "industry": "Hotels / Travel / Services",
        "also_in": ["Appointments"],
        "name": "booking_confirmation",
        "display_name": "Booking Confirmation",
        "description": "Confirm table, room, or service bookings",
        "preview": "Hi {Name}! Your booking is confirmed. Date: {Date}, Time: {Time}, Reference: {Booking ID}. See you soon!",
        "components": [
            {
                "type": "BODY",
                # Removed #{{ before {{4}}
                "text": "Hi {{1}}! Your booking is confirmed. Date: {{2}}, Time: {{3}}, Reference: {{4}}. See you soon!",
            }
        ],
        "example_body": ["John", "25 Dec 2026", "7:00 PM", "BK001"],
        "variables": ["Customer name", "Date", "Time", "Booking ID"],
        "language": "en_US",
    },
    {
        "id": "appointment_confirmed",
        "category": "UTILITY",
        "industry": "Appointments",
        "also_in": ["Healthcare / Services", "Hotels / Travel / Services", "B2B / Services"],
        "name": "appointment_confirmed",
        "display_name": "Appointment Confirmed",
        "description": "Confirms a booking made on your booking page, with Reschedule / Cancel buttons",
        "preview": "Hi {Name}! Your {Service} is confirmed for {Date} at {Time}. Booking ID: {Booking ID}. Tap below if you need to change it.",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}! Your {{2}} is confirmed for {{3}} at {{4}}. Booking ID: {{5}}. Tap below if you need to change it.",
            },
            {
                "type": "BUTTONS",
                "buttons": [{"type": "QUICK_REPLY", "text": "Reschedule"}, {"type": "QUICK_REPLY", "text": "Cancel"}],
            },
        ],
        "example_body": ["Asha", "Consultation", "14 November 2026", "10:30 AM", "A1B2C3D4"],
        "variables": ["Customer name", "Service", "Date", "Time", "Booking ID"],
        "language": "en_US",
    },
    {
        "id": "appointment_confirmed_details",
        "category": "UTILITY",
        "industry": "Appointments",
        "also_in": ["Healthcare / Services", "Hotels / Travel / Services", "B2B / Services"],
        "name": "appointment_confirmed_details",
        "display_name": "Appointment Confirmed (with details)",
        "description": "Like Appointment Confirmed, plus the location and note you set on a service. Used instead of it when the service has them",
        "preview": "Hi {Name}! Your {Service} is confirmed for {Date} at {Time}. {Details} Booking ID: {Booking ID}. Tap below if you need to change it.",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}! Your {{2}} is confirmed for {{3}} at {{4}}. {{5}} Booking ID: {{6}}. Tap below if you need to change it.",
            },
            {
                "type": "BUTTONS",
                "buttons": [{"type": "QUICK_REPLY", "text": "Reschedule"}, {"type": "QUICK_REPLY", "text": "Cancel"}],
            },
        ],
        "example_body": ["Asha", "Consultation", "14 November 2026", "10:30", "Where: Main Street clinic. Bring your reports.", "A1B2C3D4"],
        "variables": ["Customer name", "Service", "Date", "Time", "Location and note", "Booking ID"],
        "language": "en_US",
    },
    {
        "id": "appointment_request_received",
        "category": "UTILITY",
        "industry": "Appointments",
        "also_in": ["Healthcare / Services", "Hotels / Travel / Services", "B2B / Services"],
        "name": "appointment_request_received",
        "display_name": "Appointment Request Received",
        "description": "Tells the customer their booking request was received and will be confirmed (for services that need your approval)",
        "preview": "Hi {Name}! We received your request for {Service} on {Date} at {Time}. We will confirm it shortly.",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}! We received your request for {{2}} on {{3}} at {{4}}. We will confirm it shortly.",
            }
        ],
        "example_body": ["Asha", "Consultation", "14 November 2026", "10:30"],
        "variables": ["Customer name", "Service", "Date", "Time"],
        "language": "en_US",
    },
    {
        "id": "appointment_followup",
        "category": "UTILITY",
        "industry": "Appointments",
        "also_in": ["Healthcare / Services", "Hotels / Travel / Services", "B2B / Services"],
        "name": "appointment_followup",
        "display_name": "Appointment Follow-up",
        "description": "A thank-you sent some hours after the appointment, with your own message such as a review link (Appointments > Settings)",
        "preview": "Hi {Name}! Thank you for your {Service} appointment. {Your message} We hope to see you again.",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}! Thank you for your {{2}} appointment. {{3}} We hope to see you again.",
            }
        ],
        "example_body": ["Asha", "Consultation", "We would love to hear how it went."],
        "variables": ["Customer name", "Service", "Your message"],
        "language": "en_US",
    },
    {
        "id": "appointment_cancelled",
        "category": "UTILITY",
        "industry": "Appointments",
        "also_in": ["Healthcare / Services", "Hotels / Travel / Services", "B2B / Services"],
        "name": "appointment_cancelled",
        "display_name": "Appointment Cancelled",
        "description": "Tells the customer their appointment was cancelled",
        "preview": "Hi {Name}, your {Service} on {Date} at {Time} has been cancelled. Message us any time to book a new slot.",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}, your {{2}} on {{3}} at {{4}} has been cancelled. Message us any time to book a new slot.",
            }
        ],
        "example_body": ["Asha", "Consultation", "14 November 2026", "10:30 AM"],
        "variables": ["Customer name", "Service", "Date", "Time"],
        "language": "en_US",
    },
    {
        "id": "event_registration",
        "category": "UTILITY",
        "industry": "All businesses",
        "name": "event_registration",
        "display_name": "Event Registration Confirmed",
        "description": "Confirms a registration made on your event page (Registrations)",
        "preview": "Hi {Name}! You're registered for {Event} on {Date}. Your booking ID is {Booking ID}. See you there!",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}! You're registered for {{2}} on {{3}}. Your booking ID is {{4}}. See you there!",
            }
        ],
        "example_body": ["Asha", "Business Summit 2026", "14 November 2026, 10 AM", "A1B2C3D4"],
        "variables": ["Customer name", "Event name", "Date and time", "Booking ID"],
        "language": "en_US",
    },
    {
        "id": "event_registration_cancelled",
        "category": "UTILITY",
        "industry": "All businesses",
        "name": "event_registration_cancelled",
        "display_name": "Event Registration Cancelled",
        "description": "Tells the customer their event registration was cancelled (Registrations)",
        "preview": "Hi {Name}, your registration for {Event} on {Date} has been cancelled. Booking ID: {Booking ID}. Please contact us if this was a mistake.",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}, your registration for {{2}} on {{3}} has been cancelled. Booking ID: {{4}}. Please contact us if this was a mistake.",
            }
        ],
        "example_body": ["Asha", "Business Summit 2026", "14 November 2026, 10 AM", "A1B2C3D4"],
        "variables": ["Customer name", "Event name", "Date and time", "Booking ID"],
        "language": "en_US",
    },
    {
        "id": "welcome_message",
        "category": "MARKETING",
        "industry": "All businesses",
        "name": "welcome_message",
        "display_name": "Welcome Message",
        "description": "Welcome new customers to your business",
        "preview": "Hi {Name}! Welcome to {Business}! We are excited to have you. Reply with any questions.",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}! Welcome to {{2}}! We are excited to have you. Feel free to reply with any questions — we are here to help!",
            }
        ],
        "example_body": ["John", "Best Store"],
        "variables": ["Customer name", "Business name"],
        "language": "en_US",
    },
    {
        "id": "special_offer",
        "category": "MARKETING",
        "industry": "All businesses",
        "name": "special_offer",
        "display_name": "Special Offer",
        "description": "Send promotional offers to customers",
        "preview": "Hi {Name}! Special offer just for you — {Discount}% off on {Product}. Valid till {Date}. Do not miss out!",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}! Special offer just for you — {{2}}% off on {{3}}. Valid till {{4}}. Do not miss out!",
            }
        ],
        "example_body": ["John", "20", "All Products", "31 Dec 2026"],
        "variables": ["Customer name", "Discount %", "Product/Service", "Expiry date"],
        "language": "en_US",
    },
    {
        "id": "feedback_request",
        "category": "UTILITY",
        "industry": "All businesses",
        "name": "feedback_request",
        "display_name": "Feedback Request",
        "description": "Ask customers for reviews and feedback",
        "preview": "Hi {Name}! How was your experience with {Business}? Reply with a rating from 1 to 5 and your comments.",
        "components": [
            {
                "type": "BODY",
                # Removed URL variable — Meta flags link variables in UTILITY templates
                "text": "Hi {{1}}! How was your experience with {{2}}? Please reply with a rating from 1 to 5 and share your feedback. We appreciate your time!",
            }
        ],
        "example_body": ["John", "Best Store"],
        "variables": ["Customer name", "Business name"],
        "language": "en_US",
    },
    {
        "id": "invoice_ready",
        "category": "UTILITY",
        "industry": "B2B / Services",
        "name": "invoice_ready",
        "display_name": "Invoice Ready",
        "description": "Notify customers when their invoice is ready",
        "preview": "Hi {Name}! Your invoice {Invoice ID} for ₹{Amount} is ready. Due date: {Date}. Please contact us to make payment.",
        "components": [
            {
                "type": "BODY",
                # Removed #{{ and URL variable, reduced to 4 variables
                "text": "Hi {{1}}! Your invoice {{2}} is ready. Amount: {{3}}. Due date: {{4}}. Please contact us to make payment.",
            }
        ],
        "example_body": ["John", "INV001", "5000", "31 Dec 2026"],
        "variables": ["Customer name", "Invoice ID", "Amount", "Due date"],
        "language": "en_US",
    },
    {
        "id": "reorder_reminder",
        "category": "MARKETING",
        "industry": "Retail / Pharmacy",
        "name": "reorder_reminder",
        "display_name": "Reorder Reminder",
        "description": "Remind customers to restock their products",
        "preview": "Hi {Name}! Time to restock {Product}? Order now and get it delivered by {Date}. Reply YES to reorder!",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}! Time to restock {{2}}? Order now and get it delivered by {{3}}. Reply YES to reorder!",
            }
        ],
        "example_body": ["John", "Vitamin C Tablets", "28 Jun 2026"],
        "variables": ["Customer name", "Product name", "Delivery date"],
        "language": "en_US",
    },
    # Sent by shop.notify_order_status when the merchant changes an order's
    # status in Shop > Orders. The names must match shop_rules.
    {
        "id": "order_status_update",
        "category": "UTILITY",
        "industry": "Restaurants / Retail",
        "name": "order_status_update",
        "display_name": "Order Status Update",
        "description": "Tells the customer their shop order's new status when you update it in Shop > Orders",
        "preview": "Hi {Name}, here is an update on your order {Order ID} from {Shop}. Status: {Status}. Thank you for ordering with us!",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}, here is an update on your order {{2}} from {{3}}. Status: {{4}}. Thank you for ordering with us!",
            }
        ],
        "example_body": ["Asha", "A1B2C3D4", "Geetham Velachery", "Out for delivery"],
        "variables": ["Customer name", "Order ID", "Shop name", "Status"],
        "language": "en_US",
    },
    {
        "id": "order_cancelled",
        "category": "UTILITY",
        "industry": "Restaurants / Retail",
        "name": "order_cancelled",
        "display_name": "Order Cancelled",
        "description": "Tells the customer their shop order was cancelled (Shop > Orders)",
        "preview": "Hi {Name}, your order {Order ID} from {Shop} has been cancelled. If you have already paid or have any questions, please contact us at {Phone} and we will help you.",
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}, your order {{2}} from {{3}} has been cancelled. If you have already paid or have any questions, please contact us at {{4}} and we will help you.",
            }
        ],
        "example_body": ["Asha", "A1B2C3D4", "Geetham Velachery", "+91 98765 43210"],
        "variables": ["Customer name", "Order ID", "Shop name", "Contact phone"],
        "language": "en_US",
    },
    {
        "id": "shop_new_order_alert",
        "category": "UTILITY",
        "industry": "Restaurants / Retail",
        "name": "shop_new_order_alert",
        "display_name": "Shop New Order Alert (for you)",
        "description": "Tells YOU (the shop owner) about a new order, even when your phone hasn't messaged this number in 24 hours (Shop > Orders)",
        "preview": "New order #{Order ID} received at {Shop} from {Customer}. Order total: {Total}. This is a {Pickup or delivery} order and the payment status is: {Payment}. Open the Orders tab in your Zavo dashboard to see the items and update the order.",
        "components": [
            {
                "type": "BODY",
                "text": "New order #{{1}} received at {{2}} from {{3}}. Order total: {{4}}. This is a {{5}} order and the payment status is: {{6}}. Open the Orders tab in your Zavo dashboard to see the items and update the order.",
            }
        ],
        "example_body": ["A1B2C3D4", "Geetham Velachery", "Asha", "₹582.00", "pickup", "Collect payment"],
        "variables": ["Order ID", "Shop name", "Customer name", "Order total", "Pickup or delivery", "Payment status"],
        "language": "en_US",
    },
    {
        "id": "appointment_new_booking_alert",
        "category": "UTILITY",
        "industry": "Appointments",
        "also_in": ["Healthcare / Services", "Hotels / Travel / Services", "B2B / Services"],
        "name": "appointment_new_booking_alert",
        "display_name": "Appointment New Booking Alert (for you)",
        "description": "Tells YOU (the business owner) when someone books, even when your phone hasn't messaged this number in 24 hours (Appointments > Settings)",
        "preview": "Zavo alert: {Event} - {Service} for {Customer} on {Date} at {Time}. Open the Appointments tab in your Zavo dashboard for the details.",
        "components": [
            {
                "type": "BODY",
                "text": "Zavo alert: {{1}} - {{2}} for {{3}} on {{4}} at {{5}}. Open the Appointments tab in your Zavo dashboard for the details.",
            }
        ],
        "example_body": ["New booking", "Dental checkup", "Asha", "Tuesday, 03 November 2026", "12:00"],
        "variables": ["Event", "Service", "Customer name", "Date", "Time"],
        "language": "en_US",
    },
]


# -------------------------------------------------
# Reminders tab templates
# -------------------------------------------------
# The "Not now" and "Stop" buttons are switched on per plan by the merchant,
# but an approved template's buttons are fixed - so every combination is its
# own template. reminders.py picks one per plan with reminder_template(); the
# Reminders tab adds exactly the ones a merchant needs, so they're hidden
# from the general library. amc_renewal_reminder / service_due_reminder keep
# their original names and text: merchants approved them before the switches.
REMINDER_BUTTON_LABELS = {"book": "Book visit", "done": "Already done", "stop": "Stop reminders",
                          "renew": "Renew now", "later": "Not now", "call": "Call me"}
_SERVICE_BODY = "Hi {{1}}! Your {{2}} service is due on {{3}}. Tap below to book a visit."
_RENEWAL_BODY = "Hi {{1}}! Your {{2}} plan ends on {{3}}. Renew for {{4}} to continue."
_COMEBACK_BODY = "Hi {{1}}! We'd love to have you back. Restart your {{2}} plan for {{3}} anytime - tap below."
_SERVICE_EX, _RENEWAL_EX, _COMEBACK_EX = (["Asha", "Kent RO", "14 Jan 2027"],
                                          ["Asha", "Gym monthly", "31 Mar 2027", "₹1,500"],
                                          ["Asha", "Gym monthly", "₹1,500"])

# (kind, not_now, stop) -> (name, display name, category, body, example, button keys)
REMINDER_TEMPLATE_SPECS = {
    ("service", False, True): ("service_due_reminder", "Service Due Reminder", "UTILITY", _SERVICE_BODY, _SERVICE_EX, ["book", "done", "stop"]),
    ("service", False, False): ("service_due_basic", "Service Due Reminder (no Stop)", "UTILITY", _SERVICE_BODY, _SERVICE_EX, ["book", "done"]),
    ("renewal", False, True): ("amc_renewal_reminder", "Plan Renewal Reminder", "UTILITY",
                               "Hi {{1}}! Your {{2}} plan ends on {{3}}. Renew for {{4}} to stay covered.", _RENEWAL_EX, ["renew", "call", "stop"]),
    ("renewal", False, False): ("plan_renewal_basic", "Plan Renewal Reminder (no Stop)", "UTILITY", _RENEWAL_BODY, _RENEWAL_EX, ["renew", "call"]),
    ("renewal", True, False): ("plan_renewal_notnow", "Plan Renewal Reminder (Not now)", "UTILITY", _RENEWAL_BODY, _RENEWAL_EX, ["renew", "later", "call"]),
    ("renewal", True, True): ("plan_renewal_reminder", "Plan Renewal Reminder (Not now + Stop)", "UTILITY", _RENEWAL_BODY, _RENEWAL_EX, ["renew", "later", "call", "stop"]),
    ("comeback", False, True): ("plan_comeback", "Plan Come-back Follow-up", "MARKETING", _COMEBACK_BODY, _COMEBACK_EX, ["renew", "stop"]),
    ("comeback", False, False): ("plan_comeback_basic", "Plan Come-back Follow-up (no Stop)", "MARKETING", _COMEBACK_BODY, _COMEBACK_EX, ["renew"]),
}


def reminder_template(kind: str, not_now: bool = False, stop: bool = False) -> tuple:
    """(template name, button keys) for a plan's switches. Only renewals
    have "Not now"."""
    spec = REMINDER_TEMPLATE_SPECS[(kind, bool(not_now) and kind == "renewal", bool(stop))]
    return spec[0], spec[5]


for (_kind, _nn, _stop), (_name, _display, _cat, _body, _ex, _keys) in REMINDER_TEMPLATE_SPECS.items():
    TEMPLATE_LIBRARY.append({
        "id": _name, "name": _name, "category": _cat, "industry": "Appointments", "hidden": True,
        "display_name": _display,
        "description": "Sent by the Reminders tab",
        "preview": _body,
        "components": [
            {"type": "BODY", "text": _body},
            {"type": "BUTTONS", "buttons": [{"type": "QUICK_REPLY",
                                             "text": "Stop messages" if (_kind == "comeback" and k == "stop") else REMINDER_BUTTON_LABELS[k]}
                                            for k in _keys]},
        ],
        "example_body": _ex,
        "variables": ["Customer name", "Product / plan"] + (["Due date"] if _kind == "service" else
                                                          ["End date", "Renewal amount"] if _kind == "renewal" else ["Amount"]),
        "language": "en_US",
    })


# -------------------------------------------------
# GET TEMPLATE LIBRARY
# -------------------------------------------------
@router.get("/template-library")
def get_template_library(user=Depends(verify_token)):
    """Return all pre-built templates.

    Static content, but it was the one endpoint here with no auth at all —
    no reason for it to be readable without an account."""
    return [t for t in TEMPLATE_LIBRARY if not t.get("hidden")]


# -------------------------------------------------
# ADD TEMPLATE TO WABA
# -------------------------------------------------
@router.post("/template-library/add")
def add_template_to_waba(data: dict, user=Depends(verify_token)):
    """Submit a pre-built template to the customer's WABA."""
    project_id  = data.get("project_id")
    template_id = data.get("template_id")
    if not project_id or not template_id:
        raise HTTPException(status_code=400, detail="project_id and template_id are required")
    # Submitting templates affects the merchant's WABA quality rating, so
    # this needs the templates tab, not merely "has some role".
    require_project_access(user.id, project_id, tab="templates", min_role="admin")

    # Find template
    template = next((t for t in TEMPLATE_LIBRARY if t["id"] == template_id), None)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found")

    # Uses the project's OWN access token — this paired the merchant's
    # waba_id with the PLATFORM token, which fails for any merchant on
    # their own WABA.
    wa = _wa_integration(project_id)
    waba_id = wa["waba_id"]
    if not waba_id:
        raise HTTPException(status_code=400, detail="WhatsApp not connected")

    # Build components with examples
    components = []
    for comp in template["components"]:
        new_comp = dict(comp)
        if comp["type"] == "BODY" and template.get("example_body"):
            new_comp["example"] = {
                "body_text": [template["example_body"]]
            }
        components.append(new_comp)

    # Submit to Meta
    payload = {
        "name": template["name"],
        "category": template["category"],
        "language": template["language"],
        "components": components,
    }

    res = http.post(
        f"https://graph.facebook.com/v25.0/{waba_id}/message_templates",
        headers={
            "Authorization": f"Bearer {wa['token']}",
            "Content-Type": "application/json",
        },
        json=payload,
    )

    resp_data = res.json()

    if res.ok:
        return {
            "status": "submitted",
            "template_id": resp_data.get("id"),
            "message": "Template submitted for approval. Usually approved within a few minutes to hours."
        }
    else:
        if "already exists" in str(resp_data).lower():
            return {"status": "exists", "message": "Template already exists in your account."}
        # Meta's raw error text can name internal ids and token state — log
        # it, don't return it.
        print(f"Meta template submit failed: {resp_data}")
        # error_user_msg / error_user_title are the texts Meta writes for the
        # person managing the template (e.g. "Content is too similar to an
        # existing template") - safe to show, unlike the raw error.
        err = (resp_data.get("error") if isinstance(resp_data, dict) else None) or {}
        reason = str(err.get("error_user_msg") or err.get("error_user_title") or "").strip()[:300]
        detail = "Could not submit that template to WhatsApp."
        if reason:
            detail = f"WhatsApp didn't accept this template: {reason}"
        raise HTTPException(status_code=400, detail=detail)


# -------------------------------------------------
# SYNC TEMPLATES FROM META
# -------------------------------------------------
@router.get("/template-library/sync/{project_id}")
def sync_templates_from_meta(project_id: str, user=Depends(verify_token)):
    """Fetch all templates from the merchant's WABA and return with approval status."""
    require_project_access(user.id, project_id, tab="templates")

    wa = _wa_integration(project_id)
    waba_id = wa["waba_id"]
    if not waba_id:
        raise HTTPException(status_code=400, detail="WhatsApp not connected")

    # Fetch all templates from Meta, with the project's own token
    res = http.get(
        f"https://graph.facebook.com/v25.0/{waba_id}/message_templates",
        headers={"Authorization": f"Bearer {wa['token']}"},
        params={"fields": "id,name,status,category,language,components,rejected_reason", "limit": 100},
    )

    if not res.ok:
        print(f"Meta template sync failed: {res.text}")
        raise HTTPException(status_code=400, detail="Could not fetch templates from WhatsApp.")

    templates = res.json().get("data", [])
    return {"templates": templates, "total": len(templates)}