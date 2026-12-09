import unittest
from datetime import date
from unittest import mock

import reminders as r


class WinbackTests(unittest.TestCase):
    def test_none_without_days(self):
        self.assertIsNone(r.winback_due_date(date(2027, 1, 1), date(2027, 1, 20), None))

    def test_counts_from_plan_end_while_active(self):
        self.assertEqual(r.winback_due_date(date(2027, 1, 1), date(2027, 1, 20), 15), date(2027, 2, 4))

    def test_counts_from_today_after_expiry(self):
        self.assertEqual(r.winback_due_date(date(2027, 1, 10), date(2027, 1, 1), 30), date(2027, 2, 9))


class PackTests(unittest.TestCase):
    def test_split_pack_payload(self):
        cid, pid = r.split_pack_payload("rem_pack_aaaa-1111_bbbb-2222")
        self.assertEqual((cid, pid), ("aaaa-1111", "bbbb-2222"))
        self.assertTrue(r.is_reminder_payload("rem_pack_x_y"))
        self.assertTrue(r.is_reminder_payload("rem_later_x"))

    def test_fmt_duration(self):
        self.assertEqual(r.fmt_duration(30), "1 month")
        self.assertEqual(r.fmt_duration(180), "6 months")
        self.assertEqual(r.fmt_duration(365), "1 year")
        self.assertEqual(r.fmt_duration(14), "2 weeks")
        self.assertEqual(r.fmt_duration(10), "10 days")

    def test_renewable_needs_length_price_active(self):
        self.assertTrue(r.renewable({"is_active": True, "contract_days": 30, "renewal_price": 1500}))
        self.assertFalse(r.renewable({"is_active": True, "contract_days": None, "renewal_price": 1500}))
        self.assertFalse(r.renewable({"is_active": True, "contract_days": 30, "renewal_price": 0}))
        self.assertFalse(r.renewable({"is_active": False, "contract_days": 30, "renewal_price": 1500}))

    def test_options_current_first_then_allowed_switches(self):
        cur = {"id": "m", "project_id": "p", "is_active": True, "contract_days": 30, "renewal_price": 1500,
               "switch_plan_ids": ["six", "off", "m"]}
        six = {"id": "six", "project_id": "p", "is_active": True, "contract_days": 180, "renewal_price": 7500}
        off = {"id": "off", "project_id": "p", "is_active": False, "contract_days": 90, "renewal_price": 4000}
        q = mock.MagicMock()
        q.select.return_value.in_.return_value.eq.return_value.execute.return_value.data = [off, six]
        with mock.patch.object(r.supabase, "table", return_value=q):
            self.assertEqual([p["id"] for p in r.renewal_options(cur)], ["m", "six"])

    def test_month_bounds(self):
        self.assertEqual(r.month_bounds(date(2027, 2, 14)), (date(2027, 2, 1), date(2027, 2, 28)))
        self.assertEqual(r.month_bounds(date(2026, 12, 31)), (date(2026, 12, 1), date(2026, 12, 31)))



class ShortPlanOffsetTests(unittest.TestCase):
    def test_monthly_plan_drops_30_day_reminder(self):
        self.assertEqual(r.renewal_offsets_for({"contract_days": 30, "renewal_offsets": [30, 7, 1, -3]}), [7, 1, -3])

    def test_yearly_plan_keeps_all(self):
        self.assertEqual(r.renewal_offsets_for({"contract_days": 365, "renewal_offsets": [30, 7, 1, -3]}), [30, 7, 1, -3])


if __name__ == "__main__":
    unittest.main()


class TemplateVariantTests(unittest.TestCase):
    def test_variants_follow_switches(self):
        from template_library import reminder_template
        self.assertEqual(reminder_template("renewal", False, False), ("plan_renew_basic", ["renew", "call"]))
        self.assertEqual(reminder_template("renewal", True, False)[1], ["renew", "later", "call"])
        self.assertEqual(reminder_template("renewal", False, True)[0], "plan_renew_stop")
        self.assertEqual(reminder_template("service", True, True)[0], "service_due_reminder")
        self.assertEqual(reminder_template("comeback", True, False), ("plan_comeback_basic", ["renew"]))

    def test_variants_hidden_from_library_but_addable(self):
        import template_library as tl
        names = {t["name"] for t in tl.TEMPLATE_LIBRARY if t.get("hidden")}
        self.assertIn("plan_renew_notnow", names)
        notnow = next(t for t in tl.TEMPLATE_LIBRARY if t["name"] == "plan_renew_notnow")
        self.assertIn("Call us", [b["text"] for b in notnow["components"][1]["buttons"]])
        visible = {t["name"] for t in tl.TEMPLATE_LIBRARY if not t.get("hidden")}
        self.assertFalse(names & visible)

    def test_fallback_drops_call_me_to_fit_three_buttons(self):
        sent = {}
        settings = {"not_now": True, "stop": True, "sorry_message": ""}
        with mock.patch.object(r, "reminder_settings", return_value=settings), \
             mock.patch("appointments._send_appt_template", return_value=False), \
             mock.patch("whatsapp.send_whatsapp_buttons", side_effect=lambda to, body, buttons, *a: sent.update(b=buttons)):
            r._send_reminder("renewal", {"id": "c1", "customer_phone": "91", "project_id": "p"}, {},
                             {"phone_number_id": "x", "token": "t"}, ["a", "b", "c", "d"], "text")
        self.assertEqual([b["id"] for b in sent["b"]], ["amc_renew_c1", "rem_later_c1", "rem_stop_c1"])


class NotNowTests(unittest.TestCase):
    offs = [30, 7, 1, -3]

    def test_skips_middle_keeps_last_two(self):
        # Tapped after the 30-day reminder: the 7-day one is skipped.
        stage = r.stage_after_not_now(self.offs, 1)
        self.assertEqual(stage, 2)
        self.assertEqual(r.stage_due(self.offs, 7, stage), 2)    # 7 days before: nothing
        self.assertEqual(r.stage_due(self.offs, 1, stage), 3)    # day before: sent
        self.assertEqual(r.stage_due(self.offs, -3, 3), 4)       # after the end: sent

    def test_never_goes_backwards(self):
        self.assertEqual(r.stage_after_not_now(self.offs, 3), 3)
        self.assertEqual(r.stage_after_not_now([1], 0), 0)
