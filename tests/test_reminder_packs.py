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
