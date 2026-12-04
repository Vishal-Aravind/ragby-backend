import unittest
from datetime import date, datetime

import reminders as r


class StageDueTests(unittest.TestCase):
    offs = [7, 1, -3]

    def test_nothing_due_far_out(self):
        self.assertEqual(r.stage_due(self.offs, 20, 0), 0)

    def test_first_reminder_at_seven_days(self):
        self.assertEqual(r.stage_due(self.offs, 7, 0), 1)

    def test_no_repeat_same_stage(self):
        self.assertEqual(r.stage_due(self.offs, 5, 1), 1)

    def test_day_before(self):
        self.assertEqual(r.stage_due(self.offs, 1, 1), 2)

    def test_overdue_nudge(self):
        self.assertEqual(r.stage_due(self.offs, -3, 2), 3)

    def test_added_late_collapses_to_one_message(self):
        self.assertEqual(r.stage_due(self.offs, -10, 0), 3)

    def test_all_done_stays_done(self):
        self.assertEqual(r.stage_due(self.offs, -40, 3), 3)


class OffsetTests(unittest.TestCase):
    def test_sorted_dedup_and_default(self):
        self.assertEqual(r.clean_offsets([1, 7, 7, -3], [9]), [7, 1, -3])
        self.assertEqual(r.clean_offsets(None, [30, 7]), [30, 7])
        self.assertEqual(r.clean_offsets(["x"], [5]), [5])

    def test_out_of_range_dropped_and_capped(self):
        self.assertEqual(r.clean_offsets([999, 60, 30, 14, 7, 1, -3], []), [60, 30, 14, 7, 1])


class DateTests(unittest.TestCase):
    def test_next_service(self):
        self.assertEqual(r.next_service_after(date(2026, 1, 1), 90), date(2026, 4, 1))
        self.assertIsNone(r.next_service_after(date(2026, 1, 1), None))

    def test_early_renewal_extends_from_end(self):
        self.assertEqual(r.extend_contract(date(2026, 3, 31), date(2026, 3, 1), 365), date(2027, 3, 31))

    def test_late_renewal_starts_today(self):
        self.assertEqual(r.extend_contract(date(2026, 1, 1), date(2026, 3, 1), 365), date(2027, 3, 1))
        self.assertEqual(r.extend_contract(None, date(2026, 3, 1), 30), date(2026, 3, 31))

    def test_send_window(self):
        self.assertFalse(r.in_send_window(datetime(2026, 1, 1, 8, 59)))
        self.assertTrue(r.in_send_window(datetime(2026, 1, 1, 9, 0)))
        self.assertTrue(r.in_send_window(datetime(2026, 1, 1, 19, 59)))
        self.assertFalse(r.in_send_window(datetime(2026, 1, 1, 20, 0)))

    def test_formatting(self):
        self.assertEqual(r.fmt_date("2027-01-14"), "14 Jan 2027")
        self.assertEqual(r.fmt_money(2500), "₹2,500")
        self.assertEqual(r.fmt_money(99.5), "₹99.50")
        self.assertEqual(r.fmt_money(None), "")


class PayloadTests(unittest.TestCase):
    def test_prefixes(self):
        self.assertTrue(r.is_reminder_payload("svc_book_abc"))
        self.assertTrue(r.is_reminder_payload("amc_renew_abc"))
        self.assertFalse(r.is_reminder_payload("cancel_appt_abc"))
        self.assertFalse(r.is_reminder_payload(""))


if __name__ == "__main__":
    unittest.main()
