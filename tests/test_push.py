import unittest
from unittest import mock

import push


class PushTests(unittest.TestCase):
    def test_tab_rules_match_auth(self):
        self.assertTrue(push._can_see_tab("owner", [], "shop"))
        self.assertTrue(push._can_see_tab("admin", [], "appointments"))
        self.assertTrue(push._can_see_tab("agent", [], "conversations"))
        self.assertFalse(push._can_see_tab("agent", [], "shop"))
        self.assertTrue(push._can_see_tab("agent", ["shop"], "shop"))

    def test_notify_is_off_without_key(self):
        with mock.patch.object(push, "VAPID_PRIVATE_KEY", None), mock.patch("push.threading.Thread") as t:
            push.notify("p1", "shop", "New order", "x")
            t.assert_not_called()

    def test_notify_never_blocks(self):
        with mock.patch.object(push, "VAPID_PRIVATE_KEY", "k"), mock.patch("push.threading.Thread") as t:
            push.notify("p1", "shop", "New order", "x")
            t.assert_called_once()
            self.assertTrue(t.call_args.kwargs["daemon"])


if __name__ == "__main__":
    unittest.main()
