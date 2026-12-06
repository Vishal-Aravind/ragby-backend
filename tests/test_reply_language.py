import unittest

from chat import reply_language


class ReplyLanguageTests(unittest.TestCase):
    def check(self, message, expected_start):
        self.assertTrue(reply_language(message).startswith(expected_start), (message, reply_language(message)))

    def test_english(self):
        for m in ["what time do you open?", "is parking there?", "do you deliver to anna nagar?",
                  "can you do it?", "ok", "go to ho chi minh?", ""]:
            self.check(m, "English")

    def test_tanglish(self):
        for m in ["veg biryani evlo?", "parking iruka bro?", "sunday open ah?", "delivery undaa?"]:
            self.check(m, "Tanglish")

    def test_hinglish(self):
        for m in ["price kya hai", "delivery kitna", "kal open hai?", "parking hai kya?"]:
            self.check(m, "Hinglish")

    def test_scripts(self):
        self.check("சிக்கன் பிரியாணி விலை என்ன?", "Tamil")
        self.check("बिरयानी कितने की है?", "Hindi")


if __name__ == "__main__":
    unittest.main()
