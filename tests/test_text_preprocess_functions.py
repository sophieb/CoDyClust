import unittest

from codyclust import text_preprocess_functions as tpf

# https://www.freecodecamp.org/news/how-to-write-unit-tests-for-instance-methods-in-python/

class TextPreprocessFunctionsTest(unittest.TestCase):
    
    def setUp(self):
        print("\nRunning setUp method...")
        self.post1 = {
            "text": "RT @marksaunderstps: Thank you. Thank you to my \u2066@TorontoPolice\u2069 \u2066@TPS42Div\u2069 and     \u2066@TPS41Div\u2069 officers who recovered this fully loaded s\u2026",
            "lang": "English"
        }
        self.text1 = self.post1["text"]
        self.post2 = {
            "text": "@TPSOperations @TPS54Div Needed that..😀👍", # "@TPSOperations @TPS54Div Needed that..\U0001f600\U0001f44d",
            "lang": "English"
        }
        self.text2 = self.post2["text"]

    def tearDown(self):
        print("Running tearDown method...")
    
    def test_get_terms(self):
        print("Running test_get_terms...")
        self.assertEqual(
            {u'fulli', u'load', u'offic', u'recov', u'thank', u'torontopolic', u'tps41div', u'tps42div'},
            set(tpf.get_terms(substrings=tpf.get_substrings(self.text1), language=self.post1["lang"].lower()))
        )
        self.assertEqual(
            {u'tpsoper', u'need', u'\U0001f600', u'\U0001f44d', u'tps54div'},
            set(tpf.get_terms(substrings=tpf.get_substrings(self.text2), language=self.post2["lang"].lower()))
        )

    def test_prepare_for_tokenization(self):
        print("Running test_prepare_for_tokenization...")
        self.assertEqual(
            u'@tpsoperations @tps54div needed that.. \U0001f600  \U0001f44d ',
            tpf.prepare_for_tokenization(text=self.text2)
        )

    def test_remove_rt_youtube_intro(self):
        print("Running test_remove_rt_youtube_intro...")
        self.assertEqual(
            u'Thank you. Thank you to my \u2066@TorontoPolice\u2069 \u2066@TPS42Div\u2069 and     \u2066@TPS41Div\u2069 officers who recovered this fully loaded s\u2026',
            tpf.remove_rt_youtube_intro(text=self.text1)
        )
        
if __name__ == '__main__':
    unittest.main()
    