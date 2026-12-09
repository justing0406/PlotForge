# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import unittest
from plotforge.core import Engine, Candidate

class TestReviewRetry(unittest.TestCase):
    def test_missing_bracket_recovery(self):
        outputs = iter(['{"score":4,"fatal":true,"issues":["Issue"}', '{"score":4,"fatal":true,"issues":["Issue"]}'])
        c = Engine(lambda *_: next(outputs)).review('brief', Candidate('plot','id'), ['viewer'])
        self.assertEqual(c.reviews['viewer']['score'], 4)
        self.assertTrue(c.reviews['viewer']['fatal'])
    def test_retry_limit(self):
        calls=[]
        def bad(*args):
            calls.append(args)
            return '{"score":true,"fatal":false,"issues":[]}'
        with self.assertRaises(ValueError):
            Engine(bad).review('brief',Candidate('plot','id'),['logic'])
        self.assertEqual(len(calls),3)
