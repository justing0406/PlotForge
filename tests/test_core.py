# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import unittest
from plotforge.core import Engine, Candidate
class TestEngine(unittest.TestCase):
    def test_search(self):
        calls=[]
        def mock(system,prompt):
            calls.append(prompt)
            return '{"score": 8, "fatal": false, "issues": []}' if 'Return only JSON' in prompt else 'A fictional plot.'
        winner,archive=Engine(mock).search('A strange motel',width=2,rounds=1)
        self.assertEqual(len(archive),6)
        self.assertEqual(len(calls),24)
        self.assertIn(winner,archive)
        self.assertEqual(sum(c.parent is not None for c in archive),4)
    def test_fatal_priority(self):
        a=Candidate('a','a',reviews={'logic':{'fatal':True,'score':10}})
        b=Candidate('b','b',reviews={'logic':{'fatal':False,'score':5}})
        self.assertGreater(Engine.rank(b),Engine.rank(a))
    def test_invalid_review(self):
        with self.assertRaises(ValueError): Engine(lambda *_:'bad').review('brief',Candidate('plot','id'),['logic'])
if __name__=='__main__': unittest.main()
