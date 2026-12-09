# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import unittest, tempfile
from pathlib import Path
from plotforge.retrieval import TechniqueIndex, load_cards, guidance, bm25

class RetrievalTests(unittest.TestCase):
    def test_dataset(self):
        cards=load_cards(); self.assertEqual(len(cards),20)
        self.assertNotIn(cards[0]['film'],guidance(cards[:1]))
    def test_lexical(self):
        cards=load_cards(); hits,_=TechniqueIndex(cards,mode='lexical').retrieve('jury evidence persuasion group decision',1)
        self.assertEqual(hits[0]['id'],'T09')
    def test_cache(self):
        cards=load_cards()[:3]; calls=[]
        def embed(texts):
            calls.append(texts); return [[1.,float(i+1)] for i in range(len(texts))]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'index.json'
            a=TechniqueIndex(cards,embed,cache=p,model='mock')
            b=TechniqueIndex(cards,embed,cache=p,model='mock')
            self.assertEqual(len(calls),1)
            hits,trace=b.retrieve('competing objectives',2)
            self.assertEqual(len(calls),2); self.assertEqual(len(hits),2); self.assertEqual(len(trace),2)
    def test_modes(self):
        cards=load_cards()[:3]
        for mode in ('dense','hybrid','lexical'):
            idx=TechniqueIndex(cards,lambda texts:[[1.,1.] for _ in texts],mode)
            hits,trace=idx.retrieve('trust',2,False)
            self.assertEqual(len({x['id'] for x in hits}),2)
            self.assertEqual(len(trace),2)
    def test_bm25(self):
        self.assertGreater(bm25('silence',['silence silence','apple'])[0],0)
        self.assertEqual(bm25('silence',['apple'])[0],0)
