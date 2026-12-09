# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import unittest
from plotforge.preferences import *

class PreferenceTests(unittest.TestCase):
    def test_pair_and_storage(self):
        db=sqlite3.connect(':memory:'); db.execute('CREATE TABLE judgments (rater TEXT,pair TEXT,a TEXT,b TEXT,choice TEXT,reason TEXT, PRIMARY KEY(rater,pair))')
        items={'a':{'group':'g'},'b':{'group':'g'}}
        a,b=next_pair(db,'r',{'g':['a','b']},1)
        save(db,'r',a,b,'tie','',items)
        self.assertIsNone(next_pair(db,'r',{'g':['a','b']}))
        self.assertEqual(pair_id(a,b),pair_id(b,a))
    def test_fit(self):
        rows=[dict(x=[1,0,0,0,0],y=1),dict(x=[-1,0,0,0,0],y=0)]
        w=fit(rows); self.assertGreater(w[0],0); self.assertAlmostEqual(sigmoid(w[0])+sigmoid(-w[0]),1)
    def test_small_data(self):
        with self.assertRaises(ValueError): train([])
    def test_group_split(self):
        rows=[dict(x=[1,0,0,0,0],y=1,brief=str(i),baseline=1) for i in range(6) for _ in range(6)]
        m=train(rows); s=m['split']; self.assertFalse(set(s['train'])&set(s['test'])); self.assertFalse(set(s['validation'])&set(s['test'])); self.assertEqual(m['test']['accuracy'],1)
    def test_tie_excluded(self):
        db=sqlite3.connect(':memory:'); db.execute('CREATE TABLE judgments(rater,a,b,choice)'); db.execute("INSERT INTO judgments VALUES('r','a','b','neither')")
        self.assertEqual(examples(db,{'a':{},'b':{}}),[])
