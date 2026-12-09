# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import unittest,tempfile,json
from pathlib import Path
from plotforge.dataset import briefs,generate,Budget,BudgetExhausted
from plotforge.multilevel import load,balanced_pair,projection,utility
from plotforge import preferences as p
from plotforge.diversity import FIELDS
from plotforge.core import Engine

class V31Tests(unittest.TestCase):
    def test_briefs(self):
        b=briefs(); self.assertEqual(len(b),40); self.assertEqual(len({x['genre'] for x in b[:8]}),8)
    def test_budget(self):
        b=Budget(lambda s,p:'ok',1); self.assertEqual(b('',''),'ok'); self.assertRaises(BudgetExhausted,b,'','')
    def test_resume_and_levels(self):
        with tempfile.TemporaryDirectory() as tmp:
            concepts=[{k:f'{k} {i}' for k in FIELDS} for i in range(2)]
            def call(s,prompt):
                if 'genuinely different' in prompt:return json.dumps(concepts)
                return json.dumps({f'c{i}':{k:7 for k in p.DIMS} for i in range(2)})
            embed=lambda texts:[[1.,2.] for t in texts]
            b=Budget(call,1)
            with self.assertRaises(BudgetExhausted):generate(Engine(b),embed,tmp,'mock','mock',2,1)
            b=Budget(call,1); generate(Engine(b),embed,tmp,'mock','mock',2,1); self.assertEqual(b.used,1)
            paths=list(Path(tmp).glob('*.json')); items,groups=load(paths,'concept'); self.assertEqual(len(items),2); self.assertEqual(len(groups),1)
            db=p.connect(Path(tmp)/'labels.db'); a,c=balanced_pair(db,'P1',items,groups,1); p.save(db,'P1',a,c,'A','',items); self.assertIsNone(balanced_pair(db,'P1',items,groups)); db.close()
    def test_projection(self):
        self.assertEqual(projection([1,2]),projection([1,2])); self.assertEqual(len(projection([1,2])),16)
    def test_extended_fit(self):
        w=p.fit([dict(x=[1]*21,y=1)],steps=20); self.assertEqual(len(w),21)
    def test_genre_balance(self):
        import sqlite3
        db=sqlite3.connect(':memory:'); db.execute('CREATE TABLE judgments(rater,pair,a,b,choice,reason,PRIMARY KEY(rater,pair))'); items={k:dict(group=g,genre=g) for g,keys in [('x','abc'),('y','de')] for k in keys}; groups={'x':list('abc'),'y':list('de')}; a,b=balanced_pair(db,'r',items,groups,1); p.save(db,'r',a,b,'A','',items); c,d=balanced_pair(db,'r',items,groups,1); self.assertNotEqual(items[a]['genre'],items[c]['genre'])
    def test_legacy_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'run.json'; t=dict(id='t',**{k:k for k in p.FIELDS}); f.write_text(json.dumps(dict(config=dict(brief='test'),premises=[dict(id='p',logline='l',central_mechanism='m')],trajectory_pools={'p':dict(trajectories=[t],ratings={'t':{k:7 for k in p.DIMS}})}))); self.assertEqual(set(load([f],'trajectory')[0]),set(p.load_runs([f])[0]))
