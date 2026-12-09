# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import unittest,tempfile,csv
from pathlib import Path
from plotforge import capability47 as m
from plotforge import context45 as o
class TestCapability(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);self.rows=[dict(id='x',genre='drama',brief='A drama')];c=o.config('ideas',self.rows,['gpt-5.4-mini'],1,'',4096);o.save(self.p/'base.json',dict(config=c,items=[dict(id='old',brief_id='x',arm='base',model='gpt-5.4-mini',returned_model=m.MINI,status='completed',text='Existing idea',seconds=1,usage={'total_tokens':12})]));self.c,self.b=m.configuration(self.p/'base.json',m.STRONG,4096)
    def tearDown(self): self.tmp.cleanup()
    def call(self,*args): return dict(status='completed',text='New idea',model=args[0],usage={'total_tokens':10,'output_tokens_details':{'reasoning_tokens':2}})
    def test_jobs(self):
        self.assertEqual([(x['condition'],x['effort']) for x in m.jobs(self.c)],[('B','none'),('C','none'),('D','medium')])
    def test_resume(self):
        p=self.p/'run.json';m.run(self.c,self.b,p,self.call,1);d=m.run(self.c,self.b,p,self.call,3);self.assertEqual(len(d['items']),4);self.assertEqual(len(d['attempts']),3)
        with self.assertRaises(ValueError): m.run(dict(self.c,budget=8192),self.b,p,self.call,1)
    def test_incomplete(self):
        p=self.p/'run.json';m.run(self.c,self.b,p,lambda *a:dict(status='incomplete',text='',usage={'total_tokens':4096}),3);r=m.report(p);self.assertEqual(r['arms'][1]['completed'],0);self.assertEqual(r['arms'][1]['total_tokens'],4096)
    def test_blind(self):
        p=self.p/'run.json';m.run(self.c,self.b,p,self.call,3);m.blind(p,self.p/'blind');f=self.p/'blind'/'review.csv'
        with f.open(encoding='utf-8-sig') as h: rows=list(csv.DictReader(h))
        self.assertNotIn('condition',rows[0]);rows[0].update(creative_potential='4.5',rating_source='human');rows[1].update(creative_potential='5',rating_source='ai')
        with f.open('w',encoding='utf-8-sig',newline='') as h: w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        r=m.report(p,f,self.p/'blind'/'private_key.json');self.assertEqual(sum(x['human_rated'] for x in r['arms']),1)
    def test_bad_baseline(self):
        d=o.load(self.p/'base.json');d['items'][0]['returned_model']='other';o.save(self.p/'base.json',d)
        with self.assertRaises(ValueError):m.configuration(self.p/'base.json',m.STRONG,4096)
