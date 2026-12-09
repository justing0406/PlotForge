# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import tempfile, unittest, csv
from pathlib import Path
from plotforge import context45 as c
class ContextTests(unittest.TestCase):
    def setUp(self):
        self.cfg=c.config('ideas',[dict(id='a',brief='A drama')],['m'],1,'',512)
    def fake(self,*args):return dict(text='An idea',status='completed',model='m',usage={'total_tokens':12})
    def test_matched(self):
        self.assertEqual(len(c.jobs(self.cfg)),4); self.assertEqual(len({c.prompt('ideas',self.cfg['rows'][0],a)[1] for a in c.ARMS}),1)
    def test_nested(self):
        self.assertNotIn(c.CONTEXT,c.prompt('ideas',self.cfg['rows'][0],'base')[0]);self.assertIn(c.EXAMPLES,c.prompt('ideas',self.cfg['rows'][0],'counterfactual')[0])
    def test_resume(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'run.json';self.assertEqual(len(c.run(self.cfg,p,self.fake,2)['items']),2);self.assertEqual(len(c.run(self.cfg,p,self.fake,4)['items']),4);self.assertEqual(len(c.run(self.cfg,p,self.fake,4)['attempts']),4)
    def test_failure(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'run.json'
            def bad(*a):raise RuntimeError('fake failure')
            with self.assertRaises(RuntimeError):c.run(self.cfg,p,bad,4)
            self.assertEqual(c.load(p)['attempts'][0]['status'],'error');self.assertEqual(len(c.run(self.cfg,p,self.fake,4)['items']),3)
    def test_blind_report(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'run.json';out=Path(t)/'blind';c.run(self.cfg,p,self.fake,4);c.blind(p,out)
            with (out/'review.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
            self.assertNotIn('arm',rows[0]);self.assertNotIn('model',rows[0]);rows[0].update(creative_potential='4.5',rating_source='human');rows[1].update(creative_potential='5',rating_source='ai')
            with (out/'review.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            r=c.report(p,out/'review.csv',out/'private_key.json');self.assertEqual(sum(x['human_rated'] for x in r['arms']),1)
    def test_leakage(self):
        s,p=c.prompt('leakage',dict(premise='A film',brief='A brief'),'counterfactual');self.assertIn(c.LEAK_COUNTER,s);self.assertIn('A film',p)
    def test_model_cross(self):
        cfg=c.config('ideas',self.cfg['rows'],['m','n'],2,'low',512);self.assertEqual(len(c.jobs(cfg)),16)
