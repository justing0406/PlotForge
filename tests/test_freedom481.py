# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import csv
import tempfile
import unittest
from pathlib import Path
from plotforge import freedom481 as f, ensemble48 as e, context45 as ctx


def fake(model,s,p,effort,budget):
    return dict(model=model,status='completed',text='A distinct cinematic situation.',usage={'total_tokens':100,'input_tokens':60,'output_tokens':40})


class FreedomTests(unittest.TestCase):
    def test_open(self):
        c=f.config('open',2,4096,'flexible');self.assertEqual(len(f.jobs(c)),36)
        self.assertEqual(len({j['id'] for j in f.jobs(c)}),36)
        for r in c['rows']:
            for s in c['sources'].values():
                system,p=f.prompt(c,r,s);self.assertNotIn(ctx.CONTEXT,system);self.assertNotIn('25–65',p)
        self.assertEqual(set(c['sources']),{'mini','full','full_reasoning'})

    def test_custom(self):
        c=f.config('custom',2,4096,'fixed',genre='horror',brief='Generate a horror film.')
        self.assertEqual(len(f.jobs(c)),6);self.assertIn('25–65',f.prompt(c,c['rows'][0],c['sources']['mini'])[1])

    def test_matched(self):
        c=e.make_config([dict(id='a',genre='horror',brief='A horror film about a ritual.')],2)
        old=dict(config=c,attempts=[dict(j,status='completed',returned_model=j['model'],text='A premise.') for j in e.jobs(c)])
        new=f.config('matched',2,4096,'fixed',source=old)
        self.assertEqual(new['sources'],c['sources']);self.assertEqual(len(f.jobs(new)),4)
        for s in c['sources'].values():
            a,b=ctx.prompt('ideas',c['rows'][0],s['arm']);x,y=f.prompt(new,new['rows'][0],s)
            self.assertEqual(a,x);self.assertEqual(b.split('\n')[1:],y.split('\n')[1:])
        with self.assertRaises(ValueError):f.config('matched',2,4096,'flexible',source=old)
        d=dict(config=new,attempts=[dict(j,status='completed',returned_model=j['model'],text='A new premise.') for j in f.jobs(new)])
        self.assertEqual(len(f.archive(d,old)[0]),8)
        with self.assertRaises(ValueError):f.archive(d)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);f.blind(d,p/'blind',old);r=f.report(d,p/'blind/review.csv',p/'blind/private_key.json',old)
            self.assertEqual(len(r['groups']),4);self.assertEqual(r['paired']['mini']['fully_rated_pairs'],0)

    def test_resume(self):
        c=f.config('open',2,4096,'flexible')
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'run.json';f.run(c,p,fake,6);d=f.run(c,p,fake,30)
            self.assertEqual(len(d['attempts']),36);self.assertEqual(f.run(c,p,fake,1),d)
            with self.assertRaises(ValueError):f.run(f.config('open',2,4096,'fixed'),p,fake,1)

    def test_missing_and_ai(self):
        c=f.config('custom',2,4096,'flexible',genre='horror',brief='Generate a horror film.')
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);d=f.run(c,p/'run.json',fake,6);f.blind(d,p/'blind')
            csvpath=p/'blind/review.csv';k=ctx.load(p/'blind/private_key.json')
            with csvpath.open(encoding='utf-8-sig') as h:rows=list(csv.DictReader(h))
            rows[0]['creative_potential']='4.5';rows[1]['creative_potential']='5';rows[1]['rating_source']='ai'
            with csvpath.open('w',encoding='utf-8-sig',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            r=f.report(d,csvpath,p/'blind/private_key.json');self.assertEqual(r['human_rated'],1);self.assertEqual(r['ai_excluded'],1)
            self.assertEqual(sum(g['observed_accepted'] for g in r['groups'].values()),1)
            self.assertTrue(all(g['fully_observed_briefs']==0 for g in r['groups'].values()))

    def test_incomplete_preserved(self):
        c=f.config('custom',2,4096,'flexible',genre='horror',brief='Generate a horror film.')
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);d=f.run(c,p/'run.json',lambda m,*args:dict(model=m,status='incomplete',text=''),6)
            self.assertEqual(len(d['attempts']),6);self.assertFalse(any(e.eligible(x) for x in d['attempts']))
            with self.assertRaises(ValueError):f.blind(d,p/'blind')
