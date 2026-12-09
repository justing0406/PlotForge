# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import csv
import tempfile
import unittest
from pathlib import Path
from plotforge import recombine49 as r, context45 as ctx


def fake(m,s,p,e,b):
    return dict(model=m,status='completed',text='A new fictional premise with an unusual conflict.',usage={'total_tokens':100})

class RecombineTests(unittest.TestCase):
    def setUp(self):
        self.cards=r.library('data/film_references.json');self.c=r.config(self.cards)
    def test_plan(self):
        js=r.jobs(self.c);self.assertEqual(len(js),12);self.assertEqual(len({j['id'] for j in js}),12)
        self.assertEqual(self.c,r.config(self.cards));byid={x['id']:x for x in self.cards}
        for row in self.c['rows']:
            pairs=[p['source_ids'] for p in self.c['pairs'] if p['brief_id']==row['id']]
            self.assertEqual(len({x[0] for x in pairs}),2)
            for a,b in pairs:
                self.assertEqual(byid[a]['genre'],row['genre']);self.assertNotEqual(byid[a]['genre'],byid[b]['genre'])
    def test_prompt(self):
        s,p=r.make_prompt('Generate a thriller.');t,q=r.make_prompt('Generate a thriller.',self.cards[:2])
        self.assertEqual(s,t);self.assertTrue(q.startswith(p));self.assertIn(self.cards[0]['mechanism'],q);self.assertNotIn(self.cards[0]['title'],q);self.assertNotIn(self.cards[0]['reference'],q)
    def test_resume(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'run.json';r.run(self.c,p,fake,2);d=r.run(self.c,p,fake,10);self.assertEqual(len(d['attempts']),12);self.assertEqual(r.run(self.c,p,fake),d)
            with self.assertRaises(ValueError):r.run(r.config(self.cards,seed=10),p,fake)
    def test_review(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);d=r.run(self.c,p/'run.json',fake);self.assertEqual(r.blind(d,p/'blind'),6)
            f=p/'blind/review.csv';k=p/'blind/private_key.json';pairs=r.pair_rows(d)
            with f.open(encoding='utf-8-sig') as h:rows=list(csv.DictReader(h))
            for row,pair in zip(rows,pairs):row['choice']='a' if pair['a']['arm']=='recombined' else 'b'
            rows[1]['choice']='neither';rows[2]['choice']='tie';rows[3]['choice']='';rows[4]['rating_source']='ai'
            with f.open('w',encoding='utf-8-sig',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            result=r.report(d,f,k);self.assertEqual(result['counts'],dict(direct=0,recombined=2,tie=1,neither=1));self.assertEqual(result['human_judgments'],4);self.assertEqual(result['ai_excluded'],1)
            rows[0]['idea_a']='edited'
            with f.open('w',encoding='utf-8-sig',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            with self.assertRaises(ValueError):r.report(d,f,k)
    def test_failed_pair(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);r.run(self.c,p/'run.json',lambda m,*a:dict(model=m,status='incomplete',text=''),1);d=r.run(self.c,p/'run.json',fake,11);self.assertEqual(len(r.pair_rows(d)),5)
    def test_metrics(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);d=r.run(self.c,p/'run.json',fake)
            def embed(m,texts):return dict(vectors=[[1.,float(i+1)] for i in range(len(texts))],usage={'total_tokens':222})
            result=r.measure(d,p/'metrics.json',embed);self.assertEqual(len(result['detail']),12);self.assertEqual(result['groups']['direct']['diversity_pairs'],3);self.assertEqual(result,r.measure(d,p/'metrics.json',lambda *a:self.fail('duplicate request')))
    def test_custom(self):
        c=r.config(self.cards,genre='crime thriller',brief='A crime thriller.',count=1);self.assertEqual(len(r.jobs(c)),2)
        with self.assertRaises(ValueError):r.config(self.cards,genre='unknown',brief='A film.')
    def test_terminal_review_resume(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);d=r.run(self.c,p/'run.json',fake)
            answers=iter(['a','q']);self.assertEqual(r.rate(d,p/'blind',lambda _:next(answers)),1)
            self.assertEqual(r.rate(d,p/'blind',lambda _:'neither'),6)
            result=r.report(d,p/'blind/review.csv',p/'blind/private_key.json');self.assertEqual(result['counts']['neither'],5)
