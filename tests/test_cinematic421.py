# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import unittest,tempfile,json,csv
from pathlib import Path
from plotforge import cinematic421 as c
from plotforge import cinematic_dataset as o

def film(i,t,genre='Drama'):
    return dict(film_id=str(i),title=t,year=2000,genres=[genre],primary_genre=genre,mean_rating=4.0,summary=f'Distinct source summary number {i}',summary_sha256=str(i),source_url='https://example.org/'+str(i))
def record():
    return dict(kernel='Two strangers must agree on the ownership of a shared inheritance.',premise='Two strangers unexpectedly inherit the same house and must decide whether to sell it or live together.',foundation='Make a shared resource create a concrete disagreement between people with different needs.',grounded=True)
class Test421(unittest.TestCase):
    def test_family(self):
        m=c.curate({'films':[film(1,'Star Wars Episode IV: A New Hope'),film(2,'Star Wars Episode V: The Empire Strikes Back'),film(3,'Rear Window')]},3)
        self.assertEqual(len(m['films']),2);self.assertEqual(m['selection']['curated'],1)
    def test_manual(self):
        m=c.curate({'films':[film(1,'One'),film(2,'Two')]},2,{'1':'same','2':'same'});self.assertEqual(len(m['films']),1)
    def test_determinism(self):
        f={'films':[film(i,str(i)) for i in range(10)]};self.assertEqual(c.curate(f,5),c.curate(f,5))
    def test_validate(self):
        self.assertEqual(c.validate(json.dumps(record())),record())
        with self.assertRaises(ValueError):c.validate(json.dumps(dict(record(),kernel='short')))
    def test_cap_resume(self):
        m=c.curate({'films':[film(1,'One'),film(2,'Two')]},2)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'c.json';calls=[]
            def call(*args):calls.append(1);return json.dumps(record()),{}
            c.extract(m,p,'mock',call,1,1);c.extract(m,p,'mock',call,3,1);self.assertEqual(len(calls),1)
            c.extract(m,p,'mock',call,3,2);self.assertEqual(len(calls),2)
            with self.assertRaises(ValueError):c.extract(m,p,'other',call,1,2)
    def test_aligned_export(self):
        m=c.curate({'films':[film(1,'One'),film(2,'Two')]},2);d={'config':{'version':c.VERSION,'manifest_sha256':o.sha(m)},'records':{f['film_id']:record() for f in m['films']}}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'review.csv';c.review(m,d,p)
            self.assertEqual(c.export(m,d,p,Path(tmp)/'empty')['films'],0)
            r=c.export(m,d,p,Path(tmp)/'out',True);self.assertEqual(r['films'],1);self.assertEqual(r['counts']['duplicate_film'],1)
            for k in c.FIELDS:self.assertEqual(sum(len((Path(tmp)/'out'/f'{k}_{s}.jsonl').read_text().splitlines()) for s in ('train','validation','test')),1)
            with self.assertRaises(FileExistsError):c.review(m,d,p)
    def test_review_gate(self):
        m=c.curate({'films':[film(1,'One')]},1);d={'config':{'version':c.VERSION,'manifest_sha256':o.sha(m)},'records':{'1':record()}}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'r.csv';c.review(m,d,p)
            with p.open() as h:r=list(csv.DictReader(h))
            r[0].update(decision='accept',accuracy='yes',potential='3')
            with p.open('w') as h:w=csv.DictWriter(h,fieldnames=r[0]);w.writeheader();w.writerows(r)
            with self.assertRaises(ValueError):c.export(m,d,p,Path(tmp)/'out')
    def test_leakage(self):
        m={'films':[dict(film(1,'One'),group='same',split='train'),dict(film(2,'Two'),group='same',split='test')]}
        with self.assertRaises(ValueError):c.check(m,{'config':{'version':c.VERSION,'manifest_sha256':o.sha(m)}})
