# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import csv,json,tempfile,unittest
from pathlib import Path
from plotforge import generative43 as g
from plotforge import cinematic_dataset as old
class FakeTokenizer:
    def apply_chat_template(self,m,tokenize,add_generation_prompt):return [1,2,3] if add_generation_prompt else [1,2,3,4,5]
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)
    def make(self):
        rows=[]
        for i,(s,word) in enumerate(zip(g.SPLITS,['garden','ocean','mountain'])):
            x={k:' '.join(f'{word}{j}' for j in range(n)) for k,n in zip(g.FIELDS,[12,20,15])};x['grounded']=True
            rows.append(dict(film_id=str(i),title=word,year='2000',split=s,source_url='https://example.org',**x,extraction_sha256=old.sha(x),accuracy='',potential='',decision='',notes=''))
        return rows
    def write(self,rows):
        p=self.p/'r.csv'
        with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        return p
    def test_prepare(self):
        r=g.prepare(self.write(self.make()),self.p/'data');self.assertEqual(r['supervision'],{'weak':3});self.assertEqual(r['counts'],dict.fromkeys(g.SPLITS,1));g.verify_data(self.p/'data')
        for s in g.SPLITS:self.assertEqual(len({g.read_jsonl(self.p/'data'/f'{k}_{s}.jsonl')[0]['messages'][0]['content'] for k in g.FIELDS}),1)
    def test_changed(self):
        rows=self.make();rows[0]['kernel']+=' extra'
        with self.assertRaises(ValueError):g.prepare(self.write(rows),self.p/'data')
    def test_family_leakage(self):
        rows=self.make();rows[0]['title']='Alien';rows[1]['title']='Aliens'
        with self.assertRaisesRegex(ValueError,'family'):g.prepare(self.write(rows),self.p/'data')
    def test_rejected(self):
        rows=self.make();rows[0]['decision']='reject'
        with self.assertRaisesRegex(ValueError,'nonempty'):g.prepare(self.write(rows),self.p/'data')
    def test_mask(self):
        x=g.encode(FakeTokenizer(),{'messages':[{},{}]},5);self.assertEqual(x['labels'],[-100,-100,-100,4,5])
        with self.assertRaises(ValueError):g.encode(FakeTokenizer(),{'messages':[{},{}]},4)
    def test_blind(self):
        data=self.p/'data';g.prepare(self.write(self.make()),data);paths=[]
        for arm in ['base','kernel']:
            p=self.p/(arm+'.json');paths.append(p);old.atomic(p,{'config':{'arm':arm,'briefs':[{'id':'b'}],'count':1},'items':[dict(brief_id='b',sample=0,text=arm+' example story',genre='drama',brief='prompt',hit_limit=False)]})
        out=self.p/'blind';g.blind(paths,data,out);rows=list(old.rows(out/'review.csv'));self.assertNotIn('arm',rows[0]);
        for r in rows:r['rating']='4'
        g.report(self.write(rows),out/'private_key.json',self.p/'metrics.json');self.assertEqual(old.load_json(self.p/'metrics.json')['arms']['base']['acceptance'],1)
    def test_tamper(self):
        p=self.p/'data';g.prepare(self.write(self.make()),p);(p/'kernel_train.jsonl').write_text('bad')
        with self.assertRaises(ValueError):g.verify_data(p)
