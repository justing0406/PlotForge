# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import csv,json,tempfile,unittest
from pathlib import Path
from plotforge import cinematic_dataset as c

GOOD={'premise':'Two neighbors who have never met must decide together how to divide a shared inheritance before either can claim it.', 'foundation':'Give two people a single shared resource that requires cooperation despite incompatible goals.', 'conflict':'Both want the inheritance but disagree on how to share it.', 'creative_strength':'A familiar conflict grows out of incompatible needs.', 'grounded':True}
class TestCinematicDataset(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.p=Path(self.t.name);self.addCleanup(self.t.cleanup)
        self.m={'films':[dict(film_id=str(i),title='Film '+str(i),year=2000,genres=['Drama'],primary_genre='Drama',summary='Source summary '+str(i),summary_sha256=c.sha(str(i)),group=str(i),split='train' if i==1 else 'test',source_url='https://example.org/'+str(i)) for i in (1,2)]}
    def test_normalization(self):
        self.assertEqual(c.norm('Café, The'),c.norm('The Cafe'))
    def test_split_determinism(self):
        self.assertEqual(c.split_for('same group'),c.split_for('same group'))
    def test_select_join(self):
        p=self.p
        (p/'movie.metadata.tsv').write_text('1\t/m/1\tThe Cafe\t2000-01-01\t\t90\t{}\t{}\t{}\n2\t/m/2\tOther\t2001\t\t90\t{}\t{}\t{}\n')
        (p/'plot_summaries.txt').write_text('1\t'+'source text '*40+'\n2\t'+'other text '*40+'\n')
        (p/'movies.csv').write_text('movieId,title,genres\n10,"Cafe, The (2000)",Drama\n20,Other (2001),Horror\n')
        (p/'ratings.csv').write_text('userId,movieId,rating,timestamp\n1,10,4,0\n2,20,5,0\n')
        d=c.select(p,p,2,1,3.5,{'1':'family','2':'family'})
        self.assertEqual(len(d['films']),2);self.assertEqual(len({x['split'] for x in d['films']}),1)
    def test_validate(self):
        self.assertEqual(c.validate(json.dumps(GOOD)),GOOD)
        with self.assertRaises(ValueError):c.validate(json.dumps(dict(GOOD,grounded='yes')))
    def test_resume_cap(self):
        calls=[]
        def call(*a):calls.append(a);return json.dumps(GOOD),{'total_tokens':10}
        p=self.p/'cache.json';c.extract(self.m,p,'mock',call,1,2);c.extract(self.m,p,'mock',call,9,2);c.extract(self.m,p,'mock',call,9,2)
        self.assertEqual(len(calls),2)
        with self.assertRaises(ValueError):c.extract(self.m,p,'changed',call,1,2)
    def test_failed_attempt_counts(self):
        p=self.p/'c.json';d=c.extract(self.m,p,'mock',lambda *a:('invalid',None),8,1)
        self.assertEqual(len(d['attempts']),1);self.assertFalse(d['records'])
    def test_review_gate_and_duplicate(self):
        d={'config':{'manifest_sha256':c.sha(self.m)},'records':{'1':GOOD,'2':GOOD}}
        o=self.p/'out';r=c.export(self.m,d,None,o);self.assertEqual(r['counts']['not_approved'],2)
        r=c.export(self.m,d,None,o,True);self.assertEqual(r['counts']['premise_test'],1);self.assertEqual(r['counts']['near_duplicate_premise'],1);self.assertEqual((o/'premise_train.jsonl').read_text(),'')
        c.review_csv(self.m,d,self.p/'review.csv')
        with self.assertRaises(ValueError):c.review_csv(self.m,d,self.p/'review.csv')
    def test_preference_pairs(self):
        def item(b,source='generated'):return {'source_type':source,'level':'concept','brief':b,'story':{'logline':'text'}}
        d={'items':{'a':item('x'),'b':item('x'),'c':item('y'),'d':item('x','film_reference')},'observations':[{'rater':'r','item':i,'y':y} for i,y in [('a',1),('b',0),('c',0),('d',0)]]}
        p=self.p/'input.json';c.atomic(p,d);r=c.preferences(p,self.p/'pairs.jsonl');self.assertEqual(r['pairs'],1)
    def test_broad_preference_review(self):
        p=self.p/'run.json';c.atomic(p,{'config':{'brief':'A drama','genre':'Drama'},'premises':['One premise','Another premise']})
        sheet=self.p/'broad.csv';self.assertEqual(c.premise_review([p],sheet)['premises'],2)
        r=list(c.rows(sheet));r[0]['rating']='4';r[1]['rating']='1'
        with sheet.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
        self.assertEqual(c.premise_pairs(sheet,self.p/'pairs')['pairs'],1)
        r[0]['premise']='modified'
        with sheet.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
        with self.assertRaises(ValueError):c.premise_pairs(sheet,self.p/'pairs')
if __name__=='__main__':unittest.main()
