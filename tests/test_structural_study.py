# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import json,tempfile,unittest
from pathlib import Path
from plotforge import structural_study as s

def fixture():
    items={};ratings=[]
    for g in range(3):
        for j in range(4):
            k=f'{g}-{j}';items[k]=dict(level='concept',genre=f'g{g}',brief=f'b{g}',story={f:f'{f} example {k}' for f in s.FIELDS},source_type='film_reference' if j==3 else 'generated',baseline=.7 if j!=3 else None,provenance={'title':'SECRET TITLE'})
            ratings.append(dict(rater='r',item=k,rating=4 if j in (0,3) else 1,tags=['recognized existing film'] if j==3 else [],reason='SECRET LABEL'))
    return dict(items=items,ratings=ratings)

def scores(n):return [dict(id=i,ratings={k:5+i%2 for k in s.RATINGS},structural={k:5 for k in s.STRUCTURAL}) for i in range(n)]

class StructuralStudyTest(unittest.TestCase):
    def test_validation(self):
        a=scores(2);self.assertEqual(len(s.validate_scores(a[::-1],2)),2)
        a[0]['structural']['agency']=True
        with self.assertRaises(ValueError):s.validate_scores(a,2)
    def test_budget_resume_and_blinding(self):
        d=fixture();cfg=s.config('mock','mockembed',4);prompts=[]
        def call(system,p):
            prompts.append(p);self.assertNotIn('SECRET',p);self.assertNotIn('film_reference',p);return json.dumps(scores(len(json.loads(p.split('Concepts:\n')[1]))))
        def embed(t):return [[1.,2.,float(i+1)] for i in range(len(t))]
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'cache.json';c,n=s.extract(d,p,call,embed,cfg,1);self.assertEqual(n,1);self.assertEqual(len(c['items']),4)
            c,n=s.extract(d,p,call,embed,cfg,20);self.assertEqual(n,5);self.assertEqual(len(prompts),3)
            c,n=s.extract(d,p,call,embed,cfg,20);self.assertEqual(n,0)
            with self.assertRaises(ValueError):s.extract(d,p,call,embed,s.config('different','mockembed',4),1)
            rows,ex=s.prepare(d,c);out=s.evaluate(rows)
            a,b=[out['arms'][k] for k in ('original_only','with_references')]
            self.assertEqual([x['id'] for x in a['predictions']],[x['id'] for x in b['predictions']])
            self.assertEqual(len(a['predictions']),9)
            for fold in b['folds']:
                self.assertFalse(set(fold['train_ids'])&set(fold['test_ids']));self.assertTrue(all(not k.startswith(fold['genre'][1:]+'-') for k in fold['train_ids']));self.assertEqual(fold['train_references'],2)
            self.assertEqual(len(s.prepare(d,c,exclude_recognized=True)[0]),9)
    def test_bad_batch_checkpoint(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'cache.json';d=fixture()
            with self.assertRaises(ValueError):s.extract(d,p,lambda *_:'[]',lambda _:[],s.config('m','e',4),2)
            c=json.loads(p.read_text());self.assertEqual(c['attempts'][0]['status'],'failed');self.assertEqual(c['items'],{})
    def test_embedding_validation(self):
        for v in ([[0.]],[[1.],[1.,2.]],[[float('nan')]]):
            with self.assertRaises(ValueError):s.validate_embeddings(v,len(v))
    def test_features_no_label_fields(self):
        r=dict(ratings=[1]*5,semantic=[2]*16,structural=[3]*8,y=1,source='film_reference');self.assertEqual(s.vector(r,'combined'),[1]*5+[2]*16+[3]*8)
