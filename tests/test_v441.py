# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import csv
import json
import tempfile
import unittest
from pathlib import Path
from plotforge import cinematic441 as v, cinematic44 as c, cinematic_dataset as old, generative44 as g
from test_v44 import manifest, record


def legacy(m, n=1):
    return dict(config=dict(version=c.VERSION,manifest_sha256=old.sha(m)),records={str(i):record(i) for i in range(n)},attempts=[dict(film_id=str(i)) for i in range(n)])


def review(i=0, **kw):
    return dict(abstract_brief='A contained drama exploring how ordinary social obligations can expose incompatible expectations under mounting pressure.', concrete_situation=2, dramatic_engine=2, distinctive_construction=1, reveals_solution=False, rationale='The situation is concrete and contains competing social goals.', **kw)


def call_factory(calls):
    def call(system, prompt, budget):
        inputs=json.loads(prompt.split('\nINPUT:\n')[1]);calls.append(inputs)
        is_extract='summary' in inputs[0]
        return json.dumps(dict(items=[dict(film_id=x['film_id'], **(record(int(x['film_id'])) if is_extract else review())) for x in inputs])),{'tokens':100}
    return call


class V441Tests(unittest.TestCase):
    def test_preserve_legacy_and_resume(self):
        m=manifest();l=legacy(m);original=old.sha(l);calls=[]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'cache.json';call=call_factory(calls)
            d=v.run(m,l,path,'mock',call,1,3,4,1)
            self.assertEqual(set(d['reviews']),{'0'});self.assertFalse(d['records']);self.assertNotIn('summary',calls[0][0])
            d=v.run(m,l,path,'mock',call,10,3,4)
            self.assertEqual(set(d['records']),{'1','2'});self.assertEqual(len(d['reviews']),3);self.assertEqual(len(calls),3)
            v.run(m,l,path,'mock',call,10,3,4)
            self.assertEqual(len(calls),3);self.assertEqual(old.sha(l),original)
            self.assertEqual(d['reviews']['0']['target_sha256'],old.sha(l['records']['0']))

    def test_partial_batch(self):
        raw=json.dumps({'items':[dict(film_id='0',**review()),dict(film_id='1',**review()),dict(film_id='1',**review()),dict(film_id='unknown',**review())]})
        valid,errors=v.parse_batch(raw,['0','1','2'],v.validate_review)
        self.assertEqual(set(valid),{'0'});self.assertEqual(set(errors),{'1','2','unknown:unknown'})

    def test_invalid_score_and_bool(self):
        for field,value in [('concrete_situation',True),('dramatic_engine',3),('reveals_solution','false'),('abstract_brief','Too short')]:
            x=review();x[field]=value
            with self.assertRaises(ValueError):v.validate_review(x)

    def test_matched_export_and_hashes(self):
        m=manifest();l=legacy(m,3);calls=[]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);d=v.run(m,l,p/'cache.json','mock',call_factory(calls),1,1,4)
            r=v.prepare(m,l,d,p/'sft');g.verify_data(p/'sft');self.assertEqual(r['counts'],{'test':1,'validation':1,'train':1})
            for split in ('train','validation','test'):
                rows=[g.read_jsonl(p/'sft'/f'{arm}_{split}.jsonl') for arm in g.FIELDS]
                self.assertEqual(len(rows),3);self.assertTrue(all(x[0]['messages'][1]==rows[0][0]['messages'][1] for x in rows));self.assertEqual(len({x[0]['messages'][0]['content'] for x in rows}),3)
            with self.assertRaises(ValueError):v.prepare(m,l,d,p/'sft')

    def test_quality_and_leakage(self):
        m=manifest();f=m['films'][0];x=record();r=review()
        self.assertEqual(v.eligibility(f,x,r,4),'eligible')
        r['distinctive_construction']=0
        self.assertEqual(v.eligibility(f,x,r,4),'low_quality')
        self.assertEqual(v.eligibility(f,x,r,0),'eligible')
        r['reveals_solution']=True
        self.assertIn('leakage_screen',v.eligibility(f,x,r,0))
        r=review();r['abstract_brief']=x['premise']
        self.assertIn('target_5gram_overlap',v.flags(f,x,r))
        r=review();r['abstract_brief']='Film 0 offers an example for developing a contained drama about incompatible expectations.'
        self.assertIn('title_overlap',v.flags(f,x,r))

    def test_changed_legacy_and_manifest(self):
        m=manifest();l=legacy(m)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cache.json';d=v.run(m,l,p,'mock',call_factory([]),1,2,4,1)
            l['records']['0']['reason']='Changed reason, still a valid field.'
            with self.assertRaises(ValueError):v.run(m,l,p,'mock',call_factory([]),1,2,4,1)

    def test_failed_requests_bounded_and_retry(self):
        m=manifest();l=legacy(m,3);calls=[]
        def fail(s,p,b):calls.append(p);raise RuntimeError('mock network error')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cache.json';d=v.run(m,l,p,'mock',fail,20,3,2)
            self.assertEqual(len(calls),2);self.assertEqual(len(d['reviews']),0);self.assertEqual(len(d['attempts']),2)
            d=v.run(m,l,p,'mock',call_factory([]),20,3,4)
            self.assertEqual(len(d['reviews']),3);self.assertEqual(len(d['attempts']),3)

    def test_audit_no_missing_rows_disguised(self):
        m=manifest();l=legacy(m)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);d=v.run(m,l,p/'cache.json','mock',call_factory([]),1,1,4,1)
            report=v.audit(m,l,d,p/'audit.csv')
            with (p/'audit.csv').open() as h:rows=list(csv.DictReader(h))
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['extraction_source'],'v44_legacy');self.assertEqual(report['eligibility']['missing_extraction'],2)
            with self.assertRaises(ValueError):v.prepare(m,l,d,p/'sft')
            self.assertFalse((p/'sft').exists())

    def test_review_target_integrity(self):
        m=manifest();l=legacy(m)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cache.json';d=v.run(m,l,p,'mock',call_factory([]),1,1,4,1)
            d['reviews']['0']['target_sha256']='bad'
            with self.assertRaises(ValueError):v.check_cache(m,l,d)

    def test_stop_after_three_empty_batches(self):
        m=manifest();l=legacy(m,3)
        extra=dict(m['films'][0],film_id='3',title='Film 3',group='g3');m['films'].append(extra)
        l=legacy(m,4)
        with tempfile.TemporaryDirectory() as tmp:
            def fail(s,p,b):raise RuntimeError('mock failure')
            d=v.run(m,l,Path(tmp)/'cache.json','mock',fail,20,20,1)
            self.assertEqual(len(d['attempts']),3)

    def test_reported_usage_only(self):
        d={'attempts':[{'usage':{'input_tokens':10,'output_tokens':5,'total_tokens':15}}, {'usage':None}]}
        self.assertEqual(v.request_usage(d),dict(reported_requests=1,input_tokens=10,output_tokens=5,total_tokens=15))
