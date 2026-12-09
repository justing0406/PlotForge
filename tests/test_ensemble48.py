# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from plotforge import ensemble48 as m
from plotforge import context45 as ctx


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name)
        self.rows=[dict(id='b1',genre='drama',brief='Two conflicting plans'),dict(id='b2',genre='absurdism',brief='An ordinary custom')]
        self.c=m.make_config(self.rows,4);self.calls=[]

    def tearDown(self):self.tmp.cleanup()

    def call(self,model,s,p,effort,budget):
        self.calls.append((model,s,p,effort,budget))
        if s==m.JUDGE_SYSTEM:
            items=json.loads(p.split('\n')[-1])['candidates']
            text=json.dumps([dict(id=x['id'],**{k:(x['id']+4)%11 for k in m.RATING_FIELDS}) for x in items])
        else:text=f'An anonymous movie idea {len(self.calls)}.'
        return dict(status='completed',model=model,text=text,usage=dict(input_tokens=5,output_tokens=5,total_tokens=10,output_tokens_details=dict(reasoning_tokens=0)))

    def embed(self,model,texts):
        return dict(status='completed',model=model,vectors=[[1.,float(i+1),float(i%2)] for i,_ in enumerate(texts)],usage={'total_tokens':len(texts)})

    def run_all(self):return m.run(self.c,self.p/'run.json',self.call,100)

    def csv_rows(self,review):
        with review.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

    def write_csv(self,path,rows):
        with path.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

    def test_pool_membership_and_matching(self):
        js=m.jobs(self.c);self.assertEqual(len(js),16);self.assertEqual({j['brief_id'] for j in js[:8]},{'b1'})
        for r in self.rows:
            p=m.pools(self.c,r['id']);self.assertEqual([len(v) for v in p.values()],[4,4,4]);self.assertFalse(set(p['mini'])&set(p['full']))
            self.assertEqual(len(set(p['mini'])&set(p['mixed'])),2);self.assertEqual(len(set(p['full'])&set(p['mixed'])),2)
            self.assertEqual(p,m.pools(self.c,r['id']))
        self.assertRaises(ValueError,m.make_config,self.rows,3)

    def test_resume_and_config(self):
        d=m.run(self.c,self.p/'run.json',self.call,3);self.assertEqual(len(d['attempts']),3)
        d=m.run(self.c,self.p/'run.json',self.call,13);self.assertEqual(len(d['attempts']),16);self.assertEqual(len(self.calls),16)
        m.run(self.c,self.p/'run.json',self.call,10);self.assertEqual(len(self.calls),16)
        with self.assertRaises(ValueError):m.run(m.make_config(self.rows,6),self.p/'run.json',self.call,1)

    def test_incomplete_and_snapshot_mismatch(self):
        def bad(model,*args):return dict(status='incomplete',text='partial',model=model,usage={'total_tokens':4096})
        d=m.run(self.c,self.p/'run.json',bad,16);r=m.report(d)
        self.assertEqual(r['summary']['mixed']['pool']['completed'],0);self.assertEqual(r['summary']['mixed']['pool']['hit_rate'],0)
        self.assertEqual(r['actual_generation_usage']['total_tokens'],16*4096)
        self.assertFalse(m.eligible(dict(model='a',returned_model='b',text='Idea',status='completed')))

    def test_missing_ratings_are_not_rejections(self):
        d=self.run_all();r=m.report(d)
        self.assertIsNone(r['summary']['mixed']['pool']['hit_rate']);self.assertEqual(r['summary']['mixed']['pool']['fully_observed_briefs'],0)
        with self.assertRaises(ValueError):m.validate_run(dict(config=self.c,attempts=d['attempts'][:2]),finished=True)

    def test_selection_cap_and_resume(self):
        d=self.run_all();p=self.p/'sel.json';s=m.select(d,p,self.call,self.embed,1)
        self.assertEqual(len(s['events']),1);self.assertEqual(s['selections']['b1']['status'],'partial')
        s=m.select(d,p,self.call,self.embed,3);self.assertEqual(len(s['events']),4)
        self.assertTrue(all(v['status']=='completed' for v in s['selections'].values()))
        for b,v in s['selections'].items():
            for name,ss in v['pools'].items():
                for key in ('first','top','mmr'):
                    self.assertEqual(len(ss[key]),2);self.assertTrue(set(ss[key])<=set(m.pools(self.c,b)[name]))
        before=len(self.calls);m.select(d,p,self.call,self.embed,10);self.assertEqual(len(self.calls),before)
        with self.assertRaises(ValueError):m.select(d,p,self.call,self.embed,2,keep=1)

    def test_mmr_penalizes_duplicate(self):
        ids=['a','b','c'];score={'a':.9,'b':.89,'c':.8};v={'a':[1.,0.],'b':[1.,0.],'c':[0.,1.]}
        x=m.shortlist(ids,score,v,2,.65);self.assertEqual(x['top'],['a','b']);self.assertEqual(x['mmr'],['a','c'])
        self.assertGreater(x['diversity']['mmr']['mean_cosine_distance'],x['diversity']['top']['mean_cosine_distance'])
        self.assertEqual(m.shortlist(ids,score,v,2,1)['top'],m.shortlist(ids,score,v,2,1)['mmr'])

    def test_blind_report_and_ai_exclusion(self):
        d=self.run_all();s=m.select(d,self.p/'sel.json',self.call,self.embed,4);out=self.p/'blind';self.assertEqual(m.blind(d,out),16)
        f=out/'review.csv';key=ctx.load(out/'private_key.json')['key'];rows=self.csv_rows(f)
        self.assertNotIn('source',rows[0]);self.assertNotIn('model',rows[0]);self.assertNotIn('scores',rows[0]);self.assertNotIn('candidate_id',rows[0])
        mixed=m.pools(self.c,'b1')['mixed'];target=mixed[0];other=mixed[1]
        for row in rows:
            i=key[row['review_id']];row['creative_potential']='4.5' if i==target else '2.25';row['originality']='3';row['brief_fit']='3';row['feedback']='test'
            if i==other:row.update(creative_potential='5',rating_source='ai')
        self.write_csv(f,rows);r=m.report(d,s,f,out/'private_key.json',token_budget=25)
        self.assertEqual(r['human_rated'],15);self.assertEqual(r['ai_ratings_excluded'],1)
        self.assertEqual(r['summary']['mixed']['pool']['fully_observed_briefs'],1)
        self.assertEqual(r['summary']['mixed']['pool']['hit_rate'],0)
        rows= self.csv_rows(f)
        for row in rows:
            if key[row['review_id']]==other:row.update(creative_potential='2',rating_source='human')
        self.write_csv(f,rows);r=m.report(d,s,f,out/'private_key.json',token_budget=25)
        self.assertEqual(r['summary']['mixed']['pool']['fully_observed_briefs'],2)
        self.assertEqual(r['summary']['mixed']['pool']['hit_rate'],.5);self.assertEqual(r['summary']['mixed']['pool']['mean_best_rating'],(4.5+2.25)/2)
        self.assertEqual(r['summary']['mixed']['token_replay']['attempted'],4)
        self.assertEqual(r['paired_comparisons']['mixed_vs_mini']['paired_hit_briefs'],2)
        rows[0]['text']+=' edited';self.write_csv(f,rows)
        with self.assertRaises(ValueError):m.report(d,s,f,out/'private_key.json')

    def test_budget_replay_and_spearman(self):
        ev={'a':{'usage':{'total_tokens':5}},'b':{'usage':{'total_tokens':20}},'c':{'usage':{'total_tokens':1}}}
        self.assertEqual(m.budget_prefix(['a','b','c'],ev,10),(['a'],'token_ceiling'))
        self.assertEqual(m.budget_prefix(['a','x'],ev,10),(['a'],'unknown_usage'))
        self.assertAlmostEqual(m.spearman([(1,3),(2,2),(3,1)]),-1)
        self.assertIsNone(m.spearman([(1,2),(1,3)]));self.assertAlmostEqual(m.spearman([(1,2),(1,2),(3,3)]),1)

    def test_malformed_judge_and_embedding(self):
        with self.assertRaises(ValueError):m.score_values('[{"id":0}]',1)
        with self.assertRaises(ValueError):m.vectors_ok([[0.,0.]],1)
        d=self.run_all();p=self.p/'sel.json'
        def invalid(model,*args):return dict(status='completed',model=model,text='not JSON')
        s=m.select(d,p,invalid,self.embed,4);self.assertEqual(sum(e['status']=='invalid' for e in s['events']),2)
        self.assertTrue(all(v['status']=='partial' for v in s['selections'].values()))
        s=m.select(d,p,invalid,self.embed,4);self.assertEqual(len(s['events']),4)

    def test_proxy_validation(self):
        from plotforge.diversity import FIELDS
        x=[{'text':'A woman opens a door.'}];r=dict(id=0,**{k:m.UNKNOWN for k in FIELDS if k!='logline'});r['central_mechanism']='opens a door'
        self.assertEqual(m.proxy_values(json.dumps([r]),x)[0]['logline'],x[0]['text'])
        r['ending']='She moves abroad';self.assertRaises(ValueError,m.proxy_values,json.dumps([r]),x)

    def test_legacy_ranker_integration(self):
        from plotforge.structural_study import RATINGS,STRUCTURAL,VERSION,SYSTEM,RUBRIC,digest
        from plotforge.diversity import FIELDS
        art=dict(feature_config=dict(version=VERSION,rubric_sha256=digest([SYSTEM,RUBRIC]),model=m.MINI,embedding_model=m.EMBED_MODEL,batch_size=8),projection_seed=314,projection_size=16,embedding_dimension=3,feature_names={'ratings':list(RATINGS)+['log_word_count'],'structural':list(STRUCTURAL),'semantic':[f'projection_{i}' for i in range(16)]},arms={'original_only':{'models':{'ratings':dict(mode='ratings',weights=[1,0,0,0,0],mean=[0]*5,scale=[1]*5,intercept=0)}}})
        ranker=self.p/'ranker.json';ctx.save(ranker,art)
        d=self.run_all()
        def call(model,s,p,effort,budget):
            if s==m.PROXY_SYSTEM:
                xs=json.loads(p.split('\n')[-1]);text=json.dumps([dict(id=x['id'],**{k:m.UNKNOWN for k in FIELDS if k!='logline'}) for x in xs])
            elif s==SYSTEM:
                xs=json.loads(p.split('\nConcepts:\n')[-1]);text=json.dumps([dict(id=x['id'],ratings={k:5 for k in RATINGS},structural={k:5 for k in STRUCTURAL}) for x in xs])
            else:return self.call(model,s,p,effort,budget)
            return dict(status='completed',model=model,text=text,usage={'total_tokens':15})
        s=m.select(d,self.p/'legacy.json',call,self.embed,10,ranker_path=ranker,mode='ratings');self.assertEqual(len(s['events']),10)
        for v in s['selections'].values():
            self.assertEqual(v['legacy_status'],'completed');self.assertEqual(len(v['legacy_scores']),8);self.assertTrue(all(0<=x<=1 for x in v['legacy_scores'].values()))
        self.assertIn('legacy_mmr',m.report(d,s)['summary']['mixed']['shortlists'])

    def test_develop_resume_and_human_feedback(self):
        d=self.run_all();i=d['attempts'][0]['id'];p=self.p/'dev.json'
        x=m.develop(d,i,p,self.call,max_calls=1);self.assertEqual(len(x['stages']),1)
        x=m.develop(d,i,p,self.call,max_calls=2);self.assertEqual(x['status'],'awaiting_human_feedback');self.assertEqual(len(x['stages']),3)
        prev=x['stages'][1]['text'];r=m.revise(p,self.p/'revision.json','Keep the situation; change the ending.',self.call)
        self.assertEqual(r['original_draft'],prev);self.assertFalse(r['human_approved']);self.assertEqual(r['status'],'completed')
        with self.assertRaises(ValueError):m.revise(p,self.p/'revision.json','again',self.call)


if __name__=='__main__':unittest.main()
