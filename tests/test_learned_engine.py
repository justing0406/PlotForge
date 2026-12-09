# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import json
import tempfile
import unittest
from pathlib import Path
from plotforge.learned_engine import *
from test_planning import fixture

class LearnedTests(unittest.TestCase):
    def ranker(self):
        return dict(model=dict(mode='ratings',mean=[0]*5,scale=[1]*5,weights=[-1,0,0,0,0],intercept=.8),embedding_dimension=2,feature_config={'batch_size':2})
    def config(self):
        return dict(brief='A test brief',genre='dark comedy',count=2,keep=2,mmr_weight=.65,max_rounds=1,regenerate_below=.5,trajectory_count=2,plan_repairs=0,selection_only=False)
    def fake(self,fatal=False):
        def call(s,p):
            if p.startswith('Creative brief:') and 'Generate exactly' in p:
                result=[{k:f'{k} {i}' for k in FIELDS} for i in range(2)]
            elif p.startswith(RUBRIC):
                result=[dict(id=i,ratings={k:9-i*4 for k in RATINGS},structural={k:6 for k in STRUCTURAL}) for i in range(2)]
            elif p.startswith('V4 TRAJECTORIES'):
                result=[{k:f'{k} {i}' for k in TRAJECTORY_FIELDS} for i in range(2)]
            elif p.startswith('TRAJECTORY RANKER'):
                line=next(l for l in p.splitlines() if l.startswith('Candidates: ')); rows=json.loads(line[12:]);result={r['id']:{k:8-i for k in RATINGS} for i,r in enumerate(rows)}
            elif p.startswith('COMPACT PLAN'):result=fixture()
            elif 'Return only JSON with score' in p:result=dict(score=7,fatal=fatal,issues=[])
            else:return ('A developed plot. '+p[:100],None)
            return json.dumps(result),None
        return call,lambda texts:([[1.,0.],[0.,1.]][:len(texts)],None)
    def test_features(self):
        story={k:'one two' for k in FIELDS};s={'ratings':{k:8 for k in RATINGS},'structural':{k:7 for k in STRUCTURAL}}
        f=features(story,s,[1.,0.]);self.assertEqual(f['ratings'][:4],[.8]*4);self.assertAlmostEqual(f['ratings'][4],math.log1p(12)/5);self.assertEqual(len(f['semantic']),16);self.assertEqual(f['structural'],[.7]*8)
    def test_matched_pool_and_full(self):
        with tempfile.TemporaryDirectory() as t:
            j=Journal(Path(t)/'r.json',self.config(),*self.fake(),100);x=run(j,self.ranker())
            self.assertEqual(x['status'],'completed');self.assertEqual(len(x['pool']),2);self.assertEqual(x['arms']['B']['concept_id'],'c000');self.assertEqual(x['arms']['C']['concept_id'],'c001');self.assertEqual(x['arms']['D_same_seed']['concept_id'],'c001');self.assertEqual(len(x['development']),2);self.assertEqual(j.used,20)
    def test_resume(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'r.json';cfg=self.config();j=Journal(p,cfg,*self.fake(),4)
            with self.assertRaises(BudgetReached):run(j,self.ranker())
            self.assertEqual(j.used,4)
            j=Journal(p,cfg,*self.fake(),100);x=run(j,self.ranker());self.assertEqual(x['status'],'completed');self.assertEqual(j.used,16)
            j=Journal(p,cfg,*self.fake(),1);run(j,self.ranker());self.assertEqual(j.used,0)
    def test_fatal_not_returned(self):
        with tempfile.TemporaryDirectory() as t:
            j=Journal(Path(t)/'r.json',self.config(),*self.fake(True),100);x=run(j,self.ranker());self.assertEqual(x['status'],'partial');self.assertIsNone(x['arms']['D']['plot']);self.assertTrue(x['arms']['C']['plot']);self.assertEqual(len(x['development']),2)
    def test_same_seed_dedup(self):
        with tempfile.TemporaryDirectory() as t:
            r=self.ranker();r['model']['weights'][0]=1;cfg=self.config();cfg['selection_only']=True
            j=Journal(Path(t)/'r.json',cfg,*self.fake(),100);x=run(j,r);self.assertEqual(x['arms']['B']['plot'],x['arms']['C']['plot']);self.assertEqual(x['arm_plot_ids']['B'],x['arm_plot_ids']['C']);self.assertEqual(len(x['archive']),2)
    def test_artifact_validation(self):
        m=self.ranker()['model']; cfg=dict(version=VERSION,rubric_sha256=digest([SYSTEM,RUBRIC]),batch_size=8)
        r=dict(feature_config=cfg,projection_seed=314,projection_size=16,embedding_dimension=2,feature_names={'ratings':list(RATINGS)+['log_word_count'],'structural':list(STRUCTURAL),'semantic':[f'projection_{i}' for i in range(16)]},arms={'original_only':{'models':{'ratings':m}}})
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'m.json';p.write_text(json.dumps(r));self.assertEqual(load_ranker(p,mode='ratings')['model'],m)
            r['projection_seed']=42;p.write_text(json.dumps(r))
            with self.assertRaises(ValueError):load_ranker(p,mode='ratings')
