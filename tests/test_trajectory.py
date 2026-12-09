# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import json, unittest
from plotforge.core import Engine
from plotforge.trajectory import *
from test_planning import fixture

class TrajectoryTests(unittest.TestCase):
    def replay(self):
        return {'config':{'brief':'brief'},'selected_ids':['c'],'concepts':[{'id':'c','logline':'A service','central_mechanism':'Time changes','ending':'SECRET OLD ENDING','protagonist_goal':'old goal'}]}
    def test_unlock(self):
        self.assertEqual(set(unlocked_premises(self.replay(),'brief')[0]),{'id','logline','central_mechanism'})
        with self.assertRaises(ValueError): unlocked_premises(self.replay(),'other')
    def test_retry(self):
        responses=iter(['{', '[{"x":"ok"}]'])
        self.assertEqual(request(Engine(lambda *_:next(responses)),'x',lambda x:validate_rows(x,1,('x',))),[{'x':'ok'}])
    def test_duplicate(self):
        with self.assertRaises(ValueError): validate_rows([{'x':'a'},{'x':'A'}],2,('x',))
    def test_quality(self):
        self.assertAlmostEqual(quality(dict(dramatic_potential=10,originality=0,coherence=0,brief_fit=0)),.35)
    def test_pipeline(self):
        prompts=[]
        def call(_,p):
            prompts.append(p); self.assertNotIn('SECRET OLD ENDING',p)
            if p.startswith('NARRATIVE TRAJECTORIES'): return json.dumps([{k:f'{k} {i}' for k in TRAJECTORY_FIELDS} for i in range(2)])
            if p.startswith('TRAJECTORY RANKER'): return json.dumps({f'c-t{i}':{k:8-i for k in DIMENSIONS} for i in range(2)})
            if p.startswith('COMPACT PLAN'): return json.dumps(fixture())
            if p.startswith('RENDER COMPACT PLAN') or p.startswith('DIRECT TRAJECTORY'): return 'A plot.'
            return '{"score":7,"fatal":false,"issues":[]}'
        for plan in (True,False):
            result=trajectory_search(Engine(call),lambda _: [[1,0],[0,1]],'brief',replay=self.replay(),trajectory_count=2,use_plan=plan)
            self.assertEqual(result['winner']['id'],'c-t0'); self.assertEqual(result['status'],'completed'); self.assertEqual(bool(result['planning_traces']),plan)
    def test_failed_plan(self):
        p,h=compact_plan(Engine(lambda *_:'{}'),'context',1); self.assertIsNone(p);self.assertEqual(len(h),2)
    def test_repair_plan(self):
        responses=iter(['{}',json.dumps(fixture())]); p,h=compact_plan(Engine(lambda *_:next(responses)),'context',1);self.assertEqual(p,fixture());self.assertEqual(len(h),2)
    def test_fresh_retrieval(self):
        seen=[]
        class Retriever:
            def retrieve(self,q,k,r):
                seen.append(q);return [{'id':'T','film':'HIDDEN TITLE','technique':'Competing goals'}],[]
        def call(_,p):
            self.assertNotIn('HIDDEN TITLE',p)
            if p.startswith('PREMISE EXPLORATION'):
                self.assertIn('Competing goals',p);return '[{"logline":"New premise","central_mechanism":"New mechanism"}]'
            if p.startswith('NARRATIVE TRAJECTORIES'):
                self.assertIn('Competing goals',p);return json.dumps([{k:f'{k} {i}' for k in TRAJECTORY_FIELDS} for i in range(2)])
            if p.startswith('TRAJECTORY RANKER'): return json.dumps({f'premise-0-t{i}':{k:8-i for k in DIMENSIONS} for i in range(2)})
            if p.startswith('DIRECT TRAJECTORY'): return 'A plot.'
            return '{"score":7,"fatal":false,"issues":[]}'
        result=trajectory_search(Engine(call),lambda _: [[1,0],[0,1]],'brief',retriever=Retriever(),premise_count=1,trajectory_count=2,use_plan=False)
        self.assertEqual(len(seen),2);self.assertEqual(result['status'],'completed')
    def test_candidate_failure_logged(self):
        def call(_,p):
            if p.startswith('NARRATIVE TRAJECTORIES'): return json.dumps([{k:f'{k} {i}' for k in TRAJECTORY_FIELDS} for i in range(2)])
            if p.startswith('TRAJECTORY RANKER'): return json.dumps({f'c-t{i}':{k:8-i for k in DIMENSIONS} for i in range(2)})
            if p.startswith('DIRECT TRAJECTORY'): return 'A plot.'
            return '{}'
        result=trajectory_search(Engine(call),lambda _: [[1,0],[0,1]],'brief',replay=self.replay(),trajectory_count=2,use_plan=False)
        self.assertEqual(result['status'],'no_valid_candidate');self.assertIn('c-t0',result['errors']);self.assertIn('c',result['trajectory_pools'])
    def test_long_rows_accepted(self):
        validate_rows([{'x':'word '*210}],1,('x',))
    def test_recover_first_valid(self):
        prefix='PREMISE EXPLORATION. Brief: brief\n'
        source={'config':{'brief':'brief'},'calls':[{'prompt':prefix,'output':'{}'},{'prompt':prefix,'output':json.dumps([{'logline':'word '*150,'central_mechanism':'mechanism'}])},{'prompt':prefix,'output':'[{"logline":"later","central_mechanism":"later"}]'}]}
        rows,index=recover_rows(source,'PREMISE EXPLORATION',1,PREMISE_FIELDS,'brief')
        self.assertEqual(index,1);self.assertEqual(len(rows[0]['logline'].split()),150)
        with self.assertRaises(ValueError): recover_rows(source,'PREMISE EXPLORATION',1,PREMISE_FIELDS,'other')
    def test_recover_pipeline(self):
        replay=self.replay(); premise=unlocked_premises(replay,'brief')[0]
        rows=[{k:f'{k} {i}' for k in TRAJECTORY_FIELDS} for i in range(2)]
        source={'config':{'brief':'brief','method':'trajectory'},'calls':[{'prompt':'NARRATIVE TRAJECTORIES. Brief: brief\nUnlocked premise: '+compact(premise)+'\n','output':json.dumps(rows)}]}
        def call(_,p):
            self.assertFalse(p.startswith('NARRATIVE TRAJECTORIES'))
            if p.startswith('TRAJECTORY RANKER'): return json.dumps({f'c-t{i}':{k:8-i for k in DIMENSIONS} for i in range(2)})
            if p.startswith('DIRECT TRAJECTORY'): return 'A plot.'
            return '{"score":7,"fatal":false,"issues":[]}'
        result=trajectory_search(Engine(call),lambda _: [[1,0],[0,1]],'brief',replay=replay,trajectory_count=2,use_plan=False,recovery=source)
        self.assertEqual(result['recovered_call_indices'],{'c':0});self.assertEqual(result['status'],'completed')
