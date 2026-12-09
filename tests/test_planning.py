"""AI-generated offline tests for V2.2."""
import copy
import json
import unittest
from plotforge.core import Engine
from plotforge.planning import validate_plan, develop_plan, planned
from plotforge.diversity import FIELDS


def fixture():
    return dict(characters=[dict(id='P',goal='Finish work',motivation='Keep job',stakes='Rent')],
                protagonist='P',world_rules=[dict(id='R',rule='Time pauses',limit='One minute')],
                beats=[dict(id=i,event=f'Event {i}',caused_by=[i-1] if i>1 else [],character='P',
                            goal='Finish work',decision='Act',motivation='Keep job',consequence='Change',
                            rules_used=['R'],audience_learns='New fact') for i in range(1,6)],
                climax=5,presentation_order=[2,1,3,4,5],
                setups=[dict(description='An object',introduced=1,payoff=5,intentional_open=False)],
                intentional_mysteries=[])


def review(score=8,severity=None):
    return json.dumps(dict(score=score,issues=[dict(severity=severity,evidence='Beat 4',repair='Change choice')] if severity else []))


class TestPlanning(unittest.TestCase):
    def test_valid_nonlinear_presentation(self):
        self.assertEqual(validate_plan(fixture()),[])
    def test_invalid_dependencies(self):
        for deps in ([99],[3],[4],[]):
            p=fixture();p['beats'][2]['caused_by']=deps
            self.assertTrue(validate_plan(p))
    def test_invalid_references(self):
        for field,value in [('character','X'),('rules_used',['X']),('id',1)]:
            p=fixture();p['beats'][1][field]=value
            self.assertTrue(validate_plan(p))
    def test_setup_and_presentation(self):
        p=fixture();p['setups'][0]['payoff']=None
        self.assertTrue(validate_plan(p));p['setups'][0]['intentional_open']=True
        self.assertEqual(validate_plan(p),[])
        p['presentation_order']=[1,1,3,4,5];self.assertTrue(validate_plan(p))
    def test_malformed_inputs(self):
        for key,value in [('beats',[{}]),('protagonist',[]),('climax',{}),('world_rules',None),('presentation_order',[{}])]:
            p=fixture();p[key]=value;self.assertTrue(validate_plan(p))
    def test_repair_invalid_plan(self):
        p=fixture();p['beats'][2]['caused_by']=[99]
        responses=iter([json.dumps(p),json.dumps(fixture()),review()])
        best,history=develop_plan(Engine(lambda *_:next(responses)),'brief',{},1)
        self.assertEqual(best['attempt'],1);self.assertTrue(history[0]['structural_errors'])
        self.assertIsNone(history[0]['review'])
    def test_parent_survives_regression(self):
        responses=iter([json.dumps(fixture()),review(7,'major'),json.dumps(fixture()),review(9,'critical')])
        best,history=develop_plan(Engine(lambda *_:next(responses)),'brief',{},1)
        self.assertEqual(best['attempt'],0);self.assertEqual(len(history),2)
    def test_no_repair(self):
        responses=iter([json.dumps(fixture()),review(7,'major')])
        best,history=develop_plan(Engine(lambda *_:next(responses)),'brief',{},0)
        self.assertEqual(len(history),1);self.assertEqual(best['attempt'],0)
    def test_replay_and_failure(self):
        pool=dict(config={'brief':'brief'},trope_predictions=[],concepts=[dict(id='c',**{k:'x' for k in FIELDS})],
                  concept_ratings={'c':8},concept_embeddings=[[1]],selection_trace=[],selected_ids=['c'],diversity={})
        calls=[]
        def mock(system,prompt):
            calls.append(prompt)
            if prompt.startswith('STORY ARCHITECT'): return json.dumps(fixture())
            if prompt.startswith('DRAMATIC REVIEW'): return review()
            if prompt.startswith('RENDER PLAN'): return 'A fictional plot.'
            if 'Return only JSON with score' in prompt: return '{"score":8,"fatal":false,"issues":[]}'
            raise AssertionError(prompt)
        def no_embed(_): raise AssertionError('Replay must not embed')
        result=planned(Engine(mock),no_embed,'brief',replay=pool)
        self.assertEqual(len(calls),6);self.assertEqual(result['winner']['id'],'c');self.assertTrue(result['quality_gate_passed'])
        failed=planned(Engine(lambda *_:'{}'),no_embed,'brief',repair_rounds=0,replay=pool)
        self.assertIsNone(failed['winner']);self.assertFalse(failed['quality_gate_passed'])
        self.assertEqual(failed['status'],'no_valid_plan')
    def test_fresh_pool(self):
        def mock(system,prompt):
            if 'Predict 5' in prompt: return json.dumps(['a','b','c','d','e'])
            if 'Generate exactly' in prompt: return json.dumps([{k:f'{k} {i}' for k in FIELDS} for i in range(2)])
            if 'Evaluate each concept' in prompt: return '{"concept-0":8,"concept-1":7}'
            if prompt.startswith('STORY ARCHITECT'): return json.dumps(fixture())
            if prompt.startswith('DRAMATIC REVIEW'): return review()
            if prompt.startswith('RENDER PLAN'): return 'A fictional plot.'
            if 'Return only JSON with score' in prompt: return '{"score":8,"fatal":false,"issues":[]}'
            raise AssertionError(prompt)
        result=planned(Engine(mock),lambda _: [[1,0],[0,1]],'brief',count=2,keep=1)
        self.assertEqual(result['structural_pass_count'],1);self.assertFalse(result['replayed_pool'])
