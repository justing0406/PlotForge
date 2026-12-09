"""AI-generated offline tests."""
import json
import unittest
from plotforge.core import Engine
from plotforge.diversity import select_mmr, diversity, explore, FIELDS

class TestDiversity(unittest.TestCase):
    def test_mmr(self):
        scores=[.9,.85,.8]; vectors=[[1,0],[1,0],[0,1]]
        self.assertEqual(select_mmr(scores,vectors,2,.65)[0],[0,2])
        self.assertEqual(select_mmr(scores,vectors,2,1)[0],[0,1])
    def test_metrics(self):
        self.assertEqual(diversity([[1,0],[0,1]])['mean_cosine_distance'],1)
        self.assertIsNone(diversity([[1,0]])['mean_cosine_distance'])
    def test_invalid(self):
        with self.assertRaises(ValueError): select_mmr([.5],[[1]],2)
    def test_pipeline_and_switches(self):
        for use_tropes in (True,False):
            for use_mmr in (True,False):
                calls=[]
                def mock(system,prompt):
                    calls.append(prompt)
                    if 'Predict 5' in prompt: return json.dumps(['a','b','c','d','e'])
                    if 'Generate exactly' in prompt: return json.dumps([{k:f'{k} {i}' for k in FIELDS} for i in range(3)])
                    if 'Evaluate each concept' in prompt: return json.dumps({'concept-0':9,'concept-1':8,'concept-2':7})
                    if 'Return only JSON with score' in prompt: return '{"score": 8, "fatal": false, "issues": []}'
                    return 'A fictional plot.'
                result=explore(Engine(mock),lambda _: [[1,0],[1,0],[0,1]],'brief',3,2,.5,use_tropes,use_mmr)
                self.assertEqual(result['selected_ids'],['concept-0','concept-2' if use_mmr else 'concept-1'])
                self.assertEqual(len(calls),10+int(use_tropes))
                self.assertEqual(bool(result['trope_predictions']),use_tropes)
                self.assertEqual(len(result['archive']),2)
