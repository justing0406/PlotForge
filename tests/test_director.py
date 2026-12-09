# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import json
import tempfile
import unittest
from pathlib import Path
from plotforge.director import run, compare, feedback, merge_notes, plot, NOTE_KEYS
from plotforge.learned_engine import Journal, BudgetReached, load_ranker
from plotforge.structural_study import RUBRIC, RATINGS, STRUCTURAL
from plotforge.diversity import FIELDS
from plotforge.multilevel import load


def story(word):return ('A '+word+' happens. ')*90

class DirectorTests(unittest.TestCase):
    def config(self,**kw):
        return dict(dict(brief='A quiet thriller',genre='psychological thriller',inspirations=[],examples=True,cards=[],count=2,rounds=2,min_rounds=1,patience=2),**kw)
    def fake(self,accept=True,stop=False,specialist='none',invalid_child=False):
        counters={'judges':0,'feedback':0,'rewrite':0}
        def call(s,p):
            notes=dict(preserve=['premise'],reject=['gimmick'],rules=['one rule'],questions=['why?'])
            if p.startswith('DIRECT BASELINE'):return story('baseline'),None
            if p.startswith('BRAINSTORM'):v=[dict(logline=f'Idea {i}',central_mechanism=f'Mechanism {i}') for i in range(2)]
            elif p.startswith('SELECT PREMISE'):v=dict(id=1,reason='Potential')
            elif p.startswith('REIMAGINE'):v=dict(partial_plot='Propose concrete beats',**notes)
            elif p.startswith('FILL GAPS'):return story('parent'),None
            elif p.startswith('DIRECTOR FEEDBACK'):
                counters['feedback']+=1
                stopping=stop and counters['feedback']>1
                v=dict(action='stop' if stopping else 'revise',feedback='Change conflict',specialist='none' if stopping else specialist,**dict(notes,questions=[] if stopping else ['why?']))
            elif p.startswith('REVISE'):return ('too short' if invalid_child else story('child'+str(counters['feedback']))),None
            elif p.startswith('COMPARE DRAFTS'):
                # Determine presentation from the actual payload so replay does not depend on counters.
                pair=json.loads(p.splitlines()[1]); child_label='A' if 'child'+str(counters['feedback']) in pair['A'] else 'B'
                # On replay use latest child numeral from both drafts.
                import re
                def newest(x):return max([int(i) for i in re.findall(r'child(\d+)',x)] or [0])
                child_label='A' if newest(pair['A'])>newest(pair['B']) else 'B'
                v=dict(winner=child_label if accept else ('B' if child_label=='A' else 'A'),reason='Specific comparison')
            elif p.startswith('SELF CRITIQUE'):return 'Improve motivation',None
            elif p.startswith(('SELF REWRITE','SELF REVISE')):return story('control'),None
            elif p.startswith('EXPAND FOR PROXY RANKER'):v=[{k:f'{k} {i}' for k in FIELDS} for i in range(2)]
            elif p.startswith(RUBRIC):v=[dict(id=i,ratings={k:7 for k in RATINGS},structural={k:6 for k in STRUCTURAL}) for i in range(2)]
            else:return 'Specialist advice',None
            return json.dumps(v),None
        return call,lambda texts:([[1.,0.] for _ in texts],None)
    def execute(self,config=None,**fake):
        with tempfile.TemporaryDirectory() as t:
            j=Journal(Path(t)/'run.json',config or self.config(),*self.fake(**fake),100)
            x=run(j); items,groups=load([j.path],'plot');self.assertEqual(len(items),len(x['archive']))
            self.assertEqual(x['director_llm_requests'],x['control_llm_requests'])
            self.assertTrue(all(250<=v['word_count']<=400 for v in x['arms'].values()))
            return x
    def test_accept(self):
        x=self.execute();self.assertEqual(x['selection']['id'],1);self.assertTrue(all(h['accepted'] for h in x['revision_history']));self.assertIn('child2',x['plot']);self.assertEqual(len(x['archive']),3);self.assertEqual(x['director_llm_requests'],12)
    def test_reject(self):
        x=self.execute(accept=False);self.assertEqual(x['plot'],x['initial_director_plot']);self.assertEqual(x['stop_reason'],'no_accepted_progress');self.assertEqual(x['notebook']['reject'],['gimmick'])
    def test_stop_and_specialist(self):
        x=self.execute(stop=True,specialist='logic');self.assertEqual(x['stop_reason'],'director_satisfied');self.assertEqual(len(x['revision_history']),1);self.assertEqual(x['revision_history'][0]['specialist_advice'],'Specialist advice')
    def test_invalid_child_preserved(self):
        x=self.execute(invalid_child=True);self.assertEqual(x['plot'],x['initial_director_plot']);self.assertTrue(all(h['error'] for h in x['revision_history']))
    def test_budget_replay(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'run.json';c=self.config();calls=self.fake();j=Journal(p,c,*calls,6)
            with self.assertRaises(BudgetReached):run(j)
            j=Journal(p,c,*calls,100);x=run(j);self.assertEqual(x['status'],'completed');self.assertEqual(len(x['requests']),24)
            j=Journal(p,c,*calls,1);run(j);self.assertEqual(j.used,0)
    def test_schema(self):
        with self.assertRaises(ValueError):feedback(dict(action='stop',feedback='ok',specialist='none',preserve=[],reject=[],rules=[],questions=['unresolved']))
    def test_optional_ranker(self):
        with tempfile.TemporaryDirectory() as t:
            r=dict(model=dict(mode='ratings',mean=[0]*5,scale=[1]*5,weights=[1,0,0,0,0],intercept=0),embedding_dimension=2,feature_config={'batch_size':2})
            j=Journal(Path(t)/'run.json',self.config(),*self.fake(),100);x=run(j,r)
            self.assertEqual(len(x['rank_trace']),2);self.assertEqual(sum(y['kind']=='embedding' for y in x['requests']),1)
            self.assertEqual(x['director_llm_requests'],x['control_llm_requests'])
