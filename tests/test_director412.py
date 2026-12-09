# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import json,tempfile,unittest
from pathlib import Path
from plotforge.director412 import CappedJournal,run,recover,clean_state,structured
from plotforge.learned_engine import BudgetReached
from plotforge.multilevel import load

N=dict(preserve=['core'],reject=['cliche'],rules=['rule'],questions=['question'])
def plot(s):return (s+' happens in a story. ')*75
def cfg(**kw):return dict(dict(brief='quiet drama',genre='drama',inspirations=[],examples=True,cards=[],count=2,rounds=2,min_rounds=1,patience=2,control_rounds=1,specialist_cap=1,total_cap=30),**kw)
def fake(s,p):
    stage=p.splitlines()[0]
    if stage=='BASELINE':return plot('baseline'),None
    if stage=='BRAINSTORM':v=['idea 1','idea 2']
    elif stage=='SELECT':v=dict(id=0,reason='potential')
    elif stage=='REIMAGINE':v=dict(partial_plot='a situation',notebook=N)
    elif stage=='FILL GAPS':return plot('parent'),None
    elif stage=='DIRECTOR':v=dict(kind='repair',changes=['change the motivation'],specialist='logic',notebook=N)
    elif stage=='SPECIALIST':return 'Focus on character motivation',None
    elif stage=='REVISE':return plot('child'),None
    elif stage=='COMPARE':
        q=json.loads(p.splitlines()[1]);v=dict(winner='A' if 'child' in q['A'] else 'B',reason='better')
    elif stage=='CONTROL CRITIQUE':return 'Improve clarity',None
    elif stage=='CONTROL REWRITE':return plot('control'),None
    else:raise AssertionError(stage)
    return json.dumps(v),None
class Tests(unittest.TestCase):
    def test_run_and_replay(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'run.json';c=cfg();j=CappedJournal(p,c,fake,None,30);x=run(j)
            self.assertEqual(x['status'],'completed');self.assertEqual([h['accepted'] for h in x['revision_history']],[True,False]);self.assertEqual(sum(r['payload'][1].startswith('SPECIALIST') for r in x['requests']),1)
            self.assertEqual(len(load([p],'plot')[0]),3)
            j=CappedJournal(p,c,lambda *_:self.fail('unexpected call'),None,1);run(j);self.assertEqual(j.used,0)
    def test_resume(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'run.json';c=cfg();j=CappedJournal(p,c,fake,None,6)
            with self.assertRaises(BudgetReached):run(j)
            j=CappedJournal(p,c,fake,None,30);self.assertEqual(run(j)['status'],'completed')
    def test_cap_across_invocations(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'run.json';c=cfg(total_cap=6)
            for n in (4,2,0):
                j=CappedJournal(p,c,fake,None,4)
                with self.assertRaises(BudgetReached):run(j)
                self.assertEqual(j.used,n)
    def test_state_bounded(self):
        x=clean_state(dict(N,reject=['x']*10+[str(i)*300 for i in range(10)]));self.assertLessEqual(len(x['reject']),6);self.assertTrue(all(len(v)<=200 for v in x['reject']))
    def test_duplicate_json(self):
        class J:
            def ask(self,*a):return '{"x":1,"x":2}'
        with self.assertRaises(ValueError):structured(J(),'s','p',lambda x:None)
    def test_recover(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'old.json';q=Path(t)/'new.json';p.write_text(json.dumps(dict(config=cfg(),drafts=[dict(plot='x')],revision_history=[],current_best='x',arms={'A':{'plot':'a'}},requests=[],attempts=[])))
            old=p.read_bytes();x=recover(p,q);self.assertEqual(x['archive'],[]);self.assertEqual(p.read_bytes(),old)
            with self.assertRaises(ValueError):recover(p,p)
    def test_excludes_length(self):
        with tempfile.TemporaryDirectory() as t:
            def f(s,p):return ('short',None) if p.startswith('CONTROL REWRITE') else fake(s,p)
            j=CappedJournal(Path(t)/'r.json',cfg(),f,None,30);x=run(j);self.assertEqual(x['arms']['B']['plot'],x['arms']['A']['plot']);self.assertEqual(len(x['archive']),2)
