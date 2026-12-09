# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import unittest,tempfile,json
from pathlib import Path
from plotforge.filmstudy import corpus,references,experiment,report,STRATEGIES
from plotforge.multilevel import load
from plotforge.core import Engine
from plotforge.dataset import Budget,BudgetExhausted
from plotforge.diversity import FIELDS
from plotforge.trajectory import DIMENSIONS
from plotforge import quality

class FilmStudyTests(unittest.TestCase):
    def test_reference_corpus(self):
        rows=corpus(); self.assertEqual(len(rows),16); self.assertEqual(len({r['genre'] for r in rows}),8)
        self.assertTrue(all('verification' in r for r in rows))
    def test_reference_identity_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows=corpus()[:1]; references(tmp,rows); paths=list(Path(tmp).glob('*.json')); items,_=load(paths,'concept'); key=next(iter(items)); self.assertIsNone(items[key]['features']); self.assertEqual(items[key]['source_type'],'film_reference')
            db=quality.connect(':memory:')
            try:
                quality.save(db,'p',key,4,['recognized existing film'],'',items)
                self.assertEqual(quality.stats(db,items)['positive'],1)
                with self.assertRaisesRegex(ValueError,'lack features'):quality.train(db,items)
                references(tmp,rows,Engine(lambda s,p:json.dumps({rows[0]['id']:{k:7 for k in DIMENSIONS}})),lambda texts:[[1.,2.] for _ in texts],'mock','mock')
                new,_=load(paths,'concept'); self.assertEqual(set(items),set(new)); self.assertIsNotNone(new[key]['features']); self.assertEqual(quality.stats(db,new)['positive'],1)
                self.assertEqual(report(db,new)[0]['accepted'],1)
            finally:db.close()
    def test_experiment_resume_and_matching(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls=[]
            def call(s,p):
                calls.append(p)
                if p.startswith('Creative brief:'): return json.dumps([{k:f'{k} {len(calls)} {i}' for k in FIELDS} for i in range(2)])
                return json.dumps({f'c{i}':{k:7 for k in DIMENSIONS} for i in range(2)})
            args=(lambda texts:[[1.,2.] for _ in texts],tmp,'mock','mock',corpus(),['psychological thriller'],['baseline','structure'],2)
            with self.assertRaises(BudgetExhausted):experiment(Engine(Budget(call,1)),*args)
            experiment(Engine(call),*args)
            paths=list(Path(tmp).glob('*.json')); items,groups=load(paths,'concept'); self.assertEqual(len(items),4); self.assertEqual(len(groups),1); self.assertEqual(len(calls),4)
            self.assertEqual({i['strategy'] for i in items.values()},{'baseline','structure'})
            structure=next(p for p in calls if 'Abstract technique:' in p); self.assertNotIn('The Conversation',structure); self.assertNotIn('Rear Window',structure)
            experiment(Engine(lambda s,p:self.fail('Completed request repeated')),*args)
    def test_no_automatic_reference_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            references(tmp,corpus()); items,_=load(Path(tmp).glob('*.json'),'concept'); db=quality.connect(':memory:')
            try:self.assertEqual(quality.stats(db,items)['binary_observations'],0)
            finally:db.close()
