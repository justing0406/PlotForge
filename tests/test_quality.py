# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import unittest, tempfile
from pathlib import Path
from plotforge import quality as q, preferences as p
class QualityTest(unittest.TestCase):
    def test_rejections_and_override(self):
        with tempfile.TemporaryDirectory() as d:
            db=q.connect(Path(d)/'db'); items={k:{'group':'g','genre':'h'} for k in 'abc'}
            p.save(db,'r','a','b','neither','',items); p.save(db,'r','a','c','A','',items)
            self.assertEqual(len(q.observations(db,items)),2)
            q.save(db,'r','a',4,['cinematic'],'',items)
            self.assertEqual({o['item']:o['y'] for o in q.observations(db,items)},{'a':1,'b':0})
            q.save(db,'r','b',3,[],'',items)
            self.assertEqual(len(q.observations(db,items)),1)
            self.assertEqual(q.next_item(db,'r',items),'c')
            with self.assertRaises(ValueError): q.save(db,'r','c',6,[],'',items)
    def test_no_winner_inference(self):
        with tempfile.TemporaryDirectory() as d:
            db=q.connect(Path(d)/'db'); items={k:{'group':'g'} for k in 'ab'}
            p.save(db,'r','a','b','tie','',items); self.assertEqual(q.observations(db,items),[])
    def test_training_guard(self):
        with tempfile.TemporaryDirectory() as d:
            db=q.connect(Path(d)/'db'); items={'a':{'features':[1]*5,'brief':'b'}}
            q.save(db,'r','a',1,[],'',items)
            with self.assertRaises(ValueError): q.train(db,items)
    def test_metrics(self):
        m=q.metrics([{'x':[1],'y':1},{'x':[-1],'y':0}],[1]); self.assertEqual(m['balanced_accuracy'],1)
    def test_train(self):
        with tempfile.TemporaryDirectory() as d:
            db=q.connect(Path(d)/'db'); items={}
            for b in range(5):
                for i in range(6):
                    k=f'{b}-{i}'; items[k]={'brief':str(b),'features':[i%2,0,0,0,0]}; q.save(db,'r',k,5 if i%2 else 1,[],'',items)
            model=q.train(db,items); self.assertEqual(model['test']['accuracy'],1)
