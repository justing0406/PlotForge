# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import unittest
from unittest.mock import patch
from plotforge import quality_study as s

class QualityStudyTests(unittest.TestCase):
    def fixture(self):
        rows=[]
        for g in ('a','b','c'):
            for y in (0,1):
                rows.append(dict(id=g+str(y),genre=g,brief=g,y=y,ratings=[float(y)]*5,semantic=[float(y)]*16,embedding_dimension=2,baseline=.8 if y else .4))
        return rows
    def test_fold_isolation(self):
        rows=self.fixture(); calls=[]; real=s.fit
        def record(tr,mode):
            calls.append(set(r['genre'] for r in tr));return real(tr,mode)
        with patch.object(s,'fit',side_effect=record): result=s.evaluate(rows)
        self.assertEqual(calls[:3],[{'b','c'}]*3)
        self.assertEqual(calls[3:6],[{'a','c'}]*3)
        self.assertEqual(calls[6:9],[{'a','b'}]*3)
        self.assertEqual(len({r['id'] for r in result['predictions']}),len(rows))
    def test_single_class_metrics(self):
        m=s.metrics([0,0],[.1,.2],[0,0]);self.assertIsNone(m['roc_auc']);self.assertIsNone(m['balanced_accuracy'])
    def test_train_guard(self):
        with self.assertRaises(ValueError):s.fit([self.fixture()[0]],'ratings')
    def test_serializable_scoring(self):
        import json
        rows=self.fixture();m=json.loads(json.dumps(s.fit(rows,'combined')))
        self.assertGreater(s.score(m,rows[1]),s.score(m,rows[0]))
    def test_exclude_reference_and_uncertain(self):
        items={}; ratings=[]
        for row in self.fixture():
            k=row['id'];items[k]=dict(level='concept',source_type='generated',features=row['ratings'],embedding=[.1,.2],baseline=row['baseline'],genre=row['genre'],brief=row['brief']);ratings.append(dict(item=k,rater='r',rating=4 if row['y'] else 1))
        items['ref']=dict(level='concept',source_type='film_reference');ratings.append(dict(item='ref',rater='r',rating=5))
        items['unknown']=dict(level='concept',source_type='generated');ratings.append(dict(item='unknown',rater='r',rating=3))
        rows,excluded=s.read_data(dict(items=items,ratings=ratings));self.assertEqual(len(rows),6);self.assertEqual(excluded,{'non_generated':1,'uncertain':1})
    def test_no_human_tags_as_features(self):
        row=self.fixture()[1];m=s.fit(self.fixture(),'ratings');a=s.score(m,row);row['tags']=['cinematic'];row['reason']='excellent';self.assertEqual(a,s.score(m,row))
