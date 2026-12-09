# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import unittest,tempfile,json
from pathlib import Path
from plotforge import cinematic44 as c, cinematic_dataset as old, preferences44 as p
from plotforge.generative44 import verify_data

def record(i=0):
    return dict(kernel=f'A group of strangers must settle an unusual disagreement numbered {i}.',premise=f'Three people gather in a borrowed house to settle an unexpected dispute about an inheritance numbered {i} before their guests arrive.',foundation=f'Use competing interpretations of an ordinary shared event to reveal incompatible objectives numbered {i}.',grounded=True,distinctive=True,brief=f'Describe a contained drama about strangers whose conflicting expectations create a difficult social situation numbered {i}.',reason='The conflict emerges from incompatible expectations.')
def manifest():
    return dict(films=[dict(film_id=str(i),title=f'Film {i}',group=f'g{i}',split=s,source_url='https://example.org',primary_genre='Drama',genres=['Drama'],summary='Fixture') for i,s in enumerate(('train','validation','test'))])
class Tests(unittest.TestCase):
    def test_schema(self):
        self.assertEqual(c.validate(json.dumps(record())),record());x=record();x['brief']='short';self.assertRaises(ValueError,c.validate,json.dumps(x))
    def test_budget_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            m=manifest();f=Path(tmp)/'cache.json';calls=[]
            def call(s,p):calls.append(p);return json.dumps(record(len(calls))),{}
            c.extract(m,f,'mock',call,1,2);d=c.extract(m,f,'mock',call,9,2);self.assertEqual(len(calls),2);self.assertEqual(len(d['records']),2)
    def test_aligned_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            m=manifest();d=dict(config=dict(version=c.VERSION,manifest_sha256=old.sha(m)),records={str(i):record(i) for i in range(3)});out=Path(tmp)/'data';c.prepare(m,d,out);verify_data(out)
            a=json.loads((out/'aligned_train.jsonl').read_text());b=json.loads((out/'generic_train.jsonl').read_text());self.assertEqual(a['messages'][1],b['messages'][1]);self.assertNotEqual(a['messages'][0],b['messages'][0])
    def test_leak(self):
        m=manifest();m['films'][1]['group']='g0';d=dict(config=dict(version=c.VERSION,manifest_sha256=old.sha(m)),records={});self.assertRaises(ValueError,c.check,m,d)
    def test_preferences(self):
        def row(idea,rating,source='human',brief='new brief'):return dict(idea=idea,rating=str(rating),rating_source=source,source_type='original',brief=brief,rater='r1')
        rows=[row('good',4.5),row('bad',1.5),row('ai',5,'ai'),row('held',5,brief='held out')];rs,report=p.pairs(rows,[dict(brief='held out')]);self.assertEqual(len(rs),1);self.assertEqual(rs[0]['chosen'],'good');self.assertFalse(report['ready_for_pilot'])
    def test_no_positive(self):
        rs,r=p.pairs([dict(idea='bad',rating='2.5',rating_source='human',source_type='original',brief='new',rater='r')],[]);self.assertEqual(rs,[])
    def test_dpo_guard(self):
        from plotforge.dpo44 import validate_pairs
        self.assertRaises(ValueError,validate_pairs,[],[])
        self.assertRaises(ValueError,validate_pairs,[dict(prompt='held',chosen='good',rejected='bad',split='train',supervision='inferred_same_rater_absolute_ratings')],[dict(brief='held')])
