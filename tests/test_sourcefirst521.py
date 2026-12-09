# AI-generated with ChatGPT; see ATTRIBUTION.md and V521_NOTES.md.
import json
import unittest
from plotforge import app521, sourcefirst521 as sf
from test_app51 import FakeCatalog

class HotfixTests(unittest.TestCase):
    def setUp(self):
        self.calls=[];self.ids=[];self.fault=None;self.failed=False
        def call(model,system,prompt,effort,budget):
            stage=prompt.split('.')[0]; data=json.loads(prompt.split('\n',1)[1]); self.calls.append((stage,data))
            if stage=='STAGE EXTRACT':
                self.ids=list(data)
                value=[dict(source_id=i,device='Concrete device '+i,function='Changes the conflict',principle='Abstract rule '+i,avoid='Original setting '+i,evidence_ids=['S1']) for i in self.ids]
                if self.fault=='persistent' or (self.fault=='invalid_id' and not self.failed):value[0]['evidence_ids']=['S999'];self.failed=True
            elif stage=='STAGE COMBINE':
                value=dict(mechanism='Rules interact',interaction='One changes the other',contributions=[dict(source_id=i,transformation='Changed rule '+i) for i in self.ids[:2]])
            elif stage=='STAGE INVENT':value='Two competing rules interact in a new situation.'
            else:
                value=dict(interaction_status='present',explanation='Rules interact',contributions=[dict(source_id=i,status='present',evidence_ids=['S1'],explanation='Rule appears') for i in self.ids[:2]],imitation_checks=[dict(source_id=i,status='distinct',explanation='New setup') for i in self.ids])
                if self.fault=='copy' and not self.failed:value['imitation_checks'][0]['status']='dominant_copy';self.failed=True
                if self.fault=='persistent_copy':value['imitation_checks'][0]['status']='dominant_copy'
                if self.fault=='bad_verify':value['contributions'][0]['evidence_ids']=['S999']
            return dict(status='completed',model=model,text=value if isinstance(value,str) else json.dumps(value),usage={'total_tokens':40})
        self.s=app521.Service(call=call,cap=20,index='/nonexistent/test-index',ack_source_terms=True);self.s.catalog=FakeCatalog();self.s.counts=self.s.catalog.counts()
        self.req=dict(genre='psychological thriller',brief='Unique test brief',mode='source_first',count=2,seed=51,sources=3)
    def test_segments(self):
        self.assertEqual(sf.segments('One sentence. Two sentences!'),{'S1':'One sentence.','S2':'Two sentences!'})
        self.assertEqual(len(sf.segments('word '*121)),3)
    def test_normal(self):
        r=self.s.generate(self.req);self.assertEqual(len(self.calls),8);self.assertTrue(all(c['source_first']['grounding']['passed'] for c in r['candidates']))
        self.assertNotIn(self.req['brief'],json.dumps(self.calls[:2]));self.assertNotIn('Concrete device',json.dumps(self.calls[1]));self.assertNotIn('Original setting',json.dumps(self.calls[1]))
        self.assertEqual(self.calls[2][1]['combination'],r['candidates'][0]['source_first']['combination'])
    def test_recover_id(self):
        self.fault='invalid_id';r=self.s.generate(self.req);self.assertEqual(len(self.calls),9);self.assertTrue(r['candidates'][0]['source_first']['grounding']['passed']);self.assertEqual(r['events'][1]['stage'],'extract_retry')
    def test_persistent_invalid(self):
        self.fault='persistent';r=self.s.generate(self.req);self.assertEqual(len(self.calls),4);self.assertTrue(all(c['status']=='error' for c in r['candidates']))
    def test_repair_copy(self):
        self.fault='copy';r=self.s.generate(self.req);t=r['candidates'][0]['source_first'];self.assertEqual(len(self.calls),10);self.assertFalse(t['original_grounding']['passed']);self.assertTrue(t['grounding']['passed']);self.assertEqual(self.calls[4][1]['combination'],t['combination'])
    def test_persistent_copy(self):
        self.fault='persistent_copy';r=self.s.generate(self.req);self.assertEqual(len(self.calls),12);self.assertTrue(all(not c['source_first']['grounding']['passed'] for c in r['candidates']));self.assertEqual(len(r['warnings']),2)
    def test_bad_verification(self):
        self.fault='bad_verify';r=self.s.generate(self.req);self.assertEqual(len(self.calls),10);self.assertTrue(all(c['status']=='completed' and c['source_first']['grounding']['status']=='unverified' for c in r['candidates']))
    def test_budget(self):
        self.s.budget.cap=11
        with self.assertRaises(ValueError):self.s.generate(self.req)
        self.assertEqual(len(self.calls),0)
