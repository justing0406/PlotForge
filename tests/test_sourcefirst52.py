# AI-generated with ChatGPT; see ATTRIBUTION.md and V52_NOTES.md.
import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from plotforge import app52, sourcefirst52 as sf
from test_app51 import FakeCatalog

class SourceFirstTests(unittest.TestCase):
    def setUp(self):
        self.calls=[]; self.ids=[]; self.bad=None
        def call(model,system,prompt,effort,budget):
            stage=prompt.split('.')[0]; data=json.loads(prompt.split('\n',1)[1]) if stage.startswith('STAGE') else None
            self.calls.append((stage,data))
            if stage=='STAGE EXTRACT':
                self.ids=list(data); value=[dict(source_id=i,device='A concrete device '+i,function='Changes the conflict',evidence=' '.join(data[i].split()[:6])) for i in self.ids]
                if self.bad=='extract':value[0]['evidence']='made up evidence not found'
            elif stage=='STAGE COMBINE':
                value=dict(mechanism='Two competing rules interact',interaction='One changes the other',contributions=[dict(source_id=i,transformation='Changed rule '+i) for i in self.ids[:2]])
                if self.bad=='combine':value['contributions'][1]['source_id']=self.ids[0]
            elif stage=='STAGE INVENT':value='Two competing rules interact in a completely new situation.'
            elif stage=='STAGE GROUNDING':
                value=dict(interaction_status='present',explanation='Both rules interact',contributions=[dict(source_id=i,status='present',premise_evidence='Two competing rules interact',explanation='Rule appears') for i in self.ids[:2]])
                if self.bad=='grounding':value['contributions'][0]['premise_evidence']='fabricated quotation'
                if self.bad=='absent':value['contributions'][0].update(status='absent',premise_evidence='')
            else:value='A direct idea.'
            return dict(status='completed',model=model,text=value if isinstance(value,str) else json.dumps(value),usage={'total_tokens':40})
        self.s=app52.Service(call=call,cap=20,index='/nonexistent/test-index',ack_source_terms=True);self.s.catalog=FakeCatalog();self.s.counts=self.s.catalog.counts()
        self.req=dict(genre='psychological thriller',brief='A unique test brief',mode='source_first',count=2,seed=51,sources=3)
    def test_order_and_isolation(self):
        r=self.s.generate(self.req)
        self.assertEqual(len(self.calls),8)
        self.assertEqual([x[0] for x in self.calls[:4]],['STAGE EXTRACT','STAGE COMBINE','STAGE INVENT','STAGE GROUNDING'])
        self.assertNotIn(self.req['brief'],json.dumps(self.calls[:2]));self.assertNotIn(self.req['genre'],json.dumps(self.calls[:2]))
        self.assertEqual(self.calls[2][1]['combination'],r['candidates'][0]['source_first']['combination'])
        self.assertTrue(all(c['source_first']['grounding']['passed'] for c in r['candidates']))
        self.assertEqual(len({f['id'] for c in r['candidates'] for f in c['sources']}),6)
        self.assertEqual([x['stage'] for x in r['events'][:4]],['extract','combine','invent','grounding'])
    def test_literal_evidence_failure(self):
        self.bad='extract';r=self.s.generate(self.req)
        self.assertEqual(len(self.calls),2);self.assertTrue(all(c['status']=='error' for c in r['candidates']))
    def test_duplicate_contribution_failure(self):
        self.bad='combine';r=self.s.generate(self.req);self.assertEqual(len(self.calls),4)
        self.assertTrue(all(c['source_first']['devices'] for c in r['candidates']))
        self.assertTrue(all(c['status']=='error' for c in r['candidates']))
    def test_grounding_failure_retains_premise(self):
        self.bad='grounding';r=self.s.generate(self.req)
        self.assertTrue(all(c['status']=='completed' and c['source_first']['grounding']['status']=='unverified' for c in r['candidates']))
    def test_grounding_absent_flag(self):
        self.bad='absent';r=self.s.generate(self.req);self.assertFalse(r['candidates'][0]['source_first']['grounding']['passed'])
    def test_budget_preflight(self):
        self.s.budget.cap=7
        with self.assertRaises(ValueError):self.s.generate(self.req)
        self.assertFalse(self.calls)
    def test_direct_unchanged(self):
        r=self.s.generate(dict(self.req,mode='direct'));self.assertEqual(len(self.calls),2);self.assertEqual(r['candidates'][0]['arm'],'direct')
    def test_http(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),app52.handler(self.s));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();url=f'http://127.0.0.1:{server.server_port}'
        try:
            with urllib.request.urlopen(url+'/') as r:self.assertIn(b'Source-first recombination',r.read())
            with urllib.request.urlopen(url+'/api/info') as r:self.assertEqual(json.load(r)['version'],'5.2.0')
            req=urllib.request.Request(url+'/api/generate',data=json.dumps(self.req).encode(),headers={'Content-Type':'application/json','X-PlotForge':'1'})
            with urllib.request.urlopen(req) as r:self.assertTrue(json.load(r)['candidates'][0]['source_first']['grounding']['passed'])
        finally:server.shutdown();server.server_close();thread.join()
