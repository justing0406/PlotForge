# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import json, threading, unittest, urllib.request, urllib.error
from http.server import ThreadingHTTPServer
from plotforge.app5 import Service, handler

class AppTests(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        def call(m,s,p,e,b):
            self.calls.append(p);return dict(status='completed',text='A distinct fictional premise or draft.',model=m,usage={'total_tokens':20})
        def embed(m,ts):return dict(vectors=[[1.,float(i+1)] for i in range(len(ts))],usage={'total_tokens':len(ts)})
        self.s=Service(call,embed,cap=20)
        self.request=dict(genre='psychological thriller',brief='A thriller',mode='mixed',count=4,seed=49,inspirations=[])
    def test_mixed(self):
        r=self.s.generate(self.request);self.assertEqual([x['arm'] for x in r['candidates']],['direct','recombined']*2);self.assertEqual(len(self.calls),4);self.assertEqual(len(r['candidates'][1]['sources']),2)
        self.assertNotIn('The Conversation',self.calls[1]);self.assertEqual(self.s.budget.used,4)
    def test_invalid(self):
        with self.assertRaises(ValueError):self.s.generate(dict(self.request,count=9))
        self.assertEqual(self.s.budget.used,0)
    def test_inspiration(self):
        r=self.s.generate(dict(self.request,inspirations=['F01','F02']));self.assertEqual([x['id'] for x in r['candidates'][1]['sources']],['F01','F02'])
    def test_rank(self):
        r=self.s.rank(dict(brief='A thriller',texts=['A','B','C'],critic=False));self.assertEqual(len(r['selection']['mmr']),3);self.assertEqual(len(r['similarities']),3);self.assertEqual(self.s.budget.used,1)
    def test_develop_revise(self):
        r=self.s.develop(dict(premise='Premise',brief='Brief',causal=True));self.assertIn('draft',r);self.assertTrue(r['plan_errors']);self.assertEqual(len(r['events']),4)
        rev=self.s.revise(dict(premise='Premise',draft=r['draft'],feedback='Change the ending'));self.assertIn('draft',rev)
    def test_cap(self):
        self.s.budget.cap=1;r=self.s.generate(self.request);self.assertEqual(len(self.calls),1);self.assertEqual(len(r['warnings']),3)
    def test_http(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),handler(self.s));t=threading.Thread(target=server.serve_forever,daemon=True);t.start();url='http://127.0.0.1:'+str(server.server_port)
        try:
            with urllib.request.urlopen(url+'/') as r:self.assertIn(b'PlotForge',r.read())
            with urllib.request.urlopen(url+'/api/demo') as r:self.assertTrue(json.load(r)['recorded'])
            req=urllib.request.Request(url+'/api/generate',data=json.dumps(self.request).encode(),headers={'Content-Type':'application/json','X-PlotForge':'1'})
            with urllib.request.urlopen(req) as r:self.assertEqual(len(json.load(r)['candidates']),4)
            with self.assertRaises(urllib.error.HTTPError) as e:urllib.request.urlopen(urllib.request.Request(url+'/api/generate',data=b'{}'))
            self.assertEqual(e.exception.code,403)
        finally:server.shutdown();server.server_close();t.join()
