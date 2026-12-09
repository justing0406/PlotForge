# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from plotforge import app51, catalog51 as cat

class FakeCatalog:
    report={'version':'5.1.0','indexed':1000}
    def counts(self):return {g:50 for g in cat.GENRES}
    def pool(self,genre,strategy,rating,votes):return [{'id':str(i),'match':'CMU genre: '+genre} for i in range(50)]
    def get(self,ids):return [dict(id=i,movie_id=i,title='Title '+i,year=2001,cmu_genres=['Psychological thriller'],ml_genres=['Thriller'],tags={},mean_rating=4.,votes=500,summary_hash=i,summary=('Source context '+i+' ')*120) for i in ids]

class App51Tests(unittest.TestCase):
    def setUp(self):
        self.calls=[];self.embeds=[]
        def call(m,s,p,e,b):self.calls.append(p);return dict(status='completed',text='An original dramatic premise.',model=m,usage={'total_tokens':40})
        def embed(m,ts):self.embeds.append(ts);return dict(vectors=[[1.,float(i+1)] for i in range(len(ts))],usage={'total_tokens':len(ts)})
        self.s=app51.Service(call,embed,cap=20,index='/nonexistent/test-index',ack_source_terms=True);self.s.catalog=FakeCatalog();self.s.counts=self.s.catalog.counts()
        self.req=dict(genre='psychological thriller',brief='Make a thriller',mode='recombined',count=4,seed=51,sources=3)
    def test_batch_sampling(self):
        d=self.s.generate(self.req);self.assertEqual(len(self.calls),4);self.assertEqual(len({x['id'] for c in d['candidates'] for x in c['sources']}),12);self.assertEqual(d['retrieval']['eligible_films'],50);self.assertEqual(d['seed'],51)
        self.assertIn('summary_excerpt',self.calls[0]);self.assertNotIn('Title ',self.calls[0]);self.assertNotIn('summary',d['candidates'][0]['sources'][0]);self.assertTrue(all(c['status']=='completed' for c in d['candidates']))
    def test_fresh_seed_and_mixed(self):
        with patch('plotforge.app51.secrets.randbits',side_effect=[100,101]):
            a=self.s.generate(dict(self.req,seed=None,mode='mixed'));b=self.s.generate(dict(self.req,seed=None,mode='mixed'))
        self.assertEqual(a['seed'],100);self.assertEqual(b['seed'],101);self.assertNotEqual(a['retrieval']['source_schedule'],b['retrieval']['source_schedule']);self.assertEqual(a['candidates'][0]['sources'],[]);self.assertEqual(len(a['candidates'][1]['sources']),3)
    def test_missing_catalog_no_fallback(self):
        self.s.catalog=None
        with self.assertRaises(ValueError):self.s.generate(self.req)
        self.assertEqual(self.s.budget.used,0);self.assertEqual(len(self.s.generate(dict(self.req,mode='direct'))['candidates']),4)
    def test_acknowledgement(self):
        self.s.ack_source_terms=False
        with self.assertRaises(ValueError):self.s.generate(self.req)
        self.assertEqual(self.s.budget.used,0)
    def test_ranking_scope(self):
        r=self.s.rank({'texts':['A','B'],'brief':'Make a thriller','source_ids':['1','2']});self.assertEqual(len(self.embeds[0]),4);self.assertEqual(len(r['similarities']),2);self.assertIn('2 sampled source excerpts',r['reference_scope'])
        r=self.s.rank({'texts':['A','B'],'brief':'Make a thriller'});self.assertNotIn('similarities',r);self.assertEqual(len(self.embeds[1]),2)
    def test_http(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),app51.handler(self.s));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();url=f'http://127.0.0.1:{server.server_port}'
        try:
            with urllib.request.urlopen(url+'/?test=1') as r:self.assertIn(b'Same genre only',r.read())
            with urllib.request.urlopen(url+'/api/info') as r:self.assertEqual(json.load(r)['catalog']['indexed'],1000)
            with urllib.request.urlopen(url+'/api/catalog?genre=psychological+thriller') as r:self.assertEqual(json.load(r)['eligible'],50)
            with urllib.request.urlopen(url+'/api/demo') as r:self.assertTrue(json.load(r)['recorded'])
            req=urllib.request.Request(url+'/api/generate',data=json.dumps(self.req).encode(),headers={'Content-Type':'application/json','X-PlotForge':'1'})
            with urllib.request.urlopen(req) as r:self.assertEqual(len(json.load(r)['candidates']),4)
        finally:server.shutdown();server.server_close();thread.join()
