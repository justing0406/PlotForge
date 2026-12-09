# AI-generated with ChatGPT; see ATTRIBUTION.md and V521_NOTES.md.
"""V5.2.1 local source-first studio; V5.1 remains an unchanged comparison mode."""
import argparse
import secrets
from pathlib import Path
from urllib.parse import urlsplit
from http.server import ThreadingHTTPServer
from . import app51 as prev, app5 as old, catalog51 as cat, sourcefirst521 as sf

ASSETS=Path(__file__).resolve().parent/'web521'

class Service(prev.Service):
    def info(self):
        return super().info() | {'version':'5.2.1','source_first_calls':6}
    def generate(self,d):
        if d.get('mode')!='source_first':
            return super().generate(d)
        genre=old.check_text(d.get('genre'),80);brief=old.check_text(d.get('brief'),2000)
        count=d.get('count');seed=d.get('seed');k=d.get('sources',3)
        if seed is None:seed=secrets.randbits(32)
        if genre not in cat.GENRES or type(count)!=int or not 2<=count<=8 or type(seed)!=int or not 0<=seed<=2**32-1 or type(k)!=int or not 2<=k<=5:
            raise ValueError('Invalid generation settings')
        if not self.catalog:raise ValueError('Build the local catalog first; no fallback.')
        if not self.ack_source_terms:raise ValueError('Review and acknowledge source terms first.')
        if self.budget.cap-self.budget.used<sf.MAX_CALLS*count:raise ValueError(f'Source-first needs up to {sf.MAX_CALLS*count} calls; reduce candidate count or restart deliberately with a sufficient cap.')
        strategy=d.get('strategy','same');rating=d.get('min_rating',3.5);votes=d.get('min_votes',100)
        pool=self.catalog.pool(genre,strategy,rating,votes);groups=cat.sample(pool,count,k,seed);byid={x['id']:x for x in pool}
        out={'version':'5.2.1','brief':brief,'genre':genre,'mode':'source_first','seed':seed,'candidates':[],'events':[],'warnings':[],
             'retrieval':{'strategy':strategy,'min_rating':rating,'min_votes':votes,'sources_per_candidate':k,'eligible_films':len(pool),'source_schedule':groups,'catalog':self.catalog.report,'summary_context_words_per_source':300,'ack_source_terms':True}}
        if len(pool)<count*k:out['warnings'].append('Small pool: sources may repeat across candidates.')
        for i,ids in enumerate(groups):
            films=self.catalog.get(ids);trace={}
            c={'id':f'C{i+1}','arm':'source_first','sources':[cat.provenance(f,byid[f['id']]['match']) for f in films],'source_first':trace}
            start=len(out['events'])
            try:
                c.update(text=sf.generate(self,films,brief,genre,out['events'],trace),status='completed')
                if not trace['grounding']['passed']:out['warnings'].append(c['id']+': source influence or imitation flagged/unverified; review before selecting.')
            except Exception as exc:
                c.update(text='',status='error');trace['error']=str(exc)[:200]
                out['warnings'].append(c['id']+': source-first stopped at '+trace.get('current_stage','setup')+'; no direct fallback.')
            for e in out['events'][start:]:e['candidate']=c['id']
            out['candidates'].append(c)
        return out


def handler(service):
    class Handler(prev.handler(service)):
        def do_GET(self):
            path=urlsplit(self.path).path
            if path in ('/','/app.js','/style.css'):
                name,kind={'/':('index.html','text/html'),'/app.js':('app.js','text/javascript'),'/style.css':('style.css','text/css')}[path]
                self.send(200,(ASSETS/name).read_bytes(),kind)
            else:super().do_GET()
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8502);p.add_argument('--max-calls',type=int,default=60);p.add_argument('--index',default=cat.DEFAULT_INDEX);p.add_argument('--ack-source-terms',action='store_true');a=p.parse_args()
    if a.max_calls<1:p.error('Positive request cap required')
    s=Service(cap=a.max_calls,index=a.index,ack_source_terms=a.ack_source_terms)
    server=ThreadingHTTPServer(('127.0.0.1',a.port),handler(s));print(f'PlotForge V5.2.1: http://127.0.0.1:{a.port}/',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
