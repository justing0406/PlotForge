# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
"""PlotForge V5: bounded, human-directed web application. Standard-library HTTP.
Use behind HTTPS with authentication for remote demos; not a multi-tenant service.
"""
import argparse, base64, hmac, json, os, secrets, threading, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from . import recombine49 as rec, ensemble48 as ens, context45 as ctx, planning
from .diversity import parse_json, cosine

ROOT=Path(__file__).resolve().parents[2]
ASSETS=Path(__file__).resolve().parent/'web5'
GENRES=('psychological thriller','psychological horror','crime thriller','dark comedy','absurdism','science fiction','surrealism','drama','dramedy','romantic comedy','mystery','horror')
ALIASES={'horror':'psychological horror','dramedy':'dark comedy','romantic comedy':'dark comedy','mystery':'psychological thriller'}

class Budget:
    def __init__(self,cap): self.cap=cap; self.used=0; self.lock=threading.Lock()
    def take(self):
        with self.lock:
            if self.used>=self.cap: raise ValueError('Server request budget exhausted. Restart deliberately to reset.')
            self.used+=1

class Service:
    def __init__(self,call=ctx.api_call,embed=ens.embedding_call,cap=60,root=ROOT):
        self.root=Path(root); self.cards=rec.library(self.root/'data/film_references.json'); self.call=call; self.embed=embed; self.budget=Budget(cap)
        self.model=os.getenv('PLOTFORGE_APP_MODEL',rec.MINI)
    def invoke(self,system,prompt,events,budget=4096):
        self.budget.take(); start=time.monotonic(); event={'kind':'generation','model':self.model,'prompt_hash':ctx.digest([system,prompt]),'status':'started'};events.append(event)
        try:
            v=self.call(self.model,system,prompt,'none',budget);event.update(status=v.get('status'),usage=v.get('usage'),returned_model=v.get('model')); text=v.get('text','')
            if v.get('status')!='completed' or not isinstance(text,str) or not text.strip(): raise ValueError('Incomplete generation')
            return text
        except Exception as exc: event.update(status='error',error=type(exc).__name__);raise
        finally: event['seconds']=round(time.monotonic()-start,3)
    def embeddings(self,texts,events):
        self.budget.take(); t=time.monotonic(); e={'kind':'embedding','model':ens.EMBED_MODEL,'status':'started'};events.append(e)
        try:
            v=self.embed(ens.EMBED_MODEL,texts);e.update(usage=v.get('usage'));vs=ens.vectors_ok(v['vectors'],len(texts));e['status']='completed';return vs
        except Exception as exc:e.update(status='error',error=type(exc).__name__);raise
        finally:e['seconds']=round(time.monotonic()-t,3)
    def generate(self,d):
        genre=check_text(d.get('genre'),80);brief=check_text(d.get('brief'),2000);mode=d.get('mode');count=d.get('count');seed=d.get('seed',49)
        if genre not in GENRES or mode not in ('direct','recombined','mixed') or type(count)!=int or not 2<=count<=8 or type(seed)!=int or not 0<=seed<=2**32-1:raise ValueError('Invalid generation settings')
        if mode=='mixed' and count%2:raise ValueError('Mixed mode requires an even count')
        inspirations=d.get('inspirations',[]);byid={x['id']:x for x in self.cards}
        if not isinstance(inspirations,list) or len(inspirations)>2 or any(not isinstance(i,str) or i not in byid for i in inspirations) or len(set(inspirations))!=len(inspirations):raise ValueError('Select up to two distinct library inspirations')
        g=ALIASES.get(genre,genre);n=count if mode=='recombined' else count//2 if mode=='mixed' else 0
        pairs=rec.sample_devices(self.cards,g,n,seed) if n else []
        for j,p in enumerate(pairs):
            if len(inspirations)==2:pairs[j]=inspirations[:]
            elif inspirations:
                other=next((i for i in p if i!=inspirations[0]),None);pairs[j]=[inspirations[0],other]
        out={'version':'5.0','brief':brief,'genre':genre,'mode':mode,'seed':seed,'candidates':[],'events':[],'warnings':[]}
        for i in range(count):
            use=mode=='recombined' or (mode=='mixed' and i%2==1);ids=pairs[i if mode=='recombined' else i//2] if use else []
            s,p=rec.make_prompt(brief,[byid[x] for x in ids]);c={'id':f'C{i+1}','arm':'recombined' if use else 'direct','sources':[byid[x] for x in ids]}
            try:c.update(text=self.invoke(s,p,out['events']),status='completed')
            except Exception:c.update(text='',status='error');out['warnings'].append(f'{c["id"]}: generation failed or budget exhausted')
            out['candidates'].append(c)
        return out
    def rank(self,d):
        texts=d.get('texts');brief=check_text(d.get('brief'),2000);weight=d.get('weight',.65)
        if not isinstance(texts,list) or not 2<=len(texts)<=8 or type(weight) not in (float,int) or not 0<=weight<=1:raise ValueError('Invalid ranking settings')
        texts=[check_text(t,6000) for t in texts];events=[];out={'events':events,'warnings':[]}
        try:
            v=self.embeddings(texts+[x['reference'] for x in self.cards],events);vs=v[:len(texts)];refs=v[len(texts):]
            out['similarities']=[max(({'source':c['title'],'cosine':cosine(a,b)} for c,b in zip(self.cards,refs)),key=lambda x:x['cosine']) for a in vs]
            for row in out['similarities']:row['flag']=row['cosine']>=.85
            out['diversity']=ens.diversity(vs)
        except Exception:out['warnings'].append('Embedding step failed; no diversity ranking available');return out
        scores=[.5]*len(texts);out['score_source']='uniform (diversity only)'
        if d.get('critic') is True:
            try:
                raw=self.invoke(ens.JUDGE_SYSTEM,ens.JUDGE_RUBRIC+'\n'+json.dumps({'brief':brief,'ideas':[{'id':i,'text':t} for i,t in enumerate(texts)]}),events)
                out['critic_scores']=ens.score_values(raw,len(texts));scores=[ens.score_critic(x) for x in out['critic_scores']];out['score_source']='unvalidated AI critic'
            except Exception:out['warnings'].append('Critic failed; using uniform quality scores')
        ids=list(range(len(texts)));out['selection']=ens.shortlist(ids,dict(zip(ids,scores)),dict(zip(ids,vs)),min(3,len(ids)),weight);return out
    def develop(self,d):
        premise=check_text(d.get('premise'),6000);brief=check_text(d.get('brief'),2000);direction=check_text(d.get('direction',''),2000,True)
        from .director import POLICY,WRITER
        events=[];out={'events':events,'warnings':[]};seed=json.dumps({'premise':premise,'brief':brief,'direction':direction},ensure_ascii=False)
        try:
            out['proposal']=self.invoke(POLICY,'Preserve the selected invention. Propose a partial story and concrete dramatic choices. 150–250 words.\n'+seed,events)
            if d.get('causal') is True:
                try:
                    raw=self.invoke(POLICY,planning.SCHEMA+'\n'+seed+'\nProposal: '+out['proposal'],events,8192);plan=parse_json(raw);errors=planning.validate_plan(plan);out.update(plan=plan,plan_errors=errors)
                except Exception:out['plan_errors']=['Plan generation or parsing failed']
            plan_context=json.dumps(out['plan']) if 'plan' in out and not out['plan_errors'] else ''
            out['draft']=self.invoke(WRITER,'Write a complete 350–500 word film treatment with an earned ending. Preserve the defining premise and human direction.\n'+seed+'\nProposal: '+out['proposal']+'\nValidated structural plan (if available): '+plan_context,events,8192)
            out['critique']=self.invoke(POLICY,'Identify at most three concrete creative or causal improvements. Do not rewrite.\n'+seed+'\nDraft: '+out['draft'],events)
        except Exception:out['warnings'].append('Development stopped at a failed stage; completed stages retained.')
        return out
    def revise(self,d):
        premise=check_text(d.get('premise'),6000);draft=check_text(d.get('draft'),16000);feedback=check_text(d.get('feedback'),3000)
        from .director import WRITER
        events=[];out={'events':events,'warnings':[]}
        try:out['draft']=self.invoke(WRITER,'Revise the film following human feedback. Preserve the premise unless explicitly changed. Return a complete treatment.\n'+json.dumps({'premise':premise,'draft':draft,'feedback':feedback}),events,8192)
        except Exception:out['warnings'].append('Revision failed; retain previous draft.')
        return out

def check_text(v,n,empty=False):
    if not isinstance(v,str) or len(v)>n or (not empty and not v.strip()):raise ValueError('Missing or oversized text')
    return v.strip()

def handler(service,password=''):
    class Handler(BaseHTTPRequestHandler):
        def authenticated(self):
            if not password:return True
            expected='Basic '+base64.b64encode(('plotforge:'+password).encode()).decode()
            if hmac.compare_digest(self.headers.get('Authorization',''),expected):return True
            self.send_response(401);self.send_header('WWW-Authenticate','Basic realm="PlotForge"');self.end_headers();return False
        def send(self,status,data,kind='application/json'):
            b=json.dumps(data,ensure_ascii=False).encode() if kind=='application/json' else data
            self.send_response(status);self.send_header('Content-Type',kind+'; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'; base-uri 'none'");self.end_headers();self.wfile.write(b)
        def do_GET(self):
            if not self.authenticated():return
            if self.path in ('/','/app.js','/style.css'):
                name,kind={'/':('index.html','text/html'),'/app.js':('app.js','text/javascript'),'/style.css':('style.css','text/css')}[self.path];self.send(200,(ASSETS/name).read_bytes(),kind)
            elif self.path=='/api/info':self.send(200,{'genres':GENRES,'cards':service.cards,'model':service.model,'remaining':service.budget.cap-service.budget.used,'research':ctx.load(service.root/'data/v5_research.json')})
            elif self.path=='/api/demo':self.send(200,ctx.load(service.root/'data/v5_demo.json'))
            elif self.path=='/health':self.send(200,{'status':'ok'})
            else:self.send(404,{'error':'Not found'})
        def do_POST(self):
            if not self.authenticated():return
            if self.headers.get('X-PlotForge')!='1' or self.headers.get('Content-Type','').split(';')[0]!='application/json':self.send(403,{'error':'Invalid request'});return
            routes={'/api/generate':service.generate,'/api/rank':service.rank,'/api/develop':service.develop,'/api/revise':service.revise}
            if self.path not in routes:self.send(404,{'error':'Not found'});return
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=100000:raise ValueError('Invalid request size')
                d=json.loads(self.rfile.read(n));
                if not isinstance(d,dict):raise ValueError('Expected JSON object')
                self.send(200,routes[self.path](d))
            except ValueError as e:self.send(400,{'error':str(e)[:200]})
            except Exception:self.send(500,{'error':'Request failed; check local server configuration.'})
        def log_message(self,fmt,*args):pass
    return Handler

def main():
    p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=int(os.getenv('PORT','8501')));p.add_argument('--max-calls',type=int,default=60);a=p.parse_args();password=os.getenv('PLOTFORGE_APP_PASSWORD','')
    if a.max_calls<1:p.error('Positive call cap required')
    if a.host not in ('127.0.0.1','localhost','::1') and len(password)<12:p.error('Remote binding requires PLOTFORGE_APP_PASSWORD of at least 12 characters and HTTPS proxy')
    s=ThreadingHTTPServer((a.host,a.port),handler(Service(cap=a.max_calls),password));print(f'PlotForge: http://{a.host}:{a.port}',flush=True);s.serve_forever()
if __name__=='__main__':main()
