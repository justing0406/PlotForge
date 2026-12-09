"""V3.1 offline-resumable dataset generation (AI-generated)."""
import argparse, json, os, hashlib
from pathlib import Path
from .core import Engine, FORMAT
from .trajectory import request, validate_rows, rate, TRAJECTORY_FIELDS
from .preferences import digest
from .diversity import FIELDS as CONCEPT_FIELDS

GENRES = ('psychological horror','psychological thriller','dark comedy','absurdism','crime thriller','science fiction','surrealism','drama')
ANGLES = ('Generate original {genre} short films. Vary settings, characters and story structures.',
'Generate original {genre} short films driven by believable competing personal objectives.',
'Generate original {genre} short films in contained locations with surprising consequences.',
'Generate original {genre} short films with visual storytelling and minimal exposition.',
'Generate original {genre} short films with unusual but earned endings, avoiding familiar formulas.')

def briefs():
    # Interleave genres, so a small pilot includes every genre.
    return [dict(id=f'g{g}-b{a}',genre=genre,brief=angle.format(genre=genre)) for a,angle in enumerate(ANGLES) for g,genre in enumerate(GENRES)]

def atomic(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)); tmp.replace(path)

class BudgetExhausted(RuntimeError): pass

class Budget:
    def __init__(self,call,maximum): self.call=call; self.maximum=maximum; self.used=0
    def __call__(self,system,prompt):
        if self.used>=self.maximum: raise BudgetExhausted('API request budget reached; resume with the same command.')
        self.used+=1
        return self.call(system,prompt)

def generate(engine,embed,out,model,embedding_model,count=8,limit=40,develop=0,plots=0):
    if not 2<=count<=12 or not 1<=limit<=40 or not 0<=develop<=count or not 0<=plots<=8: raise ValueError('Invalid dataset configuration')
    out=Path(out)
    for spec in briefs()[:limit]:
        path=out/(spec['id']+'.json')
        config=dict(spec,model=model,embedding_model=embedding_model,count=count,develop=develop,plots=plots)
        d=json.loads(path.read_text()) if path.exists() else dict(config=config,concepts=[],trajectory_pools={},archive=[])
        if d['config']!=config: raise ValueError('Checkpoint configuration mismatch: '+str(path))
        def checkpoint(): atomic(path,d)
        if not d['concepts']:
            raw=request(engine,'Creative brief: '+spec['brief']+'\nGenerate '+str(count)+' genuinely different movie concepts, not variants of one premise. Ordinary and speculative stories both welcome when appropriate. Each field one short sentence. Return JSON array with string fields: '+', '.join(CONCEPT_FIELDS),lambda x:validate_rows(x,count,CONCEPT_FIELDS))
            d['concepts']=[dict(id=f'c{i}',**{k:r[k] for k in CONCEPT_FIELDS}) for i,r in enumerate(raw)]; checkpoint()
        if 'concept_ratings' not in d:
            d['concept_ratings']=rate(engine,spec['brief'],d['concepts'],{'scope':'unrelated concepts'}); checkpoint()
        if 'concept_embeddings' not in d:
            d['concept_embeddings']=embed([' '.join(c[k] for k in CONCEPT_FIELDS) for c in d['concepts']]); checkpoint()
        d['premises']=[dict(id=c['id'],logline=c['logline'],central_mechanism=c['central_mechanism']) for c in d['concepts']]; checkpoint()
        # Deterministic, rating-independent subset, not only winners.
        subset=sorted(d['premises'],key=lambda p:digest([spec['id'],p['id']]))[:develop]
        for p in subset:
            pid=p['id']; pool=d['trajectory_pools'].setdefault(pid,{})
            if 'trajectories' not in pool:
                raw=request(engine,'Brief: '+spec['brief']+'\nPremise: '+json.dumps(p)+'\nGenerate 8 distinct narrative directions, one concise sentence per field. JSON array with string fields: '+', '.join(TRAJECTORY_FIELDS),lambda x:validate_rows(x,8,TRAJECTORY_FIELDS))
                pool['trajectories']=[dict(id=f'{pid}-t{i}',**{k:r[k] for k in TRAJECTORY_FIELDS}) for i,r in enumerate(raw)]; checkpoint()
            rows=pool['trajectories']
            if 'ratings' not in pool: pool['ratings']=rate(engine,spec['brief'],rows,p); checkpoint()
            if 'embeddings' not in pool: pool['embeddings']=embed([' '.join(t[k] for k in TRAJECTORY_FIELDS) for t in rows]); checkpoint()
            for t in sorted(rows,key=lambda t:digest([spec['id'],t['id']]))[:plots]:
                entry=next((a for a in d['archive'] if a['id']==t['id']),None)
                if entry is None:
                    text=engine.ask('Brief: '+spec['brief']+'\nPremise: '+json.dumps(p)+'\nTrajectory: '+json.dumps(t)+'\n'+FORMAT)
                    entry=dict(id=t['id'],parent=pid,plot=text); d['archive'].append(entry); checkpoint()
                if 'ratings' not in entry:
                    entry['ratings']=rate(engine,spec['brief'],[dict(id=t['id'],plot=entry['plot'])],p)[t['id']]; checkpoint()
                if 'embedding' not in entry: entry['embedding']=embed([entry['plot']])[0]; checkpoint()
        d['complete']=True; checkpoint(); print('Completed',path,flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='datasets/v31'); p.add_argument('--model',default=os.getenv('PLOTFORGE_MODEL')); p.add_argument('--embedding-model',default='text-embedding-3-small'); p.add_argument('--brief-count',type=int,default=8); p.add_argument('--concept-count',type=int,default=8); p.add_argument('--develop',type=int,default=0); p.add_argument('--plots',type=int,default=0); p.add_argument('--max-calls',type=int,default=24); p.add_argument('--list-briefs',action='store_true'); a=p.parse_args()
    if a.list_briefs: print(json.dumps(briefs(),indent=2)); return
    if not a.model or a.max_calls<1: p.error('Set model and positive max-calls')
    from openai import OpenAI
    client=OpenAI(max_retries=0); budget=Budget(lambda s,p:client.responses.create(model=a.model,instructions=s,input=p,max_output_tokens=5000).output_text,a.max_calls)
    def embed(texts):
        if budget.used>=budget.maximum: raise BudgetExhausted('API request budget reached')
        budget.used+=1
        r=client.embeddings.create(model=a.embedding_model,input=texts)
        return [x.embedding for x in sorted(r.data,key=lambda x:x.index)]
    try: generate(Engine(budget),embed,a.out,a.model,a.embedding_model,a.concept_count,a.brief_count,a.develop,a.plots)
    except BudgetExhausted as e: print(e)
    finally: print('API requests attempted this invocation:',budget.used)
if __name__=='__main__': main()
