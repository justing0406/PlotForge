"""V3.3 film references and controlled creative generation. AI-generated."""
import argparse, json, os, hashlib, random
from pathlib import Path
from collections import defaultdict, Counter
from .dataset import atomic, Budget, BudgetExhausted, GENRES, briefs
from .core import Engine
from .trajectory import request, validate_rows, rate
from .diversity import FIELDS
from . import quality
from .multilevel import load

CORPUS=Path(__file__).resolve().parents[2]/'data'/'film_references.json'
STRATEGIES={
'baseline':'',
'character':'Start from two ordinary people with independently credible incompatible objectives. Derive events from their choices.',
'situation':'Start from a concrete situation that puts people under immediate pressure. No extraordinary mechanism is required.',
'consequence':'Start from an ordinary decision. Derive a sequence of unintended consequences, each changing the next available choice.',
'structure':'Use the supplied abstract narrative technique only, not source characters, events, settings or endings.',
'constraint':'Start from one practical constraint, ordinary or speculative, and explore distinct consequences without introducing arbitrary new rules.'}

def corpus(path=CORPUS):
    rows=json.loads(Path(path).read_text()); ids=set()
    for row in rows:
        if row['id'] in ids or row['genre'] not in GENRES or not row['technique'].strip(): raise ValueError('Invalid film reference')
        validate_rows([row['story']],1,FIELDS); ids.add(row['id'])
    return rows

def references(out,rows,engine=None,embed=None,model=None,embedding_model=None):
    for r in rows:
        path=Path(out)/(r['id']+'.json'); brief='Evaluate the filmmaking potential of this '+r['genre']+' film concept.'
        cfg=dict(brief=brief,genre=r['genre'],source_type='film_reference',film_id=r['id'])
        d=dict(config=cfg,concepts=[dict(id=r['id'],**r['story'])],provenance={r['id']:{k:v for k,v in r.items() if k!='story'}},complete=True)
        if path.exists():
            old=json.loads(path.read_text())
            if old['config']!=cfg or old['concepts']!=d['concepts'] or old['provenance']!=d['provenance']: raise ValueError('Reference changed: '+str(path))
            d=old
        atomic(path,d)
        if engine is not None:
            if d.get('feature_config',{}) not in ({},dict(model=model,embedding_model=embedding_model)): raise ValueError('Reference feature configuration mismatch')
            d['feature_config']=dict(model=model,embedding_model=embedding_model)
            if 'concept_ratings' not in d: d['concept_ratings']=rate(engine,brief,d['concepts'],{'scope':'unrelated concepts'}); atomic(path,d)
            if 'concept_embeddings' not in d: d['concept_embeddings']=embed([' '.join(r['story'][k] for k in FIELDS)]); atomic(path,d)

def experiment(engine,embed,out,model,embedding_model,rows,genres,strategies,count,brief_count=1):
    if not 2<=count<=12 or not 1<=brief_count<=5: raise ValueError('Invalid counts')
    for spec in [b for b in briefs() if b['genre'] in genres][:len(genres)*brief_count]:
        for strategy in strategies:
            path=Path(out)/(spec['id']+'-'+strategy+'.json')
            # Selection independent of candidate ratings. Only abstract technique enters prompt.
            options=[r for r in rows if r['genre']==spec['genre']] or rows
            selected=random.Random(spec['id']).choice(options) if strategy=='structure' else None
            cfg=dict(spec,model=model,embedding_model=embedding_model,count=count,source_type='generated',strategy=strategy,technique_id=selected['id'] if selected else None,technique=selected['technique'] if selected else None)
            d=json.loads(path.read_text()) if path.exists() else dict(config=cfg,concepts=[])
            if d['config']!=cfg: raise ValueError('Checkpoint configuration mismatch: '+str(path))
            if not d['concepts']:
                prompt='Creative brief: '+spec['brief']+'\nGenerate '+str(count)+' genuinely different movie concepts, not variants of one premise. Ordinary and speculative stories both welcome when appropriate. Each field one short sentence. Return JSON array with string fields: '+', '.join(FIELDS)
                if strategy!='baseline': prompt+='\nGeneration approach: '+STRATEGIES[strategy]+'\nAvoid novelty for novelty’s sake. Keep character incentives and consequences concrete. For ordinary stories, central_mechanism describes the ordinary situation or constraint.'
                if selected: prompt+='\nAbstract technique: '+selected['technique']
                raw=request(engine,prompt,lambda x:validate_rows(x,count,FIELDS)); d['concepts']=[dict(id=f'c{i}',**{k:r[k] for k in FIELDS}) for i,r in enumerate(raw)]; atomic(path,d)
            if 'concept_ratings' not in d: d['concept_ratings']=rate(engine,spec['brief'],d['concepts'],{'scope':'unrelated concepts'}); atomic(path,d)
            if 'concept_embeddings' not in d: d['concept_embeddings']=embed([' '.join(c[k] for k in FIELDS) for c in d['concepts']]); atomic(path,d)
            d['complete']=True; atomic(path,d); print('Completed',path,flush=True)

def report(db,items,rater=None):
    groups=defaultdict(list)
    for r,k,v,t,s,c in db.execute('SELECT * FROM quality'):
        if k in items and (rater is None or r==rater):
            i=items[k]; groups[(i.get('source_type','generated'),i.get('strategy') or 'legacy',i['genre'])].append((v,json.loads(t)))
    return [dict(source_type=source,strategy=strategy,genre=genre,n=len(vals),mean=sum(v for v,_ in vals)/len(vals),accepted=sum(v>=4 for v,_ in vals),rejected=sum(v<=2 for v,_ in vals),uncertain=sum(v==3 for v,_ in vals),acceptance_rate=sum(v>=4 for v,_ in vals)/len(vals),tags=dict(Counter(t for _,tags in vals for t in tags))) for (source,strategy,genre),vals in sorted(groups.items())]

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['references','experiment','report']); p.add_argument('--corpus',default=str(CORPUS)); p.add_argument('--out'); p.add_argument('--runs',nargs='+'); p.add_argument('--db',default='preferences/labels.sqlite3'); p.add_argument('--rater'); p.add_argument('--genres',nargs='+',choices=GENRES,default=['psychological thriller','dark comedy']); p.add_argument('--strategies',nargs='+',choices=list(STRATEGIES),default=list(STRATEGIES)); p.add_argument('--count',type=int,default=3); p.add_argument('--brief-count',type=int,default=1); p.add_argument('--max-calls',type=int,default=36); p.add_argument('--model',default=os.getenv('PLOTFORGE_MODEL')); p.add_argument('--embedding-model',default='text-embedding-3-small'); p.add_argument('--featurize',action='store_true'); a=p.parse_args()
    if a.action=='report':
        if not a.runs:p.error('--runs required')
        with quality.connect(a.db) as db: print(json.dumps(report(db,load(a.runs,'concept')[0],a.rater),indent=2))
        return
    rows=corpus(a.corpus); out=a.out or ('datasets/v33_references' if a.action=='references' else 'datasets/v33_experiment')
    if a.action=='references' and not a.featurize: references(out,rows); print('Prepared',len(rows),'unlabeled film references'); return
    if not a.model or a.max_calls<1:p.error('Set model and positive max-calls')
    from openai import OpenAI
    client=OpenAI(max_retries=0); budget=Budget(lambda s,p:client.responses.create(model=a.model,instructions=s,input=p,max_output_tokens=5000).output_text,a.max_calls)
    def embed(texts):
        if budget.used>=budget.maximum:raise BudgetExhausted('API request budget reached; resume with same command')
        budget.used+=1; result=client.embeddings.create(model=a.embedding_model,input=texts); return [x.embedding for x in sorted(result.data,key=lambda x:x.index)]
    try:
        if a.action=='references':references(out,rows,Engine(budget),embed,a.model,a.embedding_model)
        else:experiment(Engine(budget),embed,out,a.model,a.embedding_model,rows,a.genres,a.strategies,a.count,a.brief_count)
    except BudgetExhausted as e:print(e)
    finally:print('API requests attempted this invocation:',budget.used)
if __name__=='__main__':main()
