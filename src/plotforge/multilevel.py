"""V3.1 multi-level dataset adapter and independent rankers (AI-generated)."""
import argparse,json,math,random,itertools
from pathlib import Path
from . import preferences as v3
from .diversity import FIELDS as CONCEPT_FIELDS

LEVELS=('concept','trajectory','plot')
def load(paths,level):
    items={}; groups={}
    for path in paths:
        d=json.loads(Path(path).read_text()); cfg=d['config']; brief=cfg['brief']; genre=cfg.get('genre', 'psychological horror' if 'motel' in brief.lower() else 'psychological thriller' if 'company' in brief.lower() else 'other')
        def add(story,rating,group,premise,source_id,embedding=None,key=None):
            key=key or v3.digest([level,group,story]); words=sum(len(s.split()) for s in story.values()); item=dict(id=key,group=group,brief=brief,genre=genre,level=level,premise=premise,story=story,rating=rating,features=[rating[k]/10 for k in v3.DIMS]+[math.log1p(words)/5] if rating else None,baseline=v3.baseline(rating) if rating else None,source=str(path),trajectory_id=source_id,embedding=embedding)
            item.update(source_type=cfg.get('source_type','generated'),strategy=cfg.get('strategy'),provenance=d.get('provenance',{}).get(source_id))
            if key in items and items[key]['rating']!=rating: raise ValueError('Conflicting ratings for '+key)
            items.setdefault(key,item); groups.setdefault(group,set()).add(key)
        if level=='concept':
            ratings=d.get('concept_ratings',{}); vectors=d.get('concept_embeddings',[])
            for i,c in enumerate(d.get('concepts',[])):
                if (c['id'] not in ratings or not isinstance(ratings[c['id']],dict)) and cfg.get('source_type')!='film_reference': continue
                add({k:c[k] for k in CONCEPT_FIELDS},ratings.get(c['id']),v3.digest([level,brief]),None,c['id'],vectors[i] if i<len(vectors) else None)
        elif level=='trajectory':
            if not d.get('trajectory_pools'): continue
            # Preserve exact V3 IDs so existing labels remain usable.
            premises={p['id']:p for p in d['premises']}
            for pid,pool in d['trajectory_pools'].items():
                if 'ratings' not in pool: continue
                premise={k:premises[pid][k] for k in ('logline','central_mechanism')}; group=v3.digest([brief,premise]); vectors=pool.get('embeddings',[])
                for i,t in enumerate(pool['trajectories']):
                    story={k:t[k] for k in v3.FIELDS}; add(story,pool['ratings'][t['id']],group,premise,t['id'],vectors[i] if i<len(vectors) else None,v3.digest([group,story]))
        else:
            for row in d.get('archive',[]):
                # Same brief, distinct fully developed plots; no mixing with concept/trajectory labels.
                rating=row.get('ratings'); reviews=row.get('reviews',{})
                if not rating and all(k in reviews for k in ('logic','originality','viewer')): rating=None # different rubric; annotation only
                add({'plot':row['plot']},rating,v3.digest([level,brief]),None,row['id'],row.get('embedding'))
    return items,{g:sorted(ids) for g,ids in groups.items() if len(ids)>1}

def balanced_pair(db,rater,items,groups,seed=None):
    seen={r[0] for r in db.execute('SELECT pair FROM judgments WHERE rater=?',(rater,))}; counts=dict(db.execute('SELECT pair,COUNT(*) FROM judgments GROUP BY pair')); genre_counts={}; group_counts={}
    for a, in db.execute('SELECT a FROM judgments WHERE rater=?',(rater,)):
        if a in items:
            x=items[a]; genre_counts[x['genre']]=genre_counts.get(x['genre'],0)+1; group_counts[x['group']]=group_counts.get(x['group'],0)+1
    rng=random.Random(seed); pairs=[p for ids in groups.values() for p in itertools.combinations(ids,2) if v3.pair_id(*p) not in seen]; rng.shuffle(pairs)
    if not pairs:return None
    a,b=min(pairs,key=lambda p:(genre_counts.get(items[p[0]]['genre'],0),group_counts.get(items[p[0]]['group'],0),counts.get(v3.pair_id(*p),0)))
    return (b,a) if rng.random()<.5 else (a,b)

def projection(vector, size=16, seed=314):
    # Fixed random projection, independent of labels and held-out data.
    if not vector or not all(math.isfinite(v) for v in vector): raise ValueError('Missing or invalid embedding')
    rng=random.Random(seed)
    return [sum(v*(1 if rng.getrandbits(1) else -1) for v in vector)/math.sqrt(size) for _ in range(size)]

def train_level(db,items,level,semantic=False):
    usable={k:dict(i) for k,i in items.items() if i['features'] is not None}
    if semantic:
        # Do not silently change the evaluation population between models.
        if any(not i.get('embedding') for i in usable.values()): raise ValueError('Semantic model requires embeddings for all rated items')
        dims={len(i['embedding']) for i in usable.values()}
        if len(dims)!=1: raise ValueError('Mixed embedding dimensions')
        for i in usable.values(): i['features']=i['features']+projection(i['embedding'])
    rows=v3.examples(db,usable)
    genre={i['brief']:i['genre'] for i in usable.values()}
    for r in rows:r['brief']=genre[r['brief']]
    model=v3.train(rows); model['level']=level; model['split_unit']='genre'
    if semantic:
        model['version']=2; model['features']=list(v3.FEATURES)+['projection_'+str(i) for i in range(16)]; model['embedding_dimension']=next(iter(dims)); model['projection_seed']=314
    return model

def utility(model,item):
    if model.get('level')!=item['level']: raise ValueError('Model level mismatch')
    f=item['features']
    if f is None: raise ValueError('Item lacks ratings')
    if model['version']==2:
        if len(item.get('embedding') or [])!=model['embedding_dimension']: raise ValueError('Embedding dimension mismatch')
        f=f+projection(item['embedding'],seed=model['projection_seed'])
    if len(f)!=len(model['weights']): raise ValueError('Feature dimension mismatch')
    return v3.dot(model['weights'],f)

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['stats','export','train','rank']); p.add_argument('--runs',nargs='+',required=True); p.add_argument('--level',choices=LEVELS,default='concept'); p.add_argument('--db',default='preferences/labels.sqlite3'); p.add_argument('--output',default='preferences/concept_model.json'); p.add_argument('--semantic',action='store_true'); p.add_argument('--model'); a=p.parse_args(); items,groups=load(a.runs,a.level)
    with v3.connect(a.db) as db:
        labels=[dict(rater=r,pair=p,a=x,b=y,choice=c,reason=s,created=t) for r,p,x,y,c,s,t in db.execute('SELECT * FROM judgments') if x in items and y in items]
        if a.action=='stats': print(json.dumps(dict(level=a.level,items=len(items),genres=sorted({i['genre'] for i in items.values()}),groups=len(groups),pairs=sum(len(g)*(len(g)-1)//2 for g in groups.values()),labels=len(labels)),indent=2)); return
        if a.action=='rank':
            if not a.model: p.error('--model required for rank')
            model=json.loads(Path(a.model).read_text()); data={g:sorted([dict(id=k,story=items[k]['story'],score=utility(model,items[k]),baseline=items[k]['baseline']) for k in ids if items[k]['features'] is not None],key=lambda x:x['score'],reverse=True) for g,ids in groups.items()}
        else: data=train_level(db,items,a.level,a.semantic) if a.action=='train' else dict(items=items,judgments=labels)
        path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(data,indent=2)); print(path)
if __name__=='__main__':main()
