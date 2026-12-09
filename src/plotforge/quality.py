"""V3.2 absolute concept quality learning. AI-generated implementation."""
import argparse, json, math, random
from pathlib import Path
from collections import Counter
from . import preferences as p
from .multilevel import load, projection

TAGS=('predictable','gimmicky','unbelievable characters','weak conflict','sentimental','abstract','forced cleverness','weak ending','poor brief fit','fresh premise','strong conflict','cinematic','believable behavior','recognized existing film')

def connect(path):
    db=p.connect(path)
    db.execute('CREATE TABLE IF NOT EXISTS quality (rater TEXT NOT NULL, item TEXT NOT NULL, rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5), tags TEXT NOT NULL, reason TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(rater,item))')
    db.commit(); return db

def save(db,rater,item,rating,tags,reason,items):
    if not rater.strip() or len(rater)>80 or item not in items or type(rating) is not int or not 1<=rating<=5 or not isinstance(tags,list) or any(t not in TAGS for t in tags): raise ValueError('Invalid quality judgment')
    db.execute('INSERT INTO quality(rater,item,rating,tags,reason) VALUES(?,?,?,?,?)',(rater,item,rating,json.dumps(sorted(set(tags))),reason[:2000])); db.commit()

def next_item(db,rater,items,seed=None):
    seen={k for k, in db.execute('SELECT item FROM quality WHERE rater=?',(rater,))}; counts=Counter(items[k]['genre'] for k in seen if k in items)
    candidates=[k for k in items if k not in seen]; random.Random(seed).shuffle(candidates)
    return min(candidates,key=lambda k:counts[items[k]['genre']]) if candidates else None

def observations(db,items,rater=None):
    # One observation per person/item. Explicit ratings override inferred rejections;
    # rating 3 is uncertain, not negative. A/B and ties never infer acceptance.
    rows={}
    for r,a,b,c in db.execute('SELECT rater,a,b,choice FROM judgments'):
        if c=='neither' and (rater is None or r==rater) and a in items and b in items:
            for k in (a,b): rows[r,k]=dict(rater=r,item=k,y=0,origin='pair_rejection')
    for r,k,v in db.execute('SELECT rater,item,rating FROM quality'):
        if k not in items or (rater is not None and r!=rater): continue
        rows.pop((r,k),None)
        if v!=3: rows[r,k]=dict(rater=r,item=k,y=int(v>=4),origin='explicit')
    return list(rows.values())

def features(item,semantic=False):
    if item['features'] is None: raise ValueError('Item has no compatible ratings')
    return [1.]+item['features']+(projection(item['embedding']) if semantic else [])

def metrics(rows,weights):
    probs=[p.sigmoid(p.dot(weights,r['x'])) for r in rows]; n=len(rows)
    pos=sum(r['y'] for r in rows); neg=n-pos
    tp=sum(q>=.5 and r['y']==1 for q,r in zip(probs,rows)); tn=sum(q<.5 and r['y']==0 for q,r in zip(probs,rows))
    return dict(n=n,positives=pos,negatives=neg,accuracy=(tp+tn)/n,balanced_accuracy=(tp/pos+tn/neg)/2 if pos and neg else None,precision=tp/sum(q>=.5 for q in probs) if any(q>=.5 for q in probs) else None,recall=tp/pos if pos else None,log_loss=-sum(math.log(max(1e-12,q if r['y'] else 1-q)) for q,r in zip(probs,rows))/n,oracle_majority_accuracy=max(pos,neg)/n)

def train(db,items,semantic=False,rater=None):
    obs=observations(db,items,rater)
    if any(items[o['item']]['features'] is None for o in obs): raise ValueError('Some labeled references lack features; run filmstudy references --featurize or exclude reference runs')
    if semantic and (any(not i.get('embedding') for i in items.values()) or len({len(i['embedding']) for i in items.values()})!=1): raise ValueError('Semantic quality model requires consistent embeddings for all concepts')
    rows=[dict(o,x=features(items[o['item']],semantic),brief=items[o['item']]['brief']) for o in obs]
    # Fixed brief split, not chosen based on performance or label composition.
    briefs=sorted({r['brief'] for r in rows}); random.Random(42).shuffle(briefs)
    if len(briefs)<5 or len(rows)<30: raise ValueError('Need at least five labeled briefs and 30 binary observations')
    n=max(1,len(briefs)//5); splits=[set(briefs[2*n:]),set(briefs[n:2*n]),set(briefs[:n])]; tr,va,te=[[r for r in rows if r['brief'] in s] for s in splits]
    if any({r['y'] for r in part}!={0,1} for part in (tr,va,te)): raise ValueError('Each fixed brief split needs positive and negative observations. Collect explicit ratings across more briefs; do not cherry-pick split seeds.')
    candidates=[(lam,metrics(va,p.fit(tr,lam))) for lam in (.01,.1,1.,10.)]; best=min(candidates,key=lambda x:x[1]['log_loss'])[0]; w=p.fit(tr+va,best)
    return dict(version=1,kind='absolute_quality',level='concept',semantic=semantic,weights=w,penalty=best,validation=candidates,test=metrics(te,w),split=dict(zip(('train','validation','test'),map(sorted,splits))),rater_scope='single' if rater else 'pooled',embedding_dimension=len(next(iter(items.values()))['embedding']) if semantic else None,seed=42)

def stats(db,items,rater=None):
    obs=observations(db,items,rater); explicit=[(r,k,v) for r,k,v in db.execute('SELECT rater,item,rating FROM quality') if k in items and (rater is None or r==rater)]
    return dict(items=len(items),explicit_ratings=len(explicit),rating_counts=dict(Counter(v for _,_,v in explicit)),binary_observations=len(obs),unique_binary_items=len({o['item'] for o in obs}),positive=sum(o['y'] for o in obs),negative=sum(not o['y'] for o in obs),sources=dict(Counter(o['origin'] for o in obs)))

def main():
    a=argparse.ArgumentParser(); a.add_argument('action',choices=['stats','export','train','rank']); a.add_argument('--runs',nargs='+',required=True); a.add_argument('--db',default='preferences/labels.sqlite3'); a.add_argument('--rater'); a.add_argument('--semantic',action='store_true'); a.add_argument('--output',default='preferences/quality_model.json'); a.add_argument('--model'); args=a.parse_args(); items,_=load(args.runs,'concept')
    with connect(args.db) as db:
        if args.action=='stats': print(json.dumps(stats(db,items,args.rater),indent=2)); return
        if args.action=='export':
            data=dict(items=items,observations=observations(db,items,args.rater),ratings=[dict(rater=r,item=k,rating=v,tags=json.loads(t),reason=s,created=c) for r,k,v,t,s,c in db.execute('SELECT * FROM quality') if k in items and (args.rater is None or r==args.rater)])
        elif args.action=='train': data=train(db,items,args.semantic,args.rater)
        else:
            if not args.model: a.error('--model required')
            model=json.loads(Path(args.model).read_text());
            if model.get('kind')!='absolute_quality' or model.get('version')!=1 or len(model.get('weights',[]))!=(22 if model.get('semantic') else 6) or not all(isinstance(w,(int,float)) and math.isfinite(w) for w in model['weights']): raise ValueError('Wrong model type')
            if model['semantic'] and any(len(i.get('embedding') or [])!=model['embedding_dimension'] for i in items.values()): raise ValueError('Embedding dimension mismatch')
            data=sorted([dict(id=k,story=i['story'],probability=p.sigmoid(p.dot(model['weights'],features(i,model['semantic'])))) for k,i in items.items()],key=lambda x:-x['probability'])
        path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(data,indent=2)); print(path)
if __name__=='__main__': main()
