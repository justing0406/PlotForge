"""Human preference dataset and regularized pairwise ranking. AI-generated V3."""
import argparse
import hashlib
import itertools
import json
import math
import random
import sqlite3
from pathlib import Path

FIELDS = ('goal', 'opposition', 'turn', 'consequence', 'ending')
DIMS = ('dramatic_potential', 'originality', 'coherence', 'brief_fit')
FEATURES = DIMS + ('log_word_count',)
CHOICES = ('A', 'B', 'tie', 'neither')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def features(row, rating):
    return [rating[k] / 10 for k in DIMS] + [math.log1p(sum(len(row[k].split()) for k in FIELDS)) / 5]


def baseline(rating):
    return sum(rating[k]*w/10 for k,w in zip(DIMS,(.35,.30,.25,.10)))


def load_runs(paths):
    items = {}
    groups = {}
    for path in paths:
        run = json.loads(Path(path).read_text())
        brief = run['config']['brief']
        premises = {p['id']:p for p in run['premises']}
        for pid, pool in run['trajectory_pools'].items():
            premise = {k: premises[pid][k] for k in ('logline','central_mechanism')}
            group = digest([brief,premise])
            for row in pool['trajectories']:
                story = {k:row[k] for k in FIELDS}
                key = digest([group,story])
                rating = pool['ratings'][row['id']]
                item = dict(id=key, group=group, brief=brief, premise=premise, story=story,
                            rating=rating, features=features(story,rating), baseline=baseline(rating),
                            source=str(path), trajectory_id=row['id'])
                if key in items and items[key]['rating'] != rating:
                    raise ValueError('Conflicting ratings for duplicate trajectory: '+key)
                items.setdefault(key,item)
                groups.setdefault(group,set()).add(key)
    return items, {g:sorted(ids) for g,ids in groups.items()}


def connect(path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path)
    db.execute('CREATE TABLE IF NOT EXISTS judgments (rater TEXT, pair TEXT, a TEXT, b TEXT, choice TEXT, reason TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(rater,pair))')
    return db


def pair_id(a,b):
    return digest(sorted([a,b]))


def next_pair(db, rater, groups, seed=None):
    seen={r[0] for r in db.execute('SELECT pair FROM judgments WHERE rater=?',(rater,))}
    counts=dict(db.execute('SELECT pair, COUNT(*) FROM judgments GROUP BY pair'))
    pairs=[(a,b) for ids in groups.values() for a,b in itertools.combinations(ids,2) if pair_id(a,b) not in seen]
    if not pairs: return None
    rng=random.Random(seed)
    rng.shuffle(pairs)
    a,b=min(pairs,key=lambda p:counts.get(pair_id(*p),0))
    return (b,a) if rng.random()<.5 else (a,b)


def save(db,rater,a,b,choice,reason,items):
    if not rater.strip() or len(rater)>80 or choice not in CHOICES or a==b or a not in items or b not in items or items[a]['group']!=items[b]['group']:
        raise ValueError('Invalid judgment')
    db.execute('INSERT INTO judgments(rater,pair,a,b,choice,reason) VALUES(?,?,?,?,?,?)',(rater,pair_id(a,b),a,b,choice,reason[:2000]))
    db.commit()


def examples(db,items):
    rows=[]
    for rater,a,b,choice in db.execute('SELECT rater,a,b,choice FROM judgments'):
        if a not in items or b not in items: continue
        if choice not in ('A','B'): continue
        x,y=items[a],items[b]
        rows.append(dict(x=[u-v for u,v in zip(x['features'],y['features'])], y=int(choice=='A'), brief=x['brief'], group=x['group'], rater=rater, baseline=x['baseline']-y['baseline']))
    return rows


def sigmoid(x):
    return 1/(1+math.exp(-max(-500,min(500,x))))


def dot(a,b): return sum(x*y for x,y in zip(a,b))


def fit(rows, penalty=.1, steps=1500):
    if not rows or penalty<=0: raise ValueError('Need decisive human labels and positive regularization')
    # Scale differences using training data only; no intercept ensures antisymmetry.
    scale=[max(.01,math.sqrt(sum(r['x'][j]**2 for r in rows)/len(rows))) for j in range(len(rows[0]['x']))]
    xs=[[v/s for v,s in zip(r['x'],scale)] for r in rows]
    w=[0.]*len(scale)
    lr=1/(.25*len(scale)+penalty)
    for _ in range(steps):
        errors=[sigmoid(dot(w,x))-r['y'] for x,r in zip(xs,rows)]
        grad=[sum(e*x[j] for e,x in zip(errors,xs))/len(rows)+penalty*w[j] for j in range(len(w))]
        w=[v-lr*g for v,g in zip(w,grad)]
    return [v/s for v,s in zip(w,scale)]


def metrics(rows,w):
    if not rows: return None
    probs=[sigmoid(dot(w,r['x'])) for r in rows]
    def correct(score,y): return .5 if abs(score)<1e-10 else float((score>0)==bool(y))
    return dict(n=len(rows),accuracy=sum(correct(p-.5,r['y']) for p,r in zip(probs,rows))/len(rows),
                baseline_accuracy=sum(correct(r['baseline'],r['y']) for r in rows)/len(rows),
                log_loss=-sum(math.log(max(1e-12,p if r['y'] else 1-p)) for p,r in zip(probs,rows))/len(rows))


def train(rows,seed=42):
    briefs=sorted({r['brief'] for r in rows}); random.Random(seed).shuffle(briefs)
    if len(briefs)<5 or len(rows)<30:
        raise ValueError('Need at least 5 labeled briefs and 30 decisive judgments for grouped evaluation. Collect more labels; two briefs are pilot only.')
    # Whole briefs held out; no shared trajectories across splits.
    n=max(1,len(briefs)//5)
    test=set(briefs[:n]); val=set(briefs[n:2*n]); training=set(briefs[2*n:])
    tr=[r for r in rows if r['brief'] in training]; va=[r for r in rows if r['brief'] in val]; te=[r for r in rows if r['brief'] in test]
    candidates=[]
    for penalty in (.01,.1,1.,10.):
        w=fit(tr,penalty); candidates.append((penalty,metrics(va,w)))
    best=min(candidates,key=lambda c:c[1]['log_loss'])[0]
    w=fit(tr+va,best)
    return dict(version=1,features=list(FEATURES),weights=w,penalty=best,validation=candidates,test=metrics(te,w),split=dict(train=sorted(training),validation=sorted(val),test=sorted(test)),seed=seed)


def load_model(path):
    model=json.loads(Path(path).read_text())
    if model.get('level','trajectory')!='trajectory' or model.get('version')!=1 or model.get('features')!=list(FEATURES) or len(model.get('weights',[]))!=len(FEATURES) or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in model['weights']):
        raise ValueError('Incompatible preference model')
    return model


def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['stats','train','export']); p.add_argument('--runs',nargs='+',required=True); p.add_argument('--db',default='preferences/labels.sqlite3'); p.add_argument('--output',default='preferences/model.json'); a=p.parse_args()
    items,groups=load_runs(a.runs)
    with connect(a.db) as db:
        rows=examples(db,items)
        if a.action=='stats':
            print(json.dumps(dict(trajectories=len(items),premises=len(groups),briefs=len({i['brief'] for i in items.values()}),available_pairs=sum(len(g)*(len(g)-1)//2 for g in groups.values()),labels=dict(db.execute('SELECT choice,COUNT(*) FROM judgments GROUP BY choice')),decisive_matching_labels=len(rows)),indent=2))
        elif a.action=='train':
            model=train(rows); Path(a.output).parent.mkdir(parents=True,exist_ok=True); Path(a.output).write_text(json.dumps(model,indent=2)); print(json.dumps(model,indent=2))
        else:
            records=[dict(rater=r,pair=p,a=x,b=y,choice=c,reason=s,created=t) for r,p,x,y,c,s,t in db.execute('SELECT * FROM judgments') if x in items and y in items]; Path(a.output).parent.mkdir(parents=True,exist_ok=True); Path(a.output).write_text(json.dumps(dict(items=items,judgments=records),indent=2))

if __name__=='__main__': main()
