"""V3.4A: offline, genre-disjoint exploratory quality learning (AI-generated)."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from .multilevel import projection

MODES = ('ratings', 'semantic', 'combined')
C = 1.0  # fixed in advance; no outer-test tuning

def read_data(data, rater=None):
    """Use explicit labels only; never read tags, reasons, or source as features."""
    items = data['items']; ratings = data['ratings']
    raters = {r['rater'] for r in ratings}
    if rater is None:
        if len(raters) != 1: raise ValueError('Multiple raters: specify --rater')
        rater = next(iter(raters))
    if rater not in raters: raise ValueError('Unknown rater')
    rows = []; seen = set(); excluded = Counter()
    for r in ratings:
        if r['rater'] != rater: continue
        k = r['item']; i = items[k]
        if k in seen: raise ValueError('Duplicate explicit rating')
        seen.add(k)
        v = r['rating']
        if type(v) is not int or not 1 <= v <= 5: raise ValueError('Invalid rating')
        if i.get('level') != 'concept': raise ValueError('Only concept ratings supported')
        if i.get('source_type') != 'generated': excluded['non_generated'] += 1; continue
        if v == 3: excluded['uncertain'] += 1; continue
        f = i['features']; e = i['embedding']; b = i['baseline']
        if not isinstance(f, list) or len(f) != 5 or not e or not np.isfinite(f+e+[b]).all():
            raise ValueError('Missing/invalid features: '+k)
        if not 0 <= b <= 1: raise ValueError('Invalid critic score')
        if not i['genre'] or not i['brief']: raise ValueError('Missing split metadata')
        rows.append(dict(id=k, genre=i['genre'], brief=i['brief'], y=int(v>=4), ratings=f, semantic=projection(e), embedding_dimension=len(e), baseline=b))
    rows.sort(key=lambda r:r['id'])
    if len({r['embedding_dimension'] for r in rows}) != 1: raise ValueError('Mixed embedding dimensions or empty dataset')
    if len({r['genre'] for r in rows}) < 3 or {r['y'] for r in rows} != {0,1}: raise ValueError('Need both classes and at least three genres')
    # A brief cannot leak across genre splits even if its metadata is inconsistent.
    mapping={}
    for r in rows:
        if r['brief'] in mapping and mapping[r['brief']] != r['genre']: raise ValueError('Brief crosses genres')
        mapping[r['brief']]=r['genre']
    return rows, dict(excluded)

def vector(row, mode):
    if mode == 'ratings': return row['ratings']
    if mode == 'semantic': return row['semantic']
    if mode == 'combined': return row['ratings'] + row['semantic']
    raise ValueError('Unknown mode')

def fit(rows, mode):
    x = np.array([vector(r,mode) for r in rows]); y = [r['y'] for r in rows]
    if len(set(y)) != 2: raise ValueError('Training fold lacks a class')
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=C, class_weight='balanced', solver='liblinear', random_state=42, max_iter=2000).fit(scaler.transform(x),y)
    return dict(kind='v34a_quality', mode=mode, C=C, class_weight='balanced', projection_seed=314, projection_size=16, embedding_dimension=rows[0]['embedding_dimension'], mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), weights=model.coef_[0].tolist(), intercept=float(model.intercept_[0]), status='exploratory_full_data_fit')

def score(model, row):
    x=np.array(vector(row,model['mode'])); z=float(np.dot((x-model['mean'])/model['scale'],model['weights'])+model['intercept'])
    return float(1/(1+np.exp(-np.clip(z,-700,700))))

def metrics(y, scores, decisions):
    tn,fp,fn,tp=map(int,confusion_matrix(y,decisions,labels=[0,1]).ravel())
    pos=tp+fn; neg=tn+fp; both=bool(pos and neg)
    return dict(n=len(y), positives=pos, negatives=neg, tp=tp,fp=fp,fn=fn,tn=tn,accuracy=(tp+tn)/len(y), recall=tp/pos if pos else None, precision=tp/(tp+fp) if tp+fp else None, balanced_accuracy=(tp/pos+tn/neg)/2 if both else None, average_precision=float(average_precision_score(y,scores)) if both else None, roc_auc=float(roc_auc_score(y,scores)) if both else None)

def evaluate(rows):
    names=('majority','critic')+MODES; predictions=[]; folds=[]
    for genre in sorted({r['genre'] for r in rows}):
        tr=[r for r in rows if r['genre']!=genre]; te=[r for r in rows if r['genre']==genre]
        if {r['y'] for r in tr}!={0,1}: raise ValueError('Training fold lacks both classes: '+genre)
        prevalence=sum(r['y'] for r in tr)/len(tr)
        models={m:fit(tr,m) for m in MODES}
        fold=dict(genre=genre,train_n=len(tr),train_positives=sum(r['y'] for r in tr),test_n=len(te),test_positives=sum(r['y'] for r in te),metrics={})
        batch=[]
        for r in te:
            scores={'majority':prevalence,'critic':r['baseline'],**{m:score(models[m],r) for m in MODES}}
            # Critic score is not calibrated; threshold fixed, not optimized.
            decisions={m:int(s>=(.8 if m=='critic' else .5)) for m,s in scores.items()}
            batch.append(dict(id=r['id'],genre=genre,brief=r['brief'],y=r['y'],scores=scores,decisions=decisions))
        for m in names: fold['metrics'][m]=metrics([r['y'] for r in batch],[r['scores'][m] for r in batch],[r['decisions'][m] for r in batch])
        folds.append(fold); predictions.extend(batch)
    overall={}
    for m in names:
        overall[m]=metrics([r['y'] for r in predictions],[r['scores'][m] for r in predictions],[r['decisions'][m] for r in predictions])
        for k in ('average_precision','roc_auc'):
            vals=[f['metrics'][m][k] for f in folds if f['metrics'][m][k] is not None]
            overall[m]['mean_within_genre_'+k]=sum(vals)/len(vals) if vals else None
    return dict(protocol='leave_one_genre_out',C=C,thresholds={'critic':.8,'others':.5},metrics=overall,folds=folds,predictions=predictions,models={m:fit(rows,m) for m in MODES})

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',required=True);p.add_argument('--output',default='experiments/v34a/results.json');p.add_argument('--rater');a=p.parse_args()
    raw=Path(a.input).read_bytes(); rows,excluded=read_data(json.loads(raw),a.rater); result=evaluate(rows)
    result.update(input_sha256=hashlib.sha256(raw).hexdigest(),excluded=excluded,sklearn_version=sklearn_version, numpy_version=np.__version__,n=len(rows),positives=sum(r['y'] for r in rows),limitations=['Exploratory one-rater development data; no independent test set.','Class-balanced scores are not calibrated probabilities.','Only mixed-class test genres contribute to within-genre ranking averages.','Pooled ranking metrics compare scores from different fold models.','Film references and uncertain ratings excluded; no human feedback tags used as inputs.','Fixed C=1; no hyperparameter selection or winner declaration.','Embedding model identity not recorded in export; assumes same embedding model.'])
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(dict(n=result['n'],positives=result['positives'],excluded=excluded,metrics=result['metrics']),indent=2));print(out)
if __name__=='__main__':main()
