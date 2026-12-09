# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
"""Matched model comparison, with explicit budgets and provenance."""
import argparse,csv,random,time
from pathlib import Path
from statistics import mean
from . import context45 as old

MINI='gpt-5.4-mini-2026-03-17'
STRONG='gpt-5.4-2026-03-05'

def configuration(baseline,model,budget):
    d=old.load(baseline); c=d['config']
    if c['task']!='ideas' or c['effort'] not in ('','none') or c['count']!=1: raise ValueError('Expected V4.5 default ideas run')
    if c!=old.config('ideas',c['rows'],c['models'],1,c['effort'],c['budget']): raise ValueError('Prompt or configuration mismatch')
    xs=[x for x in d['items'] if x['arm']=='base']
    if len(xs)!=len(c['rows']) or {x['brief_id'] for x in xs}!={r['id'] for r in c['rows']} or any(x['status']!='completed' or x['returned_model']!=MINI for x in xs): raise ValueError('Baseline must contain one completed pinned mini result per brief')
    return dict(version='4.7',rows=c['rows'],baseline_hash=old.digest(d),model=model,budget=budget,baseline_budget=c['budget'],prompt_hash=c['prompt_hash']),[dict(x,condition='A',effort='none',budget=c['budget'],reused=True) for x in xs]

def jobs(c):
    return [dict(id=old.digest([c['version'],c['model'],r['id'],label,effort,c['budget']])[:24],brief_id=r['id'],model=c['model'],condition=label,arm=arm,effort=effort,budget=c['budget'],reused=False) for r in c['rows'] for label,arm,effort in [('B','base','none'),('C','context','none'),('D','context','medium')]]

def run(c,baseline,path,call,cap):
    path=Path(path);d=old.load(path) if path.exists() else dict(config=c,items=baseline,attempts=[])
    if d['config']!=c: raise ValueError('Configuration changed; choose new output')
    seen={x['id'] for x in d['attempts']}; rows={r['id']:r for r in c['rows']}
    for j in [j for j in jobs(c) if j['id'] not in seen][:cap]:
        event=dict(j,status='started');d['attempts'].append(event);old.save(path,d);t=time.monotonic()
        try:
            s,p=old.prompt('ideas',rows[j['brief_id']],j['arm']);v=call(j['model'],s,p,j['effort'],j['budget'])
            event.update(status=v['status'],usage=v.get('usage'),returned_model=v.get('model'),seconds=round(time.monotonic()-t,3));d['items'].append(dict(event,text=v.get('text','')));old.save(path,d)
            print(j['condition'],j['brief_id'],event['status'],flush=True)
        except Exception as e:
            event.update(status='error',error=type(e).__name__+': '+str(e)[:500]);old.save(path,d);raise
    return d

def blind(path,out):
    d=old.load(path);out=Path(out);out.mkdir(parents=True,exist_ok=False);xs=[x for x in d['items'] if x['status']=='completed' and x['text'].strip()];random.Random(47).shuffle(xs);rows={r['id']:r for r in d['config']['rows']};key={};review=[]
    for i,x in enumerate(xs):
        rid=f'R{i+1:04d}';key[rid]=x['id'];review.append(dict(review_id=rid,brief=rows[x['brief_id']]['brief'],text=x['text'],creative_potential='',originality='',brief_fit='',feedback='',rating_source=''))
    with (out/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['review_id','brief','text','creative_potential','originality','brief_fit','feedback','rating_source']);w.writeheader();w.writerows(review)
    old.save(out/'private_key.json',dict(run_hash=old.digest(d),key=key))

def report(path,review=None,key=None):
    d=old.load(path); ratings={}; byid={x['id']:x for x in d['items']}
    if review:
        k=old.load(key)
        if k['run_hash']!=old.digest(d): raise ValueError('Review key mismatch')
        seen=set()
        with open(review,encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                i=k['key'][r['review_id']]
                if i in seen or r['text']!=byid[i]['text']: raise ValueError('Duplicate or edited review')
                seen.add(i)
                if r['rating_source'].strip().lower()=='human' and r['creative_potential'].strip():
                    v=float(r['creative_potential'])
                    if not 1<=v<=5: raise ValueError('Rating outside 1–5')
                    ratings[i]=v
    result=[]
    for a in 'ABCD':
        xs=[x for x in d['items'] if x['condition']==a]; attempts=xs if a=='A' else [x for x in d['attempts'] if x['condition']==a]; complete=[x for x in xs if x['status']=='completed' and x['text'].strip()]; vs=[ratings[x['id']] for x in complete if x['id'] in ratings]; planned=len(d['config']['rows']); accepted=sum(v>=4 for v in vs)
        result.append(dict(condition=a,planned=planned,attempted=len(attempts),completed=len(complete),human_rated=len(vs),mean_rating=mean(vs) if vs else None,accepted=accepted,acceptance_among_rated=accepted/len(vs) if vs else None,accepted_per_attempt=accepted/len(attempts) if attempts and len(vs)==len(complete) else None,total_tokens=sum((x.get('usage') or {}).get('total_tokens',0) or 0 for x in attempts),reasoning_tokens=sum(((x.get('usage') or {}).get('output_tokens_details') or {}).get('reasoning_tokens',0) or 0 for x in attempts),seconds=sum(x.get('seconds',0) for x in attempts)))
    return dict(arms=result,note='Exploratory; reused baseline, single sample per brief, budget may differ, missing completions not rated. Human labels only.')

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);q=s.add_parser('run');q.add_argument('--baseline',default='runs/v45_ideas.json');q.add_argument('--model',default=STRONG);q.add_argument('--budget',type=int,default=4096);q.add_argument('--max-calls',type=int,default=3);q.add_argument('--output',required=True);q.add_argument('--dry-run',action='store_true');q=s.add_parser('blind');q.add_argument('--run',required=True);q.add_argument('--output',required=True);q=s.add_parser('report');q.add_argument('--run',required=True);q.add_argument('--review');q.add_argument('--key');q.add_argument('--output',required=True);a=p.parse_args()
    if a.cmd=='run':
        if a.max_calls<1 or a.budget<128: p.error('Invalid budget or call cap')
        c,b=configuration(a.baseline,a.model,a.budget)
        if a.dry_run: print('Planned new requests:',len(jobs(c)));return
        run(c,b,a.output,old.api_call,a.max_calls)
    elif a.cmd=='blind': blind(a.run,a.output)
    else:
        if bool(a.review)!=bool(a.key): p.error('Supply review and key together')
        r=report(a.run,a.review,a.key);old.save(a.output,r);print(r)
if __name__=='__main__': main()
