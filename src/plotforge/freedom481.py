# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
"""V4.8.1: open genre discovery and controlled prompt-specificity ablation."""
import argparse
import csv
import random
import time
from pathlib import Path
from . import context45 as ctx
from . import ensemble48 as ens
from .capability47 import MINI, STRONG

VERSION = '4.8.1'
GENRES = {
    'psychological thriller': 'Generate an original psychological thriller film idea.',
    'horror': 'Generate a terrifying, disturbing horror film idea.',
    'dramedy': 'Generate an original dramedy film idea.',
    'romantic comedy': 'Generate an original romantic comedy film idea.',
    'drama': 'Generate a nail-biting drama film idea.',
    'crime thriller': 'Generate a gripping crime thriller film idea.',
}
DISCOVERY = {'mini': (MINI, 'base', 'none'), 'full': (STRONG, 'base', 'none'), 'full_reasoning': (STRONG, 'base', 'medium')}
FLEX = 'Return one original broad film idea, in as much detail as necessary to communicate its appeal. Do not develop the complete plot or ending yet.'


def config(mode, count, budget, length, seed=481, source=None, genre=None, brief=None):
    if not 1 <= count <= 16 or not 128 <= budget <= 32768: raise ValueError('Invalid count or budget')
    if mode == 'matched':
        old = ens.validate_run(source, finished=True); c = old['config']
        if length != 'fixed' or count != c['count'] or budget != c['budget']: raise ValueError('Matched mode must retain original length, count and budget')
        rows = [dict(r, brief='Generate an original '+r['genre']+' film idea.', constrained_brief=r['brief']) for r in c['rows']]
        specs = c['sources']; source_hash = ctx.digest(old)
    else:
        if mode == 'custom':
            if not genre or not brief or not genre.strip() or not brief.strip(): raise ValueError('Custom mode needs genre and brief')
            rows = [dict(id='custom-01',genre=genre.strip(),brief=brief.strip())]
        elif mode == 'open':
            rows = [dict(id=f'open-{i:02}',genre=g,brief=b) for i,(g,b) in enumerate(GENRES.items(),1)]
        else: raise ValueError('Unknown mode')
        specs = {k:dict(model=v[0],arm=v[1],effort=v[2]) for k,v in DISCOVERY.items()}; source_hash=None
    c = dict(version=VERSION,mode=mode,rows=rows,sources=specs,count=count,budget=budget,length=length,seed=seed,control_hash=source_hash)
    c['prompt_hash']=ctx.digest([prompt(c,r,s) for r in rows for s in specs.values()])
    return c


def prompt(c,row,spec):
    if c['mode']=='matched': return ctx.prompt('ideas',row,spec['arm'])
    # No creative policy or few-shot examples in discovery. Only output scope.
    system='You are a film brainstorming collaborator.'
    suffix=FLEX if c['length']=='flexible' else 'Return one original 25–65 word film premise, no title, explanation or developed ending.'
    return system,row['brief']+'\n'+suffix


def jobs(c):
    out=[]
    for r in c['rows']:
        block=[dict(id=ctx.digest([ctx.digest(c),r['id'],name,i])[:24],brief_id=r['id'],source=name,slot=i,**spec) for name,spec in c['sources'].items() for i in range(c['count'])]
        random.Random(ctx.digest([c['seed'],r['id']])).shuffle(block);out+=block
    return out


def validate(d,finished=False):
    c=d['config']; expected={j['id']:j for j in jobs(c)};seen=set()
    if c['version']!=VERSION or c['prompt_hash']!=ctx.digest([prompt(c,r,s) for r in c['rows'] for s in c['sources'].values()]): raise ValueError('Prompt changed')
    for e in d['attempts']:
        if e['id'] in seen or e['id'] not in expected or any(e.get(k)!=v for k,v in expected[e['id']].items()):raise ValueError('Invalid attempt')
        seen.add(e['id'])
    if finished and (seen!=set(expected) or any(e['status']=='started' for e in d['attempts'])):raise ValueError('Run not finished; interrupted started calls must be resolved separately')
    return d


def run(c,path,call,cap):
    if cap<1:raise ValueError('Positive call cap required')
    path=Path(path);d=validate(ctx.load(path)) if path.exists() else dict(config=c,attempts=[])
    if d['config']!=c:raise ValueError('Configuration changed; choose new output')
    if any(e['status']=='started' for e in d['attempts']):raise ValueError('Interrupted request: preserve this run and use a new output; no silent retries')
    seen={e['id'] for e in d['attempts']};rows={r['id']:r for r in c['rows']};plan=jobs(c)
    for j in [j for j in plan if j['id'] not in seen][:cap]:
        e=dict(j,status='started');d['attempts'].append(e);ctx.save(path,d);t=time.monotonic()
        try:
            s,p=prompt(c,rows[j['brief_id']],j);v=call(j['model'],s,p,j['effort'],c['budget'])
            e.update(status=v['status'],text=v.get('text',''),returned_model=v.get('model'),usage=v.get('usage'),seconds=round(time.monotonic()-t,3));ctx.save(path,d)
            print(f"{len(d['attempts'])}/{len(plan)} {j['brief_id']} {j['source']} {e['status']}",flush=True)
        except Exception as exc:
            e.update(status='error',error=type(exc).__name__,seconds=round(time.monotonic()-t,3));ctx.save(path,d);raise
    return d


def archive(d,control=None):
    validate(d,finished=True);c=d['config'];rows={r['id']:r for r in c['rows']}
    items=[dict(e,condition='open' if c['mode']=='matched' else c['mode']) for e in d['attempts']]
    if c['mode']=='matched':
        if control is None or ctx.digest(control)!=c['control_hash']:raise ValueError('Supply the exact original V4.8 control run')
        ens.validate_run(control,finished=True)
        items += [dict(e,condition='constrained') for e in control['attempts']]
    elif control is not None:raise ValueError('Control only for matched mode')
    if len({e['id'] for e in items})!=len(items):raise ValueError('Duplicate archive ID')
    return items,rows


def blind(d,out,control=None):
    items,rows=archive(d,control);xs=sorted([e for e in items if ens.eligible(e)],key=lambda x:x['id']);random.Random(4810).shuffle(xs)
    if not xs:raise ValueError('No usable ideas')
    out=Path(out);out.mkdir(parents=True,exist_ok=False);key={};review=[]
    for i,e in enumerate(xs,1):
        rid=f'R{i:04d}';key[rid]=e['id'];r=rows[e['brief_id']]
        # Common genre-only evaluation criterion; do not reveal treatment prompt.
        review.append(dict(review_id=rid,genre=r['genre'],text=e['text'],creative_potential='',originality='',genre_fit='',feedback='',rating_source='human'))
    with (out/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows(review)
    ctx.save(out/'private_key.json',dict(run_hash=ctx.digest(d),control_hash=d['config']['control_hash'],key=key));return len(xs)


def report(d,review,keyfile,control=None):
    import math
    items,rows=archive(d,control);byid={e['id']:e for e in items};k=ctx.load(keyfile)
    eligible={e['id'] for e in items if ens.eligible(e)}
    if k['run_hash']!=ctx.digest(d) or k['control_hash']!=d['config']['control_hash'] or set(k['key'].values())!=eligible or len(k['key'])!=len(eligible):raise ValueError('Wrong review key')
    ratings={};seen=set();ai=0
    with open(review,encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            i=k['key'][r['review_id']];e=byid[i]
            if i in seen or r['text']!=e['text'] or r['genre']!=rows[e['brief_id']]['genre']:raise ValueError('Edited or duplicate review row')
            seen.add(i)
            if not r['creative_potential'].strip():continue
            src=r['rating_source'].strip().lower()
            if src=='ai':ai+=1;continue
            if src!='human':raise ValueError('Invalid rating provenance')
            vals={name:float(r[name]) for name in ('creative_potential','originality','genre_fit') if r[name].strip()}
            if any(not math.isfinite(v) or not 1<=v<=5 for v in vals.values()):raise ValueError('Ratings must be finite, 1–5')
            ratings[i]=vals
    groups={};detail={}
    for condition,source in sorted({(e['condition'],e['source']) for e in items}):
        name=condition+'/'+source; recs={}
        for bid in rows:
            ids=[e['id'] for e in items if e['condition']==condition and e['source']==source and e['brief_id']==bid]
            recs[bid]=ens.evaluation(ids,byid,ratings)
        groups[name]=ens.aggregate(list(recs.values()));detail[name]=recs
        ids=[e['id'] for e in items if e['condition']==condition and e['source']==source]
        groups[name]['observed_accepted']=sum(ratings[i]['creative_potential']>=4 for i in ids if i in ratings)
        for metric in ('originality','genre_fit'):
            vs=[ratings[i][metric] for i in ids if i in ratings and metric in ratings[i]]
            groups[name]['mean_'+metric]=sum(vs)/len(vs) if vs else None
    paired={}
    if d['config']['mode']=='matched':
        for source in d['config']['sources']:
            a=detail['open/'+source];b=detail['constrained/'+source];ds=[a[i]['best_rating']-b[i]['best_rating'] for i in rows if a[i]['best_rating'] is not None and b[i]['best_rating'] is not None]
            paired[source]=dict(fully_rated_pairs=len(ds),wins=sum(x>0 for x in ds),ties=sum(x==0 for x in ds),losses=sum(x<0 for x in ds),mean_best_delta=sum(ds)/len(ds) if ds else None)
    return dict(version=VERSION,human_rated=len(ratings),ai_excluded=ai,eligible=len(eligible),groups=groups,by_brief=detail,paired=paired,new_usage=ens.consumption(d['attempts']),limitations=['Development pilot; no independent generalization claim.','Missing ratings are not rejections.','Matched comparison reuses historical generations; evaluate both arms under common genre criterion.','Discovery changes prompts and potentially length; not a causal specificity ablation.'])


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('run');q.add_argument('--mode',choices=['open','matched','custom'],default='open');q.add_argument('--count',type=int);q.add_argument('--budget',type=int);q.add_argument('--length',choices=['fixed','flexible']);q.add_argument('--genre');q.add_argument('--brief');q.add_argument('--control-run');q.add_argument('--max-calls',type=int,default=6);q.add_argument('--output',required=True);q.add_argument('--dry-run',action='store_true')
    for cmd in ('blind','report'):
        q=sub.add_parser(cmd);q.add_argument('--run',required=True);q.add_argument('--control-run');q.add_argument('--output',required=True)
        if cmd=='report':q.add_argument('--review',required=True);q.add_argument('--key',required=True)
    a=p.parse_args();control=ctx.load(a.control_run) if a.control_run else None
    if a.cmd=='run':
        if a.mode=='matched' and control is None:p.error('Matched mode requires --control-run')
        if a.mode!='matched' and control is not None:p.error('Control only for matched mode')
        old=control['config'] if control else {};c=config(a.mode,a.count if a.count is not None else old.get('count',2),a.budget if a.budget is not None else old.get('budget',4096),a.length or ('fixed' if control else 'flexible'),source=control,genre=a.genre,brief=a.brief)
        if a.dry_run:
            print('Planned new requests:',len(jobs(c)))
            for r in c['rows']:print(r['genre'],repr(prompt(c,r,next(iter(c['sources'].values())))[1]))
            return
        run(c,a.output,ctx.api_call,a.max_calls)
    elif a.cmd=='blind':print('Review rows:',blind(ctx.load(a.run),a.output,control))
    else:
        x=report(ctx.load(a.run),a.review,a.key,control);ctx.save(a.output,x);print('Human ratings:',x['human_rated']);print(x['groups'])
if __name__=='__main__':main()
