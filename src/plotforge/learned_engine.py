"""V4.0: frozen concept ranker, shared-pool controls and bounded development. AI-generated."""
import argparse
import json
import math
import os
import time
from pathlib import Path
from dataclasses import asdict
from .core import Engine, Candidate, CRITERIA, FORMAT
from .dataset import atomic, GENRES
from .diversity import FIELDS, select_mmr, diversity, parse_json
from .trajectory import request, validate_rows, compact_plan, rate, quality, TRAJECTORY_FIELDS, compact
from .structural_study import (RATINGS, STRUCTURAL, MODES, SYSTEM, RUBRIC, VERSION,
                              digest, validate_scores, validate_embeddings, predict)
from .multilevel import projection

VERSION_V4='v4.0-1'
class BudgetReached(RuntimeError): pass


def load_ranker(path, arm='original_only', mode='combined'):
    result=json.loads(Path(path).read_text())
    cfg=result['feature_config']
    if (cfg['version']!=VERSION or cfg['rubric_sha256']!=digest([SYSTEM,RUBRIC])
        or result['projection_seed']!=314 or result['projection_size']!=16
        or result['feature_names']!={'ratings':list(RATINGS)+['log_word_count'], 'structural':list(STRUCTURAL),'semantic':[f'projection_{i}' for i in range(16)]}):
        raise ValueError('Incompatible feature extraction or feature ordering')
    if type(result['embedding_dimension'])!=int or result['embedding_dimension']<1: raise ValueError('Invalid embedding dimension')
    m=result['arms'][arm]['models'][mode]
    n=sum({'ratings':5,'semantic':16,'structural':8}[b] for b in MODES[mode])
    if m['mode']!=mode or any(len(m[k])!=n or any(not math.isfinite(v) for v in m[k]) for k in ('weights','mean','scale')) or any(v<=0 for v in m['scale']) or not math.isfinite(m['intercept']):
        raise ValueError('Invalid fitted model')
    return {'model':m,'feature_config':cfg,'embedding_dimension':result['embedding_dimension'], 'arm':arm,'mode':mode,'artifact_sha256':digest(result),'exclude_recognized':result.get('exclude_recognized',False)}


def features(story,scores,embedding):
    sc=validate_scores([dict(id=0,**scores)],1)[0]
    validate_embeddings([embedding],1)
    f=[sc['ratings'][k]/10 for k in RATINGS]
    return dict(ratings=f+[math.log1p(sum(len(story[k].split()) for k in FIELDS))/5],semantic=projection(embedding),structural=[sc['structural'][k]/10 for k in STRUCTURAL])


def score_batch(call,embed,genre,rows,ranker):
    payload=[dict(id=i,genre=genre,story={k:r[k] for k in FIELDS}) for i,r in enumerate(rows)]
    prompt=RUBRIC+'\nConcepts:\n'+json.dumps(payload,ensure_ascii=False)
    error=None
    for attempt in range(3):
        raw=call(SYSTEM,prompt if attempt==0 else prompt+'\nPrevious output invalid; return complete corrected JSON array.')
        try:
            scores=validate_scores(parse_json(raw),len(rows));break
        except (ValueError,TypeError,KeyError) as e: error=e
    else: raise ValueError('Feature extraction failed: '+str(error))
    vectors=validate_embeddings(embed(['\n'.join(r[k] for k in FIELDS) for r in rows]),len(rows))
    if any(len(v)!=ranker['embedding_dimension'] for v in vectors): raise ValueError('Embedding dimensions differ from training')
    result=[]
    for r,s,v in zip(rows,scores,vectors):
        x=features(r,s,v)
        result.append(dict(story={k:r[k] for k in FIELDS},scores=s,embedding=v,features=x,critic_score=quality(s['ratings']),learned_score=predict(ranker['model'],x)))
    return result


class Journal:
    """Exact sequential successful-request replay. Budget is per invocation, counts attempts.
    No silent cache reuse if prompts/order/configuration change. Failed requests are retried.
    """
    def __init__(self,path,cfg,call,embed,max_calls):
        self.path=Path(path); self.call=call;self.embed=embed;self.max_calls=max_calls;self.used=0;self.cursor=0
        self.data=json.loads(self.path.read_text()) if self.path.exists() else dict(config=cfg,requests=[],attempts=[],status='running')
        if self.data['config']!=cfg: raise ValueError('Run configuration changed; choose a new output path')
    def save(self): atomic(self.path,self.data)
    def invoke(self,kind,payload):
        key=digest([kind,payload]);requests=self.data['requests']
        if self.cursor<len(requests):
            r=requests[self.cursor]
            if r['key']!=key: raise ValueError('Replay mismatch; use a new output path')
            self.cursor+=1;return r['response']
        if self.used>=self.max_calls: raise BudgetReached('Budget reached; repeat same command to resume')
        self.used+=1; event=dict(kind=kind,key=key,status='attempted');self.data['attempts'].append(event);self.save();t=time.monotonic()
        try:
            value,usage=(self.call(*payload) if kind=='llm' else self.embed(payload))
            if kind=='llm' and (not isinstance(value,str) or not value.strip()): raise ValueError('Empty LLM output')
            event.update(status='complete',seconds=time.monotonic()-t,usage=usage)
            requests.append(dict(kind=kind,key=key,payload=payload,response=value));self.cursor+=1;self.save();return value
        except Exception as e:
            event.update(status='failed',seconds=time.monotonic()-t,error=str(e));self.save();raise
    def ask(self,s,p):return self.invoke('llm',[s,p])
    def vectors(self,texts):return self.invoke('embedding',texts)


def develop(engine,brief,entry,count,repairs):
    seed=entry['story'];cid=entry['id']
    p={k:seed[k] for k in ('logline','central_mechanism')}
    prompt=f'V4 TRAJECTORIES. Brief: {brief}\nSeed concept: {compact(seed)}\nGenerate {count} distinct alternative conflicts and endings. Retain the core premise and explicit brief constraints; include a faithful development as the first option. Vary concrete choices, not just twists. Return JSON array with string fields: '+', '.join(TRAJECTORY_FIELDS)
    rows=request(engine,prompt,lambda x:validate_rows(x,count,TRAJECTORY_FIELDS))
    rows=[dict(id=f'{cid}-t{i}',**{k:r[k] for k in TRAJECTORY_FIELDS}) for i,r in enumerate(rows)]
    ratings=rate(engine,brief,rows,p)
    chosen=max(rows,key=lambda r:quality(ratings[r['id']]))
    context=f'Brief: {brief}\nPremise: {compact(p)}\nTrajectory: {compact(chosen)}'
    plan,history=compact_plan(engine,context,repairs)
    out=dict(concept_id=cid,trajectories=rows,ratings=ratings,selected_trajectory=chosen['id'],planning_history=history,plan=plan)
    if plan is None: return dict(out,status='invalid_plan',plot=None)
    plot=engine.ask('RENDER COMPACT PLAN. '+context+'\nPlan: '+compact(plan)+'\nFollow the plan and preserve the mechanism and consequences. '+FORMAT)
    c=Candidate(plot,chosen['id'],parent=cid);engine.review(brief,c,CRITERIA)
    return dict(out,status='reviewed',plot=plot,candidate=asdict(c),quality_gate_passed=not any(v['fatal'] for v in c.reviews.values()))


def run(journal,ranker):
    cfg=journal.data['config'];brief=cfg['brief'];genre=cfg['genre'];engine=Engine(journal.ask)
    pool=[]; rounds=[]; rendered={};development=[]
    def publish(**kw):journal.data.update(kw);journal.save()
    for r in range(cfg['max_rounds']):
        n=cfg['count']; old=[x['story']['logline'] for x in pool]
        prompt=f'Creative brief: {brief}\nGenerate exactly {n} distinct short-film concepts. Vary protagonists, concrete situations, competing goals and endings. Ordinary and speculative stories equally welcome; do not force an impossible mechanism. Each object contains these nonempty string fields: '+', '.join(FIELDS)+'. Return only JSON array. Aim one concise sentence per field.'
        if old:prompt+='\nDo not repeat these earlier loglines: '+compact(old)
        # Generate in batches of at most eight; score in the same batch size as training.
        batch=[]
        for start in range(0,n,ranker['feature_config']['batch_size']):
            size=min(ranker['feature_config']['batch_size'],n-start)
            bp=prompt.replace(f'exactly {n} distinct',f'exactly {size} distinct',1)+'\nBatch '+str(start//ranker['feature_config']['batch_size']+1)+'; avoid already generated loglines: '+compact([x['logline'] for x in batch])
            rows=request(engine,bp,lambda x:validate_rows(x,size,FIELDS));batch.extend(rows)
        for start in range(0,n,ranker['feature_config']['batch_size']):
            for entry in score_batch(journal.ask,journal.vectors,genre,batch[start:start+ranker['feature_config']['batch_size']],ranker):
                if any(entry['story']==x['story'] for x in pool):continue
                entry['id']=f'c{len(pool):03d}';pool.append(entry)
        rounds.append(dict(round=r+1,pool_size=len(pool),max_learned_score=max(x['learned_score'] for x in pool)))
        publish(pool=pool,generation_rounds=rounds)
        if rounds[-1]['max_learned_score']>=cfg['regenerate_below']:break
    if len(pool)<cfg['keep']:raise ValueError('Not enough distinct concepts')
    scores=[x['learned_score'] for x in pool];vectors=[x['embedding'] for x in pool]
    indices,trace=select_mmr(scores,vectors,cfg['keep'],cfg['mmr_weight'])
    selected=[pool[i] for i in indices]; b=max(pool,key=lambda x:x['critic_score']); c=selected[0]
    publish(selection=dict(critic_id=b['id'],learned_id=c['id'],diverse_ids=[x['id'] for x in selected],mmr_trace=trace,diversity=diversity([x['embedding'] for x in selected])))
    # A/B/C controls are always generated with matched output format. Shared seed shares exact rendering.
    arms={'A':dict(plot=engine.baseline(brief),concept_id=None)};publish(arms=arms)
    for label,entry in [('B',b),('C',c)]:
        cid=entry['id']
        if cid not in rendered:rendered[cid]=engine.draft(brief,'Develop this specific concept, preserving its mechanism, conflict and ending: '+compact(entry['story']))
        arms[label]=dict(plot=rendered[cid],concept_id=cid);publish(arms=arms)
    if not cfg['selection_only']:
        for entry in selected:
            try:out=develop(engine,brief,entry,cfg['trajectory_count'],cfg['plan_repairs'])
            except (ValueError,TypeError,KeyError) as e:out=dict(concept_id=entry['id'],status='failed',error=str(e),plot=None)
            development.append(out);publish(development=development)
        good=[x for x in development if x.get('quality_gate_passed')]
        first=next((x for x in good if x['concept_id']==c['id']),None)
        winner=max(good,key=lambda x:Engine.rank(Candidate(**x['candidate']))) if good else None
        for label,out in [('D_same_seed',first),('D',winner)]:
            arms[label]=dict(plot=out['plot'] if out else None,concept_id=out['concept_id'] if out else None,status='reviewed' if out else 'no_gate_passing_plot')
        publish(arms=arms)
    if journal.cursor!=len(journal.data['requests']):raise ValueError('Unused replay records')
    status='completed' if cfg['selection_only'] or all(x.get('quality_gate_passed') for x in development) else 'partial'
    archive=[];arm_plot_ids={};seen={}
    for label,out in arms.items():
        plot=out['plot']
        if not plot: arm_plot_ids[label]=None;continue
        key=digest(plot.strip())
        if key not in seen:
            seen[key]='plot-'+key[:16];archive.append(dict(id=seen[key],plot=plot))
        arm_plot_ids[label]=seen[key];out['word_count']=len(plot.split())
    journal.data.pop('error',None)
    publish(status=status,plot=arms.get('D',arms['C'])['plot'],archive=archive,arm_plot_ids=arm_plot_ids)
    return journal.data


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--brief',required=True);p.add_argument('--genre',required=True,choices=GENRES);p.add_argument('--ranker',default='experiments/v34b/results.json');p.add_argument('--arm',choices=['original_only','with_references'],default='original_only');p.add_argument('--mode',choices=list(MODES),default='combined');p.add_argument('--model',default=os.getenv('PLOTFORGE_MODEL'));p.add_argument('--count',type=int,default=24);p.add_argument('--keep',type=int,default=3);p.add_argument('--mmr-weight',type=float,default=.65);p.add_argument('--trajectory-count',type=int,default=8);p.add_argument('--plan-repairs',type=int,default=1);p.add_argument('--max-rounds',type=int,default=1);p.add_argument('--regenerate-below',type=float,default=.5);p.add_argument('--max-calls',type=int,default=60);p.add_argument('--selection-only',action='store_true');p.add_argument('--output',required=True);a=p.parse_args()
    if not 1<=a.keep<=min(a.count,8) or not 2<=a.count<=48 or not 2<=a.trajectory_count<=12 or not 0<=a.plan_repairs<=3 or not 1<=a.max_rounds<=3 or not 0<=a.mmr_weight<=1 or not 0<=a.regenerate_below<=1 or a.max_calls<1:p.error('Invalid configuration')
    ranker=load_ranker(a.ranker,a.arm,a.mode);fc=ranker['feature_config'];model=a.model or fc['model']
    if model!=fc['model']:p.error('Use the training feature evaluator model for V4 (same generation model for controls)')
    if not 1<=fc['batch_size']<=20:p.error('Invalid training batch size')
    from openai import OpenAI
    client=OpenAI(max_retries=0)
    def call(s,p):
        r=client.responses.create(model=model,instructions=s,input=p,max_output_tokens=6000);return r.output_text,r.usage.model_dump() if r.usage else None
    def embed(texts):
        r=client.embeddings.create(model=fc['embedding_model'],input=texts);return [v.embedding for v in sorted(r.data,key=lambda v:v.index)],r.usage.model_dump() if r.usage else None
    cfg={k:v for k,v in vars(a).items() if k not in ('output','max_calls','ranker','model')};cfg.update(version=VERSION_V4,model=model,ranker=ranker)
    journal=Journal(a.output,cfg,call,embed,a.max_calls)
    try:
        result=run(journal,ranker);print('Status:',result['status']);print(result['plot'] or 'No gate-passing developed plot; inspect controls and traces.')
    except BudgetReached as e:journal.data['status']='budget_reached';journal.save();print(e)
    except Exception as e:journal.data.update(status='failed',error=str(e));journal.save();raise
    finally:print('API requests attempted this invocation:',journal.used)
if __name__=='__main__':main()
