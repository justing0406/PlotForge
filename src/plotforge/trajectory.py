# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
"""V2.4: search over dramatic trajectories before committing to an ending."""
import json
from dataclasses import asdict
from .core import Candidate, CRITERIA, FORMAT
from .diversity import parse_json, select_mmr, diversity
from .retrieval import guidance
from .planning import validate_plan

PREMISE_FIELDS=('logline','central_mechanism')
TRAJECTORY_FIELDS=('goal','opposition','turn','consequence','ending')
DIMENSIONS=('dramatic_potential','originality','coherence','brief_fit')

def compact(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'))

def request(engine,prompt,validator):
    """Bounded recovery for malformed or schema-invalid outputs."""
    error=None
    for attempt in range(3):
        raw=engine.ask(prompt if not attempt else prompt+'\nPrevious output failed validation: '+str(error)[:500]+'. Return corrected JSON only.')
        try:
            value=parse_json(raw); validator(value); return value
        except (ValueError,TypeError,KeyError) as exc: error=exc
    raise ValueError(f'Invalid structured output after three attempts: {error}')

def validate_rows(rows,count,fields):
    if not isinstance(rows,list) or len(rows)!=count: raise ValueError(f'Expected {count} rows')
    for row in rows:
        if not isinstance(row,dict) or any(not isinstance(row.get(k),str) or not row[k].strip() for k in fields): raise ValueError('Missing text field')
    if len({tuple(row[k].strip().lower() for k in fields) for row in rows})!=count: raise ValueError('Duplicate rows')

def recover_rows(source, prefix, count, fields, brief, premise=None):
    """First schema-valid logged batch, independent of subjective quality."""
    if source.get('config', {}).get('brief') != brief:
        raise ValueError('Recovery brief mismatch')
    for index, call in enumerate(source.get('calls', [])):
        prompt = call.get('prompt', '')
        if not prompt.startswith(prefix + '. Brief: ' + brief + '\n'):
            continue
        if premise is not None:
            line = next((line for line in prompt.splitlines() if line.startswith('Unlocked premise: ')), '')
            try:
                if json.loads(line.removeprefix('Unlocked premise: ')) != premise: continue
            except ValueError: continue
        try:
            rows = parse_json(call['output']); validate_rows(rows, count, fields)
        except (ValueError, TypeError, KeyError): continue
        return rows, index
    return None, None


def unlocked_premises(replay,brief):
    if replay.get('config',{}).get('brief')!=brief: raise ValueError('Replay brief mismatch')
    rows={c['id']:c for c in replay['concepts']}; ids=replay['selected_ids']
    if not ids or len(set(ids))!=len(ids): raise ValueError('Invalid replay selection')
    return [dict(id=i,**{k:rows[i][k] for k in PREMISE_FIELDS}) for i in ids]

def rate(engine,brief,rows,premise):
    ids={r['id'] for r in rows}
    def check(x):
        if not isinstance(x,dict) or set(x)!=ids: raise ValueError('Rating IDs mismatch')
        for v in x.values():
            if not isinstance(v,dict) or set(v)!=set(DIMENSIONS) or any(type(n) is not int or not 0<=n<=10 for n in v.values()): raise ValueError('Invalid rating')
    return request(engine,'TRAJECTORY RANKER. Brief: '+brief+'\nPremise: '+compact(premise)+'\nCandidates: '+compact(rows)+'\nRate each independently. Dramatic potential: competing objectives and consequential choices, not just discovery. Originality: event structure, not strange objects. Coherence: credible causes and incentives. Brief fit: explicit constraints. Return JSON mapping each id to integer 0–10 fields '+', '.join(DIMENSIONS)+'. Use the full scale.',check)

def quality(r):
    return (.35*r['dramatic_potential']+.30*r['originality']+.25*r['coherence']+.10*r['brief_fit'])/10

def trajectory_search(engine,embed,brief,retriever=None,replay=None,premise_count=3,trajectory_count=8,keep=1,weight=.65,retrieval_k=3,rerank=True,roles=CRITERIA,use_plan=True,use_mmr=True,repair_rounds=1,recovery=None,preference_model=None):
    if not 1<=premise_count<=8 or not 2<=trajectory_count<=12 or not 1<=keep<=trajectory_count or not 0<=weight<=1 or not roles or not 0<=repair_rounds<=3: raise ValueError('Invalid trajectory configuration')
    retrieval={}; errors={}; traces={}; archive=[]; pools={}; recovered={}
    if recovery is not None:
        config=recovery.get('config',{})
        if config.get('brief')!=brief or config.get('method')!='trajectory': raise ValueError('Recovery source must be a trajectory run for the same brief')
    def get_rows(prompt,prefix,count,fields,key,premise=None):
        rows,index=recover_rows(recovery,prefix,count,fields,brief,premise) if recovery is not None else (None,None)
        if rows is not None:
            recovered[key]=index
            return rows
        return request(engine,prompt,lambda x:validate_rows(x,count,fields))
    def retrieve(key,query):
        if retriever is None: return ''
        cards,scores=retriever.retrieve(query,retrieval_k,rerank); retrieval[key]={'query':query,'cards':cards,'scores':scores}; return guidance(cards)
    early=retrieve('brief',brief) if replay is None else ''
    if replay is not None: premises=unlocked_premises(replay,brief)
    else:
        rows=get_rows(f'PREMISE EXPLORATION. Brief: {brief}\nOptional transferable techniques: {early}\nGenerate {premise_count} different premises, no predetermined ending or conflict trajectory. JSON array of objects with logline and central_mechanism strings. Respect brief; no source imitation. Aim for one sentence per field, 40–70 words total.', 'PREMISE EXPLORATION',premise_count,PREMISE_FIELDS,'brief')
        premises=[dict(id=f'premise-{i}',**{k:r[k] for k in PREMISE_FIELDS}) for i,r in enumerate(rows)]
    for p in premises:
        pid=p['id']
        try:
            tips=retrieve(pid,brief+'\n'+p['logline']+' '+p['central_mechanism'])
            rows=get_rows(f'NARRATIVE TRAJECTORIES. Brief: {brief}\nUnlocked premise: {compact(p)}\nOptional transferable techniques: {tips}\nExplore {trajectory_count} fundamentally different dramatic engines using the same mechanism. Vary protagonist objectives, opposing interests, turning points and concrete endings. Include alternatives to investigation/revelation where appropriate; do not force a formula. Use one concise sentence per field, aim 10–18 words per field, no copied films. Return JSON array of objects with strings: '+', '.join(TRAJECTORY_FIELDS),'NARRATIVE TRAJECTORIES',trajectory_count,TRAJECTORY_FIELDS,pid,p)
            rows=[dict(id=f'{pid}-t{i}',**{k:r[k] for k in TRAJECTORY_FIELDS}) for i,r in enumerate(rows)]
            ratings=rate(engine,brief,rows,p); vectors=embed([' '.join(r[k] for k in TRAJECTORY_FIELDS) for r in rows]); scores=[quality(ratings[r['id']]) for r in rows]
            llm_scores=scores[:]
            if preference_model is not None:
                from .preferences import features, dot, sigmoid
                scores=[sigmoid(dot(preference_model['weights'],features(r,ratings[r['id']]))) for r in rows]
            selected,trace=select_mmr(scores,vectors,keep,weight if use_mmr else 1.)
            pools[pid]={'word_counts':[sum(len(r[k].split()) for k in TRAJECTORY_FIELDS) for r in rows],'trajectories':rows,'ratings':ratings,'quality_scores':scores,'llm_quality_scores':llm_scores,'ranking_method':'human_preference' if preference_model is not None else 'llm','embeddings':vectors,'selected_ids':[rows[i]['id'] for i in selected],'selection_trace':trace,'diversity':{'all':diversity(vectors),'selected':diversity([vectors[i] for i in selected])}}
        except (ValueError,TypeError,KeyError) as exc: errors[pid]=str(exc); continue
        for i in selected:
            t=rows[i]; cid=t['id']; context=f'Brief: {brief}\nPremise: {compact(p)}\nTrajectory: {compact(t)}'
            try:
                if use_plan:
                    plan,history=compact_plan(engine,context,repair_rounds); traces[cid]=history
                    if plan is None: errors[cid]='No structurally valid compact plan'; continue
                    plot=engine.ask('RENDER COMPACT PLAN. '+context+'\nPlan: '+compact(plan)+'\nFollow the plan, make events observable, preserve the mechanism and consequences. '+FORMAT)
                else: plot=engine.ask('DIRECT TRAJECTORY DEVELOPMENT. '+context+'\n'+FORMAT)
                c=Candidate(plot,cid,parent=pid); engine.review(brief,c,roles); archive.append(c)
            except (ValueError,TypeError,KeyError) as exc: errors[cid]=str(exc)
    winner=max(archive,key=engine.rank) if archive else None
    return dict(recovered_call_indices=recovered,premise_word_counts={p['id']:sum(len(p[k].split()) for k in PREMISE_FIELDS) for p in premises},plot=winner.plot if winner else None,winner=asdict(winner) if winner else None,archive=[asdict(c) for c in archive],premises=premises,trajectory_pools=pools,planning_traces=traces,retrieval_traces=retrieval,errors=errors,replayed_premises=replay is not None,quality_gate_passed=bool(winner and not any(r['fatal'] for r in winner.reviews.values())),status=('completed' if not errors else 'partial') if winner else 'no_valid_candidate')

PLAN_SCHEMA='''Return JSON: characters [{id,goal,motivation,stakes}]; protagonist (character id); world_rules [{id,rule,limit}]; beats (5–9) [{id (integer),event,caused_by (earlier integer ids; empty only first),character (string id),goal,decision,motivation,consequence,rules_used (string ids),audience_learns}]; climax (beat id); presentation_order (all beat ids); setups [{description,introduced,payoff (later beat id or null),intentional_open (boolean)}]; intentional_mysteries (string array). All descriptive fields strings, aim 3–12 words each, 2–3 characters, 1–3 rules, 5–6 beats where sufficient. Avoid duplicate descriptions; make decisions and consequences concrete.'''
def compact_plan(engine,context,repairs):
    prompt='COMPACT PLAN. '+context+'\n'+PLAN_SCHEMA
    history=[]
    for i in range(repairs+1):
        raw=engine.ask(prompt)
        try:
            plan=parse_json(raw)
            if isinstance(plan,dict) and 'setups' not in plan and 'setsups' in plan:
                plan['setups']=plan.pop('setsups')
            errors=validate_plan(plan)
        except (ValueError,TypeError,KeyError) as e: plan=None; errors=[str(e)]
        history.append({'attempt':i,'plan':plan,'structural_errors':errors})
        if not errors: return plan,history
        prompt='REPAIR COMPACT PLAN. '+context+'\nPrevious: '+compact(plan)+'\nErrors: '+compact(errors)+'\n'+PLAN_SCHEMA
    return None,history
