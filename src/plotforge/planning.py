"""AI-generated V2.2: bounded causal planning, validation and repair.
Graph checks verify the declared representation, not the truth of its claims.
"""
import json
from dataclasses import asdict
from .core import Candidate, FORMAT, CRITERIA
from .diversity import concept_pool, parse_json

POOL_KEYS = ('trope_predictions','concepts','concept_ratings','concept_embeddings',
             'selection_trace','selected_ids','diversity')
SCHEMA = '''Return a JSON object with these fields:
characters: array of {id: string, goal: string, motivation: string, stakes: string};
protagonist: character id;
world_rules: array of {id: string, rule: string, limit: string} (may be empty);
beats: 5–9 objects in causal chronology, each with {id: integer, event: string,
 caused_by: array of earlier beat ids (empty only for first beat), character: character id,
 goal: string, decision: string, motivation: string, consequence: string,
 rules_used: array of rule ids, audience_learns: string};
climax: beat id; presentation_order: permutation of all beat ids;
setups: array of {description: string, introduced: beat id, payoff: beat id or null,
 intentional_open: boolean}; intentional_mysteries: array of strings.
Use compact concrete descriptions. Each causal edge must express an actual dependency,
not mere succession. Establish ordinary human incentives, a concrete objective, competing
interests and observable consequences. Let escalation follow from choices or established
circumstances, not arbitrary new powers. The climax must materially change the situation;
it need not be a twist, confrontation, or conventional act break. Keep rules economical;
unknown origins and deliberate ambiguity are permitted. Do not invent extra rules merely
to explain atmosphere. Preserve the concept's central mechanism and intended ending
where viable; if a detail is incoherent, repair it while preserving the brief.'''


def nonempty(value):
    return isinstance(value,str) and bool(value.strip())


def validate_plan(plan):
    """Return deterministic errors; ordered causal references imply an acyclic graph."""
    if not isinstance(plan,dict):
        return ['Plan must be an object']
    errors=[]
    def objects(key, minimum=0, maximum=None):
        rows=plan.get(key)
        if not isinstance(rows,list) or not all(isinstance(x,dict) for x in rows):
            errors.append(f'{key} must be an array of objects'); return []
        if len(rows)<minimum or (maximum is not None and len(rows)>maximum):
            errors.append(f'{key}: invalid length')
        return rows
    def ids(rows,key,kind):
        found=set()
        for row in rows:
            v=row.get('id')
            if type(v) is not kind or (kind is str and not v.strip()):
                errors.append(f'{key}: invalid id'); continue
            if v in found: errors.append(f'{key}: duplicate id {v}')
            found.add(v)
        return found
    def fields(row, keys, label):
        for k in keys:
            if not nonempty(row.get(k)): errors.append(f'{label}: missing {k}')
    chars=objects('characters',1); rules=objects('world_rules'); beats=objects('beats',5,9)
    char_ids=ids(chars,'characters',str); rule_ids=ids(rules,'world_rules',str); beat_ids=ids(beats,'beats',int)
    for c in chars: fields(c,('goal','motivation','stakes'),'character')
    for r in rules: fields(r,('rule','limit'),'rule')
    if not isinstance(plan.get('protagonist'),str) or plan['protagonist'] not in char_ids:
        errors.append('Undefined protagonist')
    earlier=set(); parents={}; positions={}
    for i,b in enumerate(beats):
        bid=b.get('id'); label=f'beat {bid}'
        fields(b,('event','goal','decision','motivation','consequence','audience_learns'),label)
        if not isinstance(b.get('character'),str) or b['character'] not in char_ids:
            errors.append(f'{label}: undefined character')
        deps=b.get('caused_by')
        if not isinstance(deps,list) or any(type(d) is not int for d in deps):
            errors.append(f'{label}: invalid dependencies'); deps=[]
        if (i==0 and deps) or (i>0 and not deps): errors.append(f'{label}: disconnected or invalid root')
        if any(d not in earlier for d in deps): errors.append(f'{label}: dependency is missing, self-referential or later in causal order')
        if len(set(deps))!=len(deps): errors.append(f'{label}: duplicate dependency')
        used=b.get('rules_used')
        if not isinstance(used,list) or any(not isinstance(r,str) or r not in rule_ids for r in used):
            errors.append(f'{label}: undefined or invalid rule reference')
        if type(bid) is int:
            earlier.add(bid); parents[bid]=deps; positions[bid]=i
    climax=plan.get('climax')
    if type(climax) is not int or climax not in beat_ids or (beats and climax==beats[0].get('id')):
        errors.append('Climax must reference a noninitial beat')
    elif not parents.get(climax): errors.append('Climax is disconnected')
    order=plan.get('presentation_order')
    if not isinstance(order,list) or any(type(x) is not int for x in order) or len(order)!=len(beats) or set(order)!=beat_ids:
        errors.append('Presentation order must contain each beat exactly once')
    for s in objects('setups'):
        fields(s,('description',),'setup'); intro=s.get('introduced'); payoff=s.get('payoff'); intentional=s.get('intentional_open')
        if type(intro) is not int or intro not in beat_ids: errors.append('Setup has undefined introduction')
        if type(intentional) is not bool: errors.append('Setup intentional_open must be boolean')
        if payoff is None:
            if intentional is not True: errors.append('Unresolved tracked setup')
        elif type(payoff) is not int or payoff not in beat_ids or type(intro) is not int or intro not in positions or positions[payoff]<=positions[intro]:
            errors.append('Setup payoff must reference a later causal beat')
    mysteries=plan.get('intentional_mysteries')
    if not isinstance(mysteries,list) or not all(nonempty(x) for x in mysteries): errors.append('Invalid intentional_mysteries')
    return errors


def semantic_review(engine, brief, concept, plan):
    prompt=f'''DRAMATIC REVIEW. Brief: {brief}\nConcept: {json.dumps(concept)}\nPlan: {json.dumps(plan)}
Evaluate whether claimed causal links actually follow, character choices have believable motives,
world rules are consistent, escalation changes the situation, and the climax earns its outcome.
Check brief fit and concept fidelity. Do not demand scientific explanations of impossible premises
or explanations of deliberate mysteries. Avoid forcing a conventional structure.
Return only JSON object with score (integer 0–10), issues (at most three objects with severity
critical/major/minor, evidence, and repair, all strings). Critical means a fundamental failure.
Prioritize root causes over stylistic nitpicks; return an empty list if no material issues.'''
    review=parse_json(engine.ask(prompt))
    if not isinstance(review,dict) or type(review.get('score')) is not int or not 0<=review['score']<=10 or not isinstance(review.get('issues'),list) or len(review['issues'])>3:
        raise ValueError('Invalid dramatic review')
    for issue in review['issues']:
        if not isinstance(issue,dict) or issue.get('severity') not in ('critical','major','minor') or not all(nonempty(issue.get(k)) for k in ('evidence','repair')):
            raise ValueError('Invalid dramatic issue')
    return review


def plan_rank(entry):
    review=entry['review']; issues=review['issues']
    return (-sum(x['severity']=='critical' for x in issues), -sum(x['severity']=='major' for x in issues), review['score'])


def develop_plan(engine,brief,concept,repair_rounds=1,techniques=None):
    """At most repair_rounds revisions; keep the strongest structurally valid parent."""
    if not 0<=repair_rounds<=3: raise ValueError('plan repair rounds must be 0–3')
    context=f'Brief: {brief}\nConcept: {json.dumps(concept)}\n'
    if techniques:
        context+='Transferable techniques (optional inspiration, not plot templates):\n'+techniques+'\nUse only techniques that improve the brief; invent new characters, events and outcomes. Do not imitate source films.\n'
    prompt='STORY ARCHITECT. '+context+SCHEMA
    history=[]; best=None
    for attempt in range(repair_rounds+1):
        raw=engine.ask(prompt)
        try: plan=parse_json(raw); errors=validate_plan(plan)
        except (ValueError,TypeError) as exc: plan=None; errors=[f'Invalid plan JSON: {exc}']
        entry={'attempt':attempt,'plan':plan,'structural_errors':errors,'review':None}
        if not errors:
            entry['review']=semantic_review(engine,brief,concept,plan)
            if best is None or plan_rank(entry)>plan_rank(best): best=entry
        history.append(entry)
        if not errors and not any(x['severity'] in ('critical','major') for x in entry['review']['issues']): break
        if attempt<repair_rounds:
            # Repair the best valid plan if available; otherwise repair the last invalid one.
            target=best if best is not None else entry
            prompt='REPAIR PLAN. '+context+f'Previous plan: {json.dumps(target["plan"])}\nFeedback: {json.dumps(target["structural_errors"] or target["review"])}\nFix the root causes, retain strong elements, and return the complete revised plan.\n'+SCHEMA
    return best,history


def planned(engine,embed,brief,count=16,keep=3,weight=.65,use_tropes=True,use_mmr=True,
            roles=CRITERIA,repair_rounds=1,replay=None,retriever=None,retrieval_k=3,rerank=True):
    if not roles or not 0<=repair_rounds<=3: raise ValueError('Invalid planning configuration')
    if replay is None:
        pool=concept_pool(engine,embed,brief,count,keep,weight,use_tropes,use_mmr)
    else:
        if replay.get('config',{}).get('brief')!=brief: raise ValueError('Replay brief mismatch')
        pool={k:replay[k] for k in POOL_KEYS}
        if not pool['selected_ids'] or len(set(pool['selected_ids']))!=len(pool['selected_ids']): raise ValueError('Invalid replay selection')
    concepts={c['id']:c for c in pool['concepts']}; archive=[]; traces={}; selected_plans={}
    retrieval_traces={}
    for cid in pool['selected_ids']:
        if retriever is None:
            best,history=develop_plan(engine,brief,concepts[cid],repair_rounds)
        else:
            from .retrieval import guidance
            c=concepts[cid]
            query=brief+'\n'+' '.join(c[k] for k in ('protagonist_goal','central_mechanism','source_of_conflict','escalation','ending'))
            cards,trace=retriever.retrieve(query,retrieval_k,rerank)
            retrieval_traces[cid]={'query':query,'cards':cards,'scores':trace}
            best,history=develop_plan(engine,brief,c,repair_rounds,guidance(cards))
        traces[cid]=history
        if best is None: continue
        selected_plans[cid]=best['attempt']
        plot=engine.ask(f'RENDER PLAN. Brief: {brief}\nPlan: {json.dumps(best["plan"])}\nFollow presentation_order, preserve events and their consequences. Show observable behavior rather than explaining the plan. Do not introduce new mechanisms or change the ending. {FORMAT}')
        candidate=Candidate(plot,cid); engine.review(brief,candidate,roles); archive.append(candidate)
    # Keep the legacy final critic ranking for controlled comparisons. Structural failure
    # prevents rendering; semantic critical issues are separately reported, not hidden.
    winner=max(archive,key=engine.rank) if archive else None
    critical=bool(winner and any(i['severity']=='critical' for i in traces[winner.id][selected_plans[winner.id]]['review']['issues']))
    return dict(**pool,plot=winner.plot if winner else None,winner=asdict(winner) if winner else None,
                archive=[asdict(c) for c in archive],planning_traces=traces,selected_plan_attempts=selected_plans,
                retrieval_traces=retrieval_traces,replayed_pool=replay is not None,replay_source_config=replay.get("config") if replay is not None else None,
                structural_pass_count=len(archive),
                winner_plan_has_critical_issue=critical if winner else None,
                quality_gate_passed=bool(winner and not any(r['fatal'] for r in winner.reviews.values())),
                status='completed' if winner else 'no_valid_plan')
