# AI-generated with ChatGPT; see ATTRIBUTION.md and V521_NOTES.md.
"""Source-first generation with indexed evidence and a bounded recovery action."""
import json
import re
from . import catalog51 as cat
from .sourcefirst52 import SYSTEM, field, combine
from .diversity import parse_json

MAX_CALLS = 6


def segments(text):
    """Deterministic sentence-like chunks; split very long sentences into 60-word spans."""
    parts = re.split(r'(?<=[.!?])\s+', ' '.join(text.split()))
    chunks = [' '.join(p.split()[i:i+60]) for p in parts for i in range(0,len(p.split()),60)]
    return {f'S{i+1}': v for i,v in enumerate(chunks) if v}


def refs(row, key, lookup, required=True):
    ids = row.get(key)
    if not isinstance(ids,list) or len(ids)>4 or (required and not ids):
        raise ValueError('Invalid evidence IDs: '+key)
    if any(not isinstance(i,str) or i not in lookup for i in ids) or len(set(ids))!=len(ids):
        raise ValueError('Unknown or duplicate evidence ID: '+key)
    return ids, ' '.join(lookup[i] for i in ids)


def extract(raw, excerpts):
    rows=parse_json(raw)
    if not isinstance(rows,list) or len(rows)!=len(excerpts):raise ValueError('Expected one device per source')
    result=[]; seen=set()
    for row in rows:
        sid=field(row,'source_id',32)
        if sid not in excerpts or sid in seen:raise ValueError('Unknown or repeated source ID')
        seen.add(sid)
        ids,evidence=refs(row,'evidence_ids',excerpts[sid])
        result.append(dict(source_id=sid,device=field(row,'device',400),function=field(row,'function',400),
                           principle=field(row,'principle',400),avoid=field(row,'avoid',500),evidence_ids=ids,evidence=evidence))
    return result


def assess(raw, mechanism, premise, devices):
    obj=parse_json(raw); rows=obj.get('contributions') if isinstance(obj,dict) else None
    ids={x['source_id'] for x in mechanism['contributions']}; seen=set(); checks=[]; lookup=segments(premise)
    if not isinstance(rows,list) or len(rows)!=len(ids):raise ValueError('Missing grounding assessments')
    for row in rows:
        sid=field(row,'source_id',32); status=field(row,'status',32)
        if sid not in ids or sid in seen or status not in ('present','partial','absent'):raise ValueError('Invalid grounding assessment')
        seen.add(sid); evidence_ids,evidence=refs(row,'evidence_ids',lookup,status=='present')
        checks.append(dict(source_id=sid,status=status,evidence_ids=evidence_ids,premise_evidence=evidence,explanation=field(row,'explanation',500)))
    interaction=field(obj,'interaction_status',32)
    if interaction not in ('present','partial','absent'):raise ValueError('Invalid interaction assessment')
    copies=obj.get('imitation_checks'); all_ids={x['source_id'] for x in devices}; seen=set(); imitation=[]
    if not isinstance(copies,list) or len(copies)!=len(all_ids):raise ValueError('Missing imitation checks')
    for row in copies:
        sid=field(row,'source_id',32); status=field(row,'status',32)
        if sid not in all_ids or sid in seen or status not in ('distinct','partial_copy','dominant_copy'):raise ValueError('Invalid imitation check')
        seen.add(sid); imitation.append(dict(source_id=sid,status=status,explanation=field(row,'explanation',500)))
    passed=interaction=='present' and all(x['status']=='present' for x in checks) and all(x['status']=='distinct' for x in imitation)
    return dict(contributions=checks,interaction_status=interaction,imitation_checks=imitation,explanation=field(obj,'explanation',600),passed=passed,method='Model judgment with deterministic evidence-ID checks; not proof of originality')


def generate(service, films, brief, genre, events, trace):
    """Four normal calls; one recovery action (validation retry OR revise and recheck)."""
    excerpts={f['id']:segments(cat.excerpt(f)) for f in films}
    recovery=False; trace['recovery']=[]; trace['attempts']=[]
    def ask(stage,instructions,data):
        before=len(events); trace['current_stage']=stage
        try:return service.invoke(SYSTEM,instructions+'\n'+json.dumps(data,ensure_ascii=False),events,4096)
        finally:
            for e in events[before:]:e['stage']=stage
    def validated(stage,instructions,data,validator):
        nonlocal recovery
        raw=ask(stage,instructions,data)
        try:return validator(raw)
        except (ValueError,TypeError,KeyError,AttributeError) as exc:
            trace['attempts'].append(dict(stage=stage,error=str(exc)[:200]))
            if recovery:raise
            recovery=True; trace['recovery'].append(dict(stage=stage,action='validation retry',reason=str(exc)[:200]))
            raw=ask(stage+'_retry',instructions+' Correct the previous validation error: '+str(exc)[:200]+'. Return the requested schema.',data)
            return validator(raw)
    trace['devices']=validated('extract','STAGE EXTRACT. Analyze each source independently; do not invent a film. Return a JSON array of one object per source: source_id, device (specific concrete invention), function (dramatic effect), principle (transferable relationship or rule without original setting, profession, characters or objects), avoid (distinctive source setup and details not to reproduce), evidence_ids (array of 1–4 existing segment IDs from that source, never quote or invent IDs).',excerpts,lambda r:extract(r,excerpts))
    principles=[dict(source_id=x['source_id'],principle=x['principle'],function=x['function']) for x in trace['devices']]
    # Only abstract principles enter combination; concrete details are retained separately for audit.
    trace['combination']=validated('combine','STAGE COMBINE. Combine at least two abstract principles so that one changes the consequences of the other. Each must be necessary: if removing it leaves the same situation, choose a different interaction. No characters, setting, title or pitch. Return JSON object mechanism, interaction, contributions (array of source_id and transformation).',principles,lambda r:combine(r,trace['devices']))
    constraints=dict(genre=genre,brief=brief,combination=trace['combination'],avoid=[dict(source_id=x['source_id'],details=x['avoid']) for x in trace['devices']])
    invent='STAGE INVENT. Develop a distinct 50–120 word premise from the committed mechanism. Every selected contribution must change the conflict, not decorate it. Invent a different setting, character situation and sequence of events. The avoid list is a negative constraint, not inspiration. Return only the premise.'
    premise=validated('invent',invent,constraints,lambda r:field({'text':r},'text',6000));trace['premise']=premise
    verify='STAGE GROUNDING. Check actual interaction and every selected contribution, not vague thematic resemblance. Also compare against EVERY source device and avoid description: flag recognizable copied setup, even with renamed characters, as dominant_copy; partial_copy for substantial distinctive borrowing. Return JSON interaction_status (present/partial/absent), explanation, contributions (source_id,status,evidence_ids from numbered premise segments, explanation), imitation_checks (source_id,status distinct/partial_copy/dominant_copy,explanation). Evidence IDs are arrays of up to four existing premise segment IDs; present requires at least one.'
    def verify_premise(p, retry=True):
        data=dict(devices=trace['devices'],combination=trace['combination'],premise_segments=segments(p))
        validator=lambda r:assess(r,trace['combination'],p,trace['devices'])
        return validated('grounding',verify,data,validator) if retry else validator(ask('grounding_recheck',verify,data))
    try:
        trace['grounding']=verify_premise(premise)
        if not trace['grounding']['passed'] and not recovery:
            recovery=True; trace['recovery'].append(dict(stage='invent',action='revise and recheck',reason='Grounding or imitation flag'))
            trace['original_premise']=premise; trace['original_grounding']=trace['grounding']
            revised=field({'text':ask('invent_repair',invent+' Repair the flagged issues without changing the committed mechanism.',dict(constraints,prior_premise=premise,assessment=trace['grounding']))},'text',6000)
            trace['repair_premise']=revised
            checked=verify_premise(revised,False);trace['repair_grounding']=checked
            if checked['passed']:
                premise=revised;trace['premise']=premise;trace['grounding']=checked
    except Exception as exc:
        # Preserve a usable original draft, and explicitly disclose failed verification/repair.
        trace['verification_error']=str(exc)[:200]
        if 'grounding' not in trace:trace['grounding']=dict(passed=False,status='unverified',error=type(exc).__name__)
    trace['current_stage']='finished'
    return premise
