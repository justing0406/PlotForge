# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
"""Lean creative director; independent V4.1.2 pilot protocol."""
import argparse
import json
import os
from pathlib import Path
from .director import POLICY, EXAMPLES, WRITER, JUDGE, compact, verdict
from .dataset import GENRES
from .diversity import parse_json
from .learned_engine import Journal, BudgetReached
from .structural_study import digest, atomic
from .retrieval import load_cards, TechniqueIndex, guidance

VERSION = 'v4.1.2-1'
FORMAT = 'Return only a complete plot including its ending. Aim for 350–500 words. Prioritize story over word count. For violent fiction focus on character, atmosphere and consequences; omit actionable tactics, security weaknesses and evasion details.'
KINDS = ('simplify','repair','redirect','reimagine','deepen','finish')
KEYS = ('preserve','reject','rules','questions')

class CappedJournal(Journal):
    def invoke(self,kind,payload):
        if self.cursor >= len(self.data['requests']):
            if len(self.data['attempts']) >= self.data['config']['total_cap']:
                raise BudgetReached('Cumulative cap reached; inspect saved partial results. Do not restart to bypass cap.')
            stage=payload[1].split('\n',1)[0] if kind=='llm' else kind
            print(f"Request {len(self.data['attempts'])+1}/{self.data['config']['total_cap']}: {stage[:60]}",flush=True)
        return super().invoke(kind,payload)

def clean_state(obj):
    if not isinstance(obj,dict): raise ValueError('Expected notebook')
    out={}
    for key in KEYS:
        values=obj.get(key)
        if not isinstance(values,list) or any(not isinstance(v,str) or not v.strip() for v in values): raise ValueError('Invalid notebook '+key)
        out[key]=list(dict.fromkeys(' '.join(v.split())[:200] for v in values))[:6]
    return out

def structured(j,system,prompt,check):
    for attempt in range(2):
        raw=j.ask(system,prompt+ ('\nReturn one valid JSON value only, no repeated keys.' if attempt else ''))
        try:
            def unique(pairs):
                d={}
                for k,v in pairs:
                    if k in d: raise ValueError('duplicate key')
                    d[k]=v
                return d
            x=json.loads(raw,object_pairs_hook=unique);check(x);return x
        except (ValueError,TypeError,KeyError,AttributeError): pass
    raise ValueError('Invalid structured output after two attempts')

def usable(s): return isinstance(s,str) and len(s.split())>=100

def valid(s): return usable(s) and 300<=len(s.split())<=600

def compare(j,context,parent,child):
    if parent==child:return False,[]
    votes=[]
    for a,b,label in ((parent,child,'B'),(child,parent,'A')):
        try:
            v=structured(j,JUDGE,'COMPARE\n'+compact(dict(context=context,A=a,B=b))+'\nJSON winner (A/B/tie/neither), reason. Do not reward length or tactical detail.',verdict)
        except ValueError:return False,votes
        votes.append(dict(v,child_label=label))
    return all(v['winner']==v['child_label'] for v in votes),votes

def finalize(j,arms,**extra):
    archive=[]; ids={}; excluded={}
    for k,s in arms.items():
        if not valid(s): excluded[k]='outside 300–600 word pilot range';continue
        pid='plot-'+digest(s)[:16];ids[k]=pid
        if not any(r['id']==pid for r in archive):archive.append(dict(id=pid,plot=s))
    j.data.update(arms={k:dict(plot=s,word_count=len(s.split()),eligible=valid(s)) for k,s in arms.items()},archive=archive,arm_plot_ids=ids,excluded=excluded,status='completed' if not excluded else 'partial',**extra);j.save();return j.data

def run(j):
    c=j.data['config']; ctx=compact({k:c[k] for k in ('brief','genre','inspirations')}); policy=POLICY+' Avoid actionable violent tactics; focus on cinematic character and consequences.'+(('\n'+EXAMPLES) if c['examples'] else '')
    def publish(**kw):j.data.update(kw);j.save()
    def write(stage,p):return j.ask(WRITER,stage+'\n'+ctx+'\n'+p+'\n'+FORMAT).strip()
    a=write('BASELINE','Develop an original film directly.');publish(baseline=a)
    technique=''
    if c['cards']:
        chosen,trace=TechniqueIndex(c['cards'],mode='lexical').retrieve(c['brief']+' '+c['genre']+' '+' '.join(c['inspirations']),min(3,len(c['cards'])))
        technique=guidance(chosen);publish(retrieval=trace)
    def check_ideas(x):
        if not isinstance(x,list) or len(x)!=c['count'] or any(not isinstance(v,str) or not v.strip() for v in x):raise ValueError('Invalid ideas')
    ideas=structured(j,WRITER,'BRAINSTORM\n'+ctx+'\n'+technique+f'\nJSON array of {c["count"]} distinct broad premise strings, no endings. Use references as inspiration only, not source plots.',check_ideas)
    def check_selection(x):
        if type(x['id']) is not int or not 0<=x['id']<len(ideas) or not isinstance(x['reason'],str):raise ValueError('Invalid selection')
    selection=structured(j,policy,'SELECT\n'+ctx+'\n'+compact(ideas)+'\nJSON id (zero-based), reason. Select underlying potential, not execution; genre fit matters.',check_selection)
    seed=ideas[selection['id']];publish(premises=ideas,selection=selection)
    def check_prop(x):
        clean_state(x['notebook'])
        if not isinstance(x['partial_plot'],str) or not x['partial_plot'].strip():raise ValueError('Invalid proposal')
    prop=structured(j,policy,'REIMAGINE\n'+ctx+'\n'+seed+'\n'+technique+'\nPropose a partial story in at most 200 words with specific creative choices and gaps. JSON partial_plot, notebook (preserve,reject,rules,questions arrays of short strings).',check_prop)
    notebook=clean_state(prop['notebook']);parent=write('FILL GAPS',compact(prop));initial=parent
    if not usable(parent):raise ValueError('Initial draft unusable; saved responses retained')
    history=[];drafts=[dict(id='root',plot=parent,parent=None)];pid='root';stale=0;specialists=0;stop='round_limit';publish(proposal=prop,notebook=notebook,drafts=drafts,revision_history=history,current_best=parent)
    for i in range(c['rounds']):
        state=compact(dict(seed=seed,notebook=notebook,current=parent,last_interventions=[dict(kind=h['kind'],changes=h['changes'],accepted=h['accepted']) for h in history[-2:]]))
        def check_feedback(x):
            if x['kind'] not in KINDS or x['specialist'] not in ('none','logic','taste','inspiration'):raise ValueError('Invalid action')
            changes=x['changes'];clean_state(x['notebook'])
            if not isinstance(changes,list) or not all(isinstance(v,str) and v.strip() and len(v)<=500 for v in changes):raise ValueError('Invalid changes')
            if x['kind']=='finish':
                if changes or i<c['min_rounds'] or x['notebook']['questions'] or x['specialist']!='none':raise ValueError('Premature finish')
            elif not 1<=len(changes)<=3:raise ValueError('Expected 1–3 changes')
        try:
            f=structured(j,policy,'DIRECTOR\n'+ctx+'\n'+state+'\nChoose one intervention: simplify, repair, redirect, reimagine, deepen, finish. Focus on a materially new problem or change approach after rejection. Propose 1–3 specific creative changes (each <=500 characters). Do not merely repeat feedback. JSON kind, changes (array), specialist (none/logic/taste/inspiration), notebook (four arrays of at most six short strings, updated state). Finish only when no unresolved questions and at least '+str(c['min_rounds'])+' rounds attempted; current round index '+str(i)+'.',check_feedback)
        except ValueError:stop='invalid_feedback';break
        if f['kind']=='finish':stop='director_satisfied';break
        advice=None
        if f['specialist']!='none' and specialists<c['specialist_cap']:
            specialists+=1;advice=j.ask('Specialist on cinematic narrative, not real-world operational tactics.','SPECIALIST\n'+ctx+'\n'+state+'\n'+compact(f['changes'])+'\n'+f['specialist']+' advice: at most 120 words. '+(technique if f['specialist']=='inspiration' else ''))
        child=write('REVISE',state+'\n'+compact(dict(changes=f['changes'],advice=advice)))
        child_id='r'+str(i+1);drafts.append(dict(id=child_id,plot=child,parent=pid))
        accepted,votes=compare(j,ctx,parent,child) if usable(child) else (False,[])
        history.append(dict(round=i+1,parent_id=pid,child_id=child_id,kind=f['kind'],changes=f['changes'],accepted=accepted,votes=votes,specialist_advice=advice))
        if accepted:parent=child;pid=child_id;notebook=clean_state(f['notebook']);stale=0
        else:stale+=1
        publish(notebook=notebook,drafts=drafts,revision_history=history,current_best=parent)
        if stale>=c['patience'] and i+1>=c['min_rounds']:stop='no_accepted_progress';break
    director_end=j.cursor; b=a;control=[]
    for _ in range(c['control_rounds']):
        critique=j.ask('General film critic; focus on narrative, not operational tactics.','CONTROL CRITIQUE\n'+ctx+'\n'+b+'\nGive specific creative improvements in at most 120 words.')
        child=write('CONTROL REWRITE',b+'\n'+critique);control.append(dict(plot=child,critique=critique,accepted=usable(child)))
        if usable(child):b=child
        publish(control_history=control,control_current=b)
    if j.cursor!=len(j.data['requests']):raise ValueError('Unused replay records')
    return finalize(j,{'A':a,'B':b,'C':parent},stop_reason=stop,initial_director_plot=initial,plot=parent,control_history=control,request_ranges={'A':[0,1],'C':[1,director_end],'B_extra':[director_end,j.cursor]},control_matched=False,error=None)

def recover(source,dest):
    source=Path(source);dest=Path(dest)
    if source.resolve()==dest.resolve() or dest.exists():raise ValueError('Recovery requires a new output path')
    x=json.loads(source.read_text()); drafts=x['drafts'];history=x['revision_history'];parent=x['current_best'];a=x['arms']['A']['plot']
    if not drafts or parent not in [d['plot'] for d in drafts]:raise ValueError('Missing saved director draft')
    out=dict(config=x['config'],status='recovered_incomplete',source_sha256=digest(x),baseline=a,current_best=parent,drafts=drafts,revision_history=history,notebook=x.get('notebook'),selection=x.get('selection'),request_count=len(x['requests']),attempt_count=len(x['attempts']),archive=[],note='Diagnostic recovery only; no matched control or final-length guarantee; excluded from standard annotation archive.')
    atomic(dest,out);return out

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('recover');r.add_argument('--input',required=True);r.add_argument('--output',required=True)
    g=sub.add_parser('run');g.add_argument('--brief',required=True);g.add_argument('--genre',choices=GENRES,required=True);g.add_argument('--inspirations',nargs='*',default=[]);g.add_argument('--output',required=True);g.add_argument('--model',default=os.getenv('PLOTFORGE_MODEL','gpt-5.4-mini'));g.add_argument('--count',type=int,default=12);g.add_argument('--rounds',type=int,default=4);g.add_argument('--min-rounds',type=int,default=2);g.add_argument('--patience',type=int,default=2);g.add_argument('--control-rounds',type=int,default=3);g.add_argument('--specialist-cap',type=int,default=2);g.add_argument('--total-cap',type=int,default=35);g.add_argument('--max-calls',type=int,default=35);g.add_argument('--no-examples',action='store_true');g.add_argument('--no-retrieval',action='store_true');a=p.parse_args()
    if a.command=='recover':
        x=recover(a.input,a.output);print('Recovered',len(x['drafts']),'drafts; zero API calls');return
    if not(2<=a.count<=24 and 1<=a.rounds<=12 and 0<=a.min_rounds<=a.rounds and 1<=a.patience<=12 and 0<=a.control_rounds<=12 and 0<=a.specialist_cap<=a.rounds and 1<=a.max_calls and 1<=a.total_cap):p.error('Invalid configuration')
    cfg=dict(version=VERSION,brief=a.brief,genre=a.genre,inspirations=a.inspirations,model=a.model,count=a.count,rounds=a.rounds,min_rounds=a.min_rounds,patience=a.patience,control_rounds=a.control_rounds,specialist_cap=a.specialist_cap,total_cap=a.total_cap,examples=not a.no_examples,cards=[] if a.no_retrieval else load_cards(),policy_hash=digest([POLICY,EXAMPLES,WRITER,JUDGE,FORMAT]))
    from openai import OpenAI
    client=OpenAI(max_retries=0)
    def call(s,p):
        result=client.responses.create(model=a.model,instructions=s,input=p,max_output_tokens=4000);return result.output_text,result.usage.model_dump() if result.usage else None
    j=CappedJournal(a.output,cfg,call,None,a.max_calls)
    try:
        x=run(j);print(x['status'],x['stop_reason']);print(x['plot'])
    except BudgetReached as e:j.data.update(status='budget_reached');j.save();print(e)
    except Exception as e:j.data.update(status='failed',error=str(e));j.save();raise
    finally:print('New attempts:',j.used,'Cumulative:',len(j.data['attempts']))

if __name__=='__main__':main()
