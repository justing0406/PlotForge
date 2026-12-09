"""CLI and provider adapter. AI-generated starter implementation."""
import argparse, json, time, os
from dataclasses import asdict
from pathlib import Path
from .core import Engine, CRITERIA
from .diversity import explore
from .planning import planned

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--brief',required=True)
    p.add_argument('--model',default=os.getenv('PLOTFORGE_MODEL'))
    p.add_argument('--method',choices=['baseline','iterative','search','diverse','planned','rag','trajectory'],default='search')
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--width',type=int,default=2)
    p.add_argument('--no-branching',action='store_true')
    p.add_argument('--no-originality-critic',action='store_true')
    p.add_argument('--output',default='run.json')
    p.add_argument('--concept-count',type=int,default=16)
    p.add_argument('--keep',type=int,default=3)
    p.add_argument('--mmr-weight',type=float,default=.65)
    p.add_argument('--no-tropes',action='store_true')
    p.add_argument('--no-mmr',action='store_true')
    p.add_argument('--embedding-model',default='text-embedding-3-small')
    p.add_argument('--plan-repairs',type=int,default=1,choices=range(4))
    p.add_argument('--replay-pool',help='Reuse selected concepts (planned/rag) or unlock their premises (trajectory)')
    p.add_argument('--retrieval-mode',choices=['hybrid','dense','lexical'],default='hybrid')
    p.add_argument('--retrieval-k',type=int,default=3)
    p.add_argument('--no-rerank',action='store_true')
    p.add_argument('--technique-data',default=None)
    p.add_argument('--index-cache',default='runs/technique_index.json')
    p.add_argument('--premise-count',type=int,default=3)
    p.add_argument('--trajectory-count',type=int,default=8)
    p.add_argument('--trajectory-keep',type=int,default=1)
    p.add_argument('--no-retrieval',action='store_true')
    p.add_argument('--no-compact-plan',action='store_true')
    p.add_argument('--recover-run',help='Recover schema-valid premise/trajectory batches from an earlier V2.4 log')
    p.add_argument('--preference-model',help='Trained V3 ranking model for trajectory search')
    a=p.parse_args()
    if a.preference_model and a.method!='trajectory': p.error('--preference-model requires trajectory')
    if a.recover_run and a.method!='trajectory': p.error('--recover-run requires trajectory')
    if a.replay_pool and a.method not in ('planned','rag','trajectory'): p.error('--replay-pool requires planned, rag or trajectory')
    if not a.model: p.error('Provide --model or PLOTFORGE_MODEL')
    from openai import OpenAI
    client=OpenAI()
    logs=[]
    def call(system,prompt):
        t=time.monotonic()
        response=client.responses.create(model=a.model,instructions=system,input=prompt,max_output_tokens=6000 if a.method in ('diverse','planned','rag','trajectory') else 3000)
        output=response.output_text
        logs.append({'system':system,'prompt':prompt,'output':output,'seconds':time.monotonic()-t,'usage':response.usage.model_dump() if response.usage else None})
        if not output: raise RuntimeError('Model returned no text')
        return output
    embedding_logs=[]
    def embed(texts):
        t=time.monotonic()
        response=client.embeddings.create(model=a.embedding_model,input=texts)
        embedding_logs.append({'model':a.embedding_model,'seconds':time.monotonic()-t,'usage':response.usage.model_dump() if response.usage else None})
        return [item.embedding for item in sorted(response.data,key=lambda item:item.index)]
    engine=Engine(call)
    result={'config':vars(a),'calls':logs}
    try:
        if a.method=='trajectory':
            from .trajectory import trajectory_search
            from .retrieval import TechniqueIndex, load_cards, DEFAULT_DATA
            roles=tuple(r for r in CRITERIA if not(a.no_originality_critic and r=='originality'))
            result['embedding_calls']=embedding_logs
            replay=json.loads(Path(a.replay_pool).read_text()) if a.replay_pool else None
            retriever=None if a.no_retrieval else TechniqueIndex(load_cards(a.technique_data or DEFAULT_DATA),embed,a.retrieval_mode,a.index_cache,a.embedding_model)
            recovery=json.loads(Path(a.recover_run).read_text()) if a.recover_run else None
            if recovery is not None:
                for key in ('brief','model','premise_count','trajectory_count','replay_pool','no_retrieval','retrieval_mode','retrieval_k','no_rerank','technique_data','embedding_model'):
                    if recovery.get('config',{}).get(key)!=getattr(a,key): raise ValueError('Recovery configuration mismatch: '+key)
            from .preferences import load_model
            preference_model=load_model(a.preference_model) if a.preference_model else None
            result.update(trajectory_search(engine,embed,a.brief,retriever,replay,a.premise_count,a.trajectory_count,a.trajectory_keep,a.mmr_weight,a.retrieval_k,not a.no_rerank,roles,not a.no_compact_plan,not a.no_mmr,a.plan_repairs,recovery,preference_model))
        elif a.method in ('planned','rag'):
            roles=tuple(r for r in CRITERIA if not(a.no_originality_critic and r=='originality'))
            result['embedding_calls']=embedding_logs
            replay=json.loads(Path(a.replay_pool).read_text()) if a.replay_pool else None
            retriever=None
            if a.method=='rag':
                from .retrieval import TechniqueIndex, load_cards, DEFAULT_DATA
                retriever=TechniqueIndex(load_cards(a.technique_data or DEFAULT_DATA),embed,a.retrieval_mode,a.index_cache,a.embedding_model)
            result.update(planned(engine,embed,a.brief,a.concept_count,a.keep,a.mmr_weight,not a.no_tropes,not a.no_mmr,roles,a.plan_repairs,replay,retriever,a.retrieval_k,not a.no_rerank))
        elif a.method=='diverse':
            roles=tuple(r for r in CRITERIA if not(a.no_originality_critic and r=='originality'))
            result['embedding_calls']=embedding_logs
            result.update(explore(engine,embed,a.brief,a.concept_count,a.keep,a.mmr_weight,not a.no_tropes,not a.no_mmr,roles))
        elif a.method=='search':
            roles=tuple(r for r in CRITERIA if not(a.no_originality_critic and r=='originality'))
            winner,archive=engine.search(a.brief,a.width,a.rounds,roles,not a.no_branching)
            result.update(plot=winner.plot,winner=asdict(winner),archive=[asdict(c) for c in archive],quality_gate_passed=not any(r['fatal'] for r in winner.reviews.values()))
        else:
            result['plot']=engine.baseline(a.brief) if a.method=='baseline' else engine.iterative(a.brief,a.rounds)
        print(result['plot'] or 'No valid candidate; inspect the run log.')
    except Exception as e:
        result['error']=str(e)
        raise
    finally:
        Path(a.output).parent.mkdir(parents=True,exist_ok=True)
        Path(a.output).write_text(json.dumps(result,indent=2))
if __name__=='__main__': main()
