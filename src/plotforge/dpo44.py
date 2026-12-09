# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
"""Experimental DPO on original human preference pairs, initialized from a completed V4.4 SFT adapter."""
import argparse,hashlib,json,math,random,re,time
from pathlib import Path
from collections import defaultdict
from . import cinematic_dataset as old
from . import generative44 as g

def validate_pairs(rows,reserved):
    blocked={old.norm(x['brief']) for x in reserved}; groups=defaultdict(set); responses=defaultdict(set);seen=set();positive=set()
    for r in rows:
        s=r['split'];p=old.norm(r['prompt']);a=old.norm(r['chosen']);b=old.norm(r['rejected'])
        if s not in ('train','validation','test') or not all((p,a,b)) or a==b or p in blocked or r.get('supervision')!='inferred_same_rater_absolute_ratings':raise ValueError('Invalid or reserved preference pair')
        key=(p,a,b)
        if key in seen:raise ValueError('Duplicate pair; aggregate rater conflicts before training')
        seen.add(key);groups[p].add(s);responses[a].add(s);responses[b].add(s)
        if s=='train':positive.add(a)
    if any(len(v)>1 for v in (*groups.values(),*responses.values())):raise ValueError('Preference split leakage')
    if any((p,b,a) in seen for p,a,b in seen):raise ValueError('Conflicting pair directions')
    if len(positive)<30 or len({old.norm(r['prompt']) for r in rows if r['split']=='train'})<10 or not all(any(r['split']==s for r in rows) for s in ('train','validation','test')):raise ValueError('Insufficient preference data: require 30 distinct train positives, 10 train briefs, nonempty validation/test; pilot minimum, not a statistical guarantee')

def loss(pc,pr,rc,rr,beta):
    import torch.nn.functional as F
    return -F.logsigmoid(beta*((pc-pr)-(rc-rr))).mean()

def logp(model,batch):
    import torch
    import torch.nn.functional as F
    y=batch['labels'][:,1:];mask=y!=-100;safe=y.masked_fill(~mask,0)
    logits=model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],use_cache=False).logits[:,:-1,:]
    # Gather only completion positions before FP32 softmax; avoids full prompt vocabulary gradients.
    values=F.log_softmax(logits[mask].float(),dim=-1).gather(1,safe[mask].unsqueeze(1)).sum()
    return values

def train(a):
    import torch
    from transformers import AutoTokenizer,set_seed
    from peft import PeftModel,prepare_model_for_kbit_training
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    root=Path(a.adapter);meta=old.load_json(root/'training.json');out=g.fresh(a.output)
    if meta['status']!='complete' or meta['arm'] not in g.FIELDS or meta.get('quantization')!='nf4-double':raise ValueError('Need completed V4.4 SFT adapter')
    rows=g.read_jsonl(a.pairs);reserved=old.load_json(a.reserved);validate_pairs(rows,reserved)
    set_seed(a.seed);tok=AutoTokenizer.from_pretrained(meta['model'],revision=meta['revision'],trust_remote_code=False)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=g.load_quantized(meta['model'],meta['revision']);model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False});model=PeftModel.from_pretrained(model,root/'adapter',is_trainable=True);model.config.use_cache=False
    def batch(prompt,text):
        x=g.encode(tok,dict(messages=[dict(role='user',content=prompt),dict(role='assistant',content=text)]),a.max_length)
        return {k:v.to('cuda') for k,v in g.collate([x],tok.pad_token_id).items()}
    data=defaultdict(list);model.eval();out.mkdir(parents=True)
    # Reference is the unmodified SFT adapter, evaluated once before any updates.
    with torch.no_grad():
        for r in rows:
            c=batch(r['prompt'],r['chosen']);b=batch(r['prompt'],r['rejected']);rc=float(logp(model,c));rr=float(logp(model,b));data[r['split']].append((r,rc,rr))
    old.atomic(out/'reference.json',[dict(pair=r,chosen_logp=c,rejected_logp=b) for rs in data.values() for r,c,b in rs])
    params=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=a.lr);rng=random.Random(a.seed);hist=[];best=float('inf');start=time.monotonic()
    def one(row):
        r,rc,rr=row;pc=logp(model,batch(r['prompt'],r['chosen']));pr=logp(model,batch(r['prompt'],r['rejected']));return loss(pc,pr,rc,rr,a.beta)
    def evaluate(s):
        model.eval()
        with torch.no_grad():return sum(float(one(r)) for r in data[s])/len(data[s])
    initial=evaluate('validation');steps=0
    for epoch in range(a.epochs):
        model.train();rs=list(data['train']);rng.shuffle(rs);values=[]
        for i in range(0,len(rs),a.accumulation):
            chunk=rs[i:i+a.accumulation];opt.zero_grad(set_to_none=True)
            for r in chunk:
                v=one(r)
                if not torch.isfinite(v):raise RuntimeError('Nonfinite DPO loss')
                values.append(float(v.detach()));(v/len(chunk)).backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();steps+=1
        val=evaluate('validation');hist.append(dict(epoch=epoch+1,train_loss=sum(values)/len(values),validation_loss=val));print(hist[-1],flush=True)
        if val<best:best=val;model.save_pretrained(out/'adapter');tok.save_pretrained(out/'adapter')
    report=dict(status='complete',arm='dpo',model=meta['model'],revision=meta['revision'],quantization='nf4-double',reference_training_sha256=old.sha(meta),reference_adapter_sha256=hashlib.sha256((root/'adapter'/'adapter_model.safetensors').read_bytes()).hexdigest(),pairs_sha256=hashlib.sha256(Path(a.pairs).read_bytes()).hexdigest(),beta=a.beta,lr=a.lr,seed=a.seed,epochs=a.epochs,initial_validation_loss=initial,best_validation_loss=best,history=hist,steps=steps,seconds=time.monotonic()-start,counts={s:len(v) for s,v in data.items()})
    old.atomic(out/'training.json',report)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pairs',required=True);p.add_argument('--adapter',required=True);p.add_argument('--output',required=True);p.add_argument('--reserved',default='data/v421_eval_briefs.json');p.add_argument('--epochs',type=int,default=1);p.add_argument('--lr',type=float,default=5e-6);p.add_argument('--beta',type=float,default=.1);p.add_argument('--max-length',type=int,default=512);p.add_argument('--accumulation',type=int,default=4);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if min(a.epochs,a.lr,a.beta,a.max_length,a.accumulation)<=0:p.error('Positive training settings required')
    train(a)
if __name__=='__main__':main()
