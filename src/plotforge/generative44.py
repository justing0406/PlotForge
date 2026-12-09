# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
"""V4.4B: brief-conditioned 4-bit QLoRA, matched generation and evaluation."""
import argparse, csv, hashlib, json, random, re, time, math
from collections import Counter, defaultdict
from pathlib import Path
from . import cinematic421 as c
from . import cinematic_dataset as old
FIELDS=("generic","aligned","abstract")
SPLITS=('train','validation','test')
MODEL='Qwen/Qwen2.5-7B-Instruct'

def read_jsonl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding='utf8').splitlines() if s.strip()]
def fresh(p):
    p=Path(p)
    if p.exists():raise ValueError('Output already exists: '+str(p))
    return p

def verify_data(path):
    p=Path(path);r=old.load_json(p/'report.json')
    for name,h in r['files'].items():
        if hashlib.sha256((p/name).read_bytes()).hexdigest()!=h:raise ValueError('Dataset changed: '+name)
    return r

def encode(tok,row,maxlen):
    m=row['messages'];prefix=tok.apply_chat_template(m[:-1],tokenize=True,add_generation_prompt=True);full=tok.apply_chat_template(m,tokenize=True,add_generation_prompt=False)
    if full[:len(prefix)]!=prefix or len(full)<=len(prefix):raise ValueError('Chat template prefix mismatch')
    if len(full)>maxlen:raise ValueError('Example exceeds max length; do not silently truncate')
    return dict(input_ids=full,attention_mask=[1]*len(full),labels=[-100]*len(prefix)+full[len(prefix):])

def collate(rows,pad):
    import torch
    n=max(len(r['input_ids']) for r in rows)
    return {k:torch.tensor([r[k]+[v]*(n-len(r[k])) for r in rows],dtype=torch.long) for k,v in [('input_ids',pad),('attention_mask',0),('labels',-100)]}

def load_quantized(model,revision):
    import torch
    from transformers import AutoModelForCausalLM,BitsAndBytesConfig
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    return AutoModelForCausalLM.from_pretrained(model,revision=revision,quantization_config=config,device_map={'':0},torch_dtype=dtype,trust_remote_code=False)

def train(a):
    import torch, transformers, peft, accelerate
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required for this training recipe')
    if not re.fullmatch('[0-9a-f]{40}',a.revision):raise ValueError('Pin the base model to a 40-character commit SHA')
    report=verify_data(a.data);out=fresh(a.output);set_seed(a.seed)
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision,trust_remote_code=False)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    ds={s:[encode(tok,r,a.max_length) for r in read_jsonl(Path(a.data)/f'{a.arm}_{s}.jsonl')] for s in ('train','validation')}
    bf=torch.cuda.is_bf16_supported()
    model=load_quantized(a.model,a.revision)
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False
    model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    model.print_trainable_parameters();out.mkdir(parents=True)
    meta=dict(model=a.model,revision=a.revision,arm=a.arm,seed=a.seed,epochs=a.epochs,learning_rate=a.lr,max_length=a.max_length,batch=1,gradient_accumulation=8,dataset=report,versions=dict(torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,accelerate=accelerate.__version__,bitsandbytes=__import__('bitsandbytes').__version__),tokens={s:dict(total=sum(len(r['input_ids']) for r in rs),supervised=sum(sum(v!=-100 for v in r['labels']) for r in rs)) for s,rs in ds.items()},trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),status='started',quantization='nf4-double')
    old.atomic(out/'training.json',meta)
    args=TrainingArguments(output_dir=str(out/'checkpoints'),num_train_epochs=a.epochs,learning_rate=a.lr,per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=8,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},bf16=bf,fp16=not bf, label_names=["labels"],eval_strategy='epoch',save_strategy='epoch',logging_steps=1,report_to=[],seed=a.seed,data_seed=a.seed,load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,prediction_loss_only=True,save_total_limit=2,remove_unused_columns=False)
    trainer=Trainer(model=model,args=args,train_dataset=ds['train'],eval_dataset=ds['validation'],data_collator=lambda rows:collate(rows,tok.pad_token_id),processing_class=tok)
    start=time.monotonic();initial=trainer.evaluate();trainer.train();final=trainer.evaluate();trainer.save_model(str(out/'adapter'));tok.save_pretrained(out/'adapter');meta.update(status='complete',initial_validation=initial,final_validation=final,history=trainer.state.log_history,seconds=time.monotonic()-start,steps=trainer.state.global_step);old.atomic(out/'training.json',meta)

def generate(a):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
    from peft import PeftModel
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
    if not re.fullmatch('[0-9a-f]{40}',a.revision):raise ValueError('Pin model revision')
    briefs=old.load_json(a.briefs)
    if a.brief_count:
        buckets=defaultdict(list)
        for b in briefs:buckets[b['genre']].append(b)
        briefs=[rs[i] for i in range(max(map(len,buckets.values()),default=0)) for rs in buckets.values() if i<len(rs)][:a.brief_count]
    if not briefs or len({b['id'] for b in briefs})!=len(briefs):raise ValueError('Invalid briefs')
    cfg=dict(model=a.model,revision=a.revision,arm=a.arm,briefs=briefs,count=a.count,seed=a.seed,temperature=.9,top_p=.95,max_new_tokens=192, prompt_suffix=" Return one concise 25–65 word premise, no title or explanation.", quantization="nf4-double")
    if a.arm!='base':
        root=Path(a.adapter);meta=old.load_json(root/'training.json')
        if (meta['status'],meta['model'],meta['revision'],meta['arm'])!=('complete',a.model,a.revision,a.arm):raise ValueError('Adapter mismatch')
        cfg['training_sha256']=old.sha(meta);cfg['adapter_sha256']=hashlib.sha256((root/'adapter'/'adapter_model.safetensors').read_bytes()).hexdigest()
    p=Path(a.output);d=old.load_json(p) if p.exists() else dict(config=cfg,items=[])
    if d['config']!=cfg:raise ValueError('Generation config changed')
    done={(x['brief_id'],x['sample']) for x in d['items']}
    if len(done)==len(briefs)*a.count:return
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision,trust_remote_code=False)
    model=load_quantized(a.model,a.revision)
    if a.arm!='base':model=PeftModel.from_pretrained(model,Path(a.adapter)/'adapter')
    model.eval()
    for b in briefs:
        for i in range(a.count):
            if (b['id'],i) in done:continue
            seed=int(old.sha([a.seed,b['id'],i])[:8],16);set_seed(seed)
            prompt=tok.apply_chat_template([{'role':'user','content':b['brief']+' Return one concise 25–65 word premise, no title or explanation.'}],tokenize=True,add_generation_prompt=True,return_tensors='pt').to('cuda')
            with torch.inference_mode():y=model.generate(prompt,attention_mask=torch.ones_like(prompt),do_sample=True,temperature=.9,top_p=.95,max_new_tokens=192,pad_token_id=tok.eos_token_id)
            completion=y[0,prompt.shape[1]:];text=tok.decode(completion,skip_special_tokens=True).strip()
            d['items'].append(dict(id=old.sha([a.arm,b['id'],i])[:20],brief_id=b['id'],genre=b['genre'],brief=b['brief'],sample=i,text=text,seed=seed,generated_tokens=len(completion),hit_limit=len(completion)==192));old.atomic(p,d)
    print(len(d['items']),'generated')

def overlap(text,refs):
    a=old.shingles(text);best=(0.,None)
    for fid,b in refs:
        v=len(a&b)/len(a|b) if a|b else 0.
        if v>best[0]:best=(v,fid)
    return best

def blind(paths,data,out):
    out=fresh(out);verify_data(data);runs=[old.load_json(p) for p in paths];arms=[r['config']['arm'] for r in runs]
    if len(arms)!=len(set(arms)) or len(arms)<2:raise ValueError('Need distinct arms')
    configs=[{k:v for k,v in r['config'].items() if k not in ('arm','training_sha256','adapter_sha256')} for r in runs]
    if any(x!=configs[0] for x in configs):raise ValueError('Generation protocols differ')
    expected={(b['id'],i) for b in configs[0]['briefs'] for i in range(configs[0]['count'])}
    refs=[(f['film_id'],old.shingles(t)) for f in read_jsonl(Path(data)/'provenance.jsonl') for t in f['representations'].values()]
    items=[]
    for r in runs:
        if len(r['items'])!=len(expected) or {(x['brief_id'],x['sample']) for x in r['items']}!=expected:raise ValueError('Incomplete or duplicate samples')
        for x in r['items']:
            score,fid=overlap(x['text'],refs);items.append({**x,'arm':r['config']['arm'],'max_lexical_overlap':score,'nearest_film_id':fid})
    random.Random(42).shuffle(items);out.mkdir(parents=True)
    key={};public=[]
    for i,x in enumerate(items):
        ident=f'idea-{i+1:04d}';key[ident]=x;public.append(dict(id=ident,genre=x['genre'],brief=x['brief'],idea=x['text'],rating='',originality='',genre_fit='',notes=''))
    with (out/'review.csv').open('w',newline='',encoding='utf8') as h:w=csv.DictWriter(h,fieldnames=list(public[0]));w.writeheader();w.writerows(public)
    old.atomic(out/'private_key.json',key)
    print(len(public),'blind examples; keep private key away from raters')

def report(review,keypath,out):
    key=old.load_json(keypath);rows=list(old.rows(review));seen=set();scores=defaultdict(list);groups=defaultdict(list)
    for r in rows:
        ident=r['id'];x=key[ident]
        if ident in seen or any(r[k]!=x[v] for k,v in [('idea','text'),('brief','brief'),('genre','genre')]):raise ValueError('Duplicate or altered review')
        seen.add(ident)
        if not r['rating'].strip() or r.get('rating_source','human').lower() not in ('human','human_original'):continue
        rating=float(r['rating']);o=float(r['originality']) if r['originality'] else None;g=float(r['genre_fit']) if r['genre_fit'] else None
        if not all(1<=v<=5 for v in (rating,o,g) if v is not None):raise ValueError('Ratings must be 1–5')
        scores[x['arm']].append((rating,o,g));groups[x['arm'],x['brief_id']].append(rating>=4)
    def mean(v):return sum(v)/len(v) if v else None
    result={}
    for arm in sorted({x['arm'] for x in key.values()}):
        xs=scores[arm];allitems=[x for x in key.values() if x['arm']==arm];by=defaultdict(list)
        for x in allitems:by[x['brief_id']].append(old.shingles(x['text']))
        similarities=[len(a&b)/len(a|b) if a|b else 1. for rs in by.values() for i,a in enumerate(rs) for b in rs[i+1:]]
        result[arm]=dict(generated=len(allitems),rated=len(xs),acceptance=mean([v[0]>=4 for v in xs]),mean_rating=mean([v[0] for v in xs]),originality=mean([v[1] for v in xs if v[1] is not None]),genre_fit=mean([v[2] for v in xs if v[2] is not None]),best_of_n=mean([any(v) for (ar,b),v in groups.items() if ar==arm and len(v)==len(by[b])]),mean_within_brief_lexical_similarity=mean(similarities),mean_source_overlap=mean([x['max_lexical_overlap'] for x in allitems]),exact_normalized_duplicates=len(allitems)-len({old.norm(x['text']) for x in allitems}),empty=sum(not x['text'] for x in allitems),hit_limit=sum(x['hit_limit'] for x in allitems))
    old.atomic(fresh(out),dict(arms=result,limitations='Descriptive single-reviewer results; lexical similarity is not semantic originality. Missing ratings not imputed. Best-of-n only fully rated brief groups.'))
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    for name in ('train','generate'):
        q=s.add_parser(name);q.add_argument('--model',default=MODEL);q.add_argument('--revision',required=True);q.add_argument('--arm',choices=FIELDS if name=='train' else ('base',*FIELDS,'dpo'),required=True);q.add_argument('--output',required=True);q.add_argument('--seed',type=int,default=42)
        if name=='train':q.add_argument('--data',required=True);q.add_argument('--epochs',type=int,default=2);q.add_argument('--lr',type=float,default=1e-4);q.add_argument('--max-length',type=int,default=512)
        else:q.add_argument('--adapter');q.add_argument('--briefs',default='data/v421_eval_briefs.json');q.add_argument('--brief-count',type=int,default=0);q.add_argument('--count',type=int,default=5)
    q=s.add_parser('blind');q.add_argument('--runs',nargs='+',required=True);q.add_argument('--data',required=True);q.add_argument('--output',required=True)
    q=s.add_parser('report');q.add_argument('--review',required=True);q.add_argument('--key',required=True);q.add_argument('--output',required=True)
    a=p.parse_args()
    if a.cmd=='train':
        if min(a.epochs,a.lr,a.max_length)<=0:p.error('Positive training parameters required')
        train(a)
    elif a.cmd=='generate':
        if a.count<1 or a.brief_count<0 or (a.arm!='base' and not a.adapter):p.error('Invalid generation parameters')
        generate(a)
    elif a.cmd=='blind':blind(a.runs,a.data,a.output)
    else:report(a.review,a.key,a.output)
if __name__=='__main__':main()
