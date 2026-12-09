# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
"""V4.2.1: curated, aligned cinematic supervision, not original generation."""
import argparse, csv, json, os, time, re
from collections import Counter, defaultdict
from pathlib import Path
from . import cinematic_dataset as old
VERSION='4.2.1'
FIELDS=('kernel','premise','foundation')
# Editorial seed list, not human ratings. Titles are matched against local corpus.
CURATED={
'psychological': ['The Conversation','Rear Window','Vertigo','Persona','Repulsion','Rosemary’s Baby','The Shining','Perfect Blue','Mulholland Drive','The Tenant','Caché','The Vanishing','Following','Memento','The Machinist','The Game','The Invitation','Black Swan','The Double Life of Veronique','Images','Seconds','The Others','The Sixth Sense','Jacob’s Ladder','The Innocents','The Wicker Man'],
'speculative': ['Being John Malkovich','Eternal Sunshine of the Spotless Mind','Stalker','Solaris','Brazil','Groundhog Day','The Truman Show','The Exterminating Angel','Videodrome','The Fly','The Thing','Alien','Timecrimes','Primer','The Man from Earth','Moon','Gattaca','The Purple Rose of Cairo','Pleasantville','The Science of Sleep','The City of Lost Children','Dark City','The Matrix','The Man Who Fell to Earth','The Adjustment Bureau','Inception'],
'absurdist': ['After Hours','Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb','Playtime','The Discreet Charm of the Bourgeoisie','The Phantom of Liberty','A Serious Man','Barton Fink','The Apartment','The King of Comedy','The Cable Guy','The Producers','Network','The Hudsucker Proxy','Adaptation','Synecdoche, New York','The Trial','The Firemen’s Ball','The Party','Kind Hearts and Coronets','The Ladykillers','The Death of Mr. Lazarescu','The Ice Storm','The Celebration'],
'human_conflict': ['Dog Day Afternoon','12 Angry Men','A Separation','High and Low','Rashomon','Ikiru','Yojimbo','The Bicycle Thief','Bicycle Thieves','The Graduate','The Last Detail','Glengarry Glen Ross','The Hustler','The Sweet Smell of Success','All About Eve','The Killing','The Insider','The Wrestler','Before Sunrise','Before Sunset','The Station Agent','The Lives of Others','The Hunt','The Guilty','The White Ribbon','The 400 Blows','The Treasure of the Sierra Madre','The Gunfighter','The Duellists','Paths of Glory'],
'visual_short': ["Geri's Game",'La Luna','Day & Night','Vincent','The Hedgehog in the Fog','La Jetée','Meshes of the Afternoon','The Red Balloon','Neighbours','The Wrong Trousers','Balance','Dimensions of Dialogue','The Man Who Planted Trees','The Big Shave','The Lunch Date','The Black Hole','The Tell-Tale Heart']}
FAMILIES={'star wars':r'^star wars\b','lord of the rings':r'^(lord of the rings|hobbit)\b','godfather':r'^godfather\b','alien':r'^(alien|aliens|alien 3|alien resurrection|prometheus)$','batman':r'^(batman\b|dark knight\b)','seven samurai':r'^(seven samurai|magnificent seven)$','yojimbo':r'^(yojimbo|fistful of dollars|last man standing)$','before trilogy':r'^before (sunrise|sunset|midnight)$','thing':r'^thing( from another world)?$','planet of the apes':r'\bplanet of the apes\b','ip man':r'^ip man\b','indiana jones':r'^(indiana jones|raiders of the lost ark)\b','toy story':r'^toy story\b','harry potter':r'^harry potter\b','terminator':r'^terminator\b','back to the future':r'^back to the future\b','rocky':r'^(rocky\b|creed\b)','die hard':r'\bdie hard\b','matrix':r'^matrix\b'}
def group(f,manual):
    t=old.norm(f['title']); fid=f['film_id']
    if fid in manual:return 'manual:'+manual[fid]
    for k,p in FAMILIES.items():
        if re.search(p,t):return 'family:'+k
    return 'title:'+t

def curate(source,count=200,manual=None,seed=42):
    if count<1:raise ValueError('count must be positive')
    manual=manual or {}; films=[dict(f) for f in source['films']]; ids={f['film_id'] for f in films}
    if set(manual)-ids or any(not isinstance(v,str) or not v.strip() for v in manual.values()):raise ValueError('Invalid manual family mapping')
    # Manual overrides propagate to all members of a recognized family.
    overrides={}
    for f in films:
        if f['film_id'] in manual:
            k=group(f,{})
            if k in overrides and overrides[k]!=manual[f['film_id']]:raise ValueError('Conflicting family overrides')
            overrides[k]=manual[f['film_id']]
    for f in films:
        k=group(f,{})
        f['group']='manual:'+overrides[k] if k in overrides else k
        f['split']=old.split_for(f['group'])
    wanted={old.norm(t.replace('’',"'")):cat for cat,ts in CURATED.items() for t in ts}
    hits=defaultdict(list); buckets=defaultdict(list)
    for f in films:
        t=old.norm(f['title'].replace('’',"'")); cat=wanted.get(t)
        f['curated_category']=cat;f['selection_reason']='editorial_seed' if cat else 'genre_decade_sample'
        if cat:hits[cat].append(f)
        else:buckets[(f['primary_genre'],f['year']//10)].append(f)
    # Prefer one film per known family in the selected corpus.
    out=[]; groups=set(); summaries=set()
    def add(f):
        h=old.sha(old.norm(f['summary']))
        if len(out)<count and f['group'] not in groups and h not in summaries:
            out.append(f);groups.add(f['group']);summaries.add(h)
    for cat in CURATED:
        for f in sorted(hits[cat],key=lambda f:(-f['mean_rating'],f['film_id'])):add(f)
    for k,v in buckets.items():v.sort(key=lambda f:old.sha([seed,f['film_id']]))
    keys=sorted(buckets,key=lambda k:old.sha([seed,k]))
    while len(out)<count and any(buckets.values()):
        for k in keys:
            if buckets[k]:add(buckets[k].pop())
    # Interleave curated and regular records and splits for pilot, not sorted by popularity.
    out.sort(key=lambda f:old.sha([seed,'extract',f['film_id']]))
    # Put up to 12 curated examples into the first 20, spread categories.
    first=[]
    for cat in CURATED:
        first.extend([f for f in out if f['curated_category']==cat][:2])
    chosen={f['film_id'] for f in first};out=first+[f for f in out if f['film_id'] not in chosen]
    return {'version':VERSION,'selection':{'requested':count,'selected':len(out),'source_candidates':len(films),'curated':sum(bool(f['curated_category']) for f in out),'missing_curated_titles':sorted(set(wanted)-{old.norm(f['title'].replace('’',"'")) for f in films}),'split_counts':dict(Counter(f['split'] for f in out)),'genre_counts':dict(Counter(f['primary_genre'] for f in out)),'decade_counts':dict(Counter(str(f['year']//10*10) for f in out))},'films':out}
SYSTEM=old.SYSTEM
PROMPT='Return only JSON: kernel, premise, foundation, grounded (boolean). Kernel: 8–35 words, the distinctive starting situation, not a theme or synopsis. Premise: 15–65 words, concrete dramatic setup without ending or names. Foundation: 10–55 words, transferable relationship or creative principle explaining what makes the setup distinctive. Preserve specificity; do not add a job, mystery, object, tragedy or twist absent from source. No generic praise or lists of themes. A non-speculative situation is equally valid. If the supplied material cannot establish the premise, set grounded false. Avoid operational details of harm.'
def validate(raw):
    x=json.loads(raw)
    if not isinstance(x,dict) or type(x.get('grounded')) is not bool:raise ValueError('Invalid grounded')
    for k,(lo,hi) in zip(FIELDS,[(8,35),(15,65),(10,55)]):
        if not isinstance(x.get(k),str) or not lo<=len(x[k].split())<=hi:raise ValueError('Invalid '+k)
    return {k:x[k] for k in (*FIELDS,'grounded')}
def extract(m,path,model,call,max_calls,total_cap):
    cfg=dict(version=VERSION,manifest_sha256=old.sha(m),model=model,prompt_sha256=old.sha([SYSTEM,PROMPT]));p=Path(path)
    d=old.load_json(p) if p.exists() else dict(config=cfg,records={},attempts=[])
    if d['config']!=cfg:raise ValueError('Use new cache for changed manifest/model/prompt')
    used=0
    for f in m['films']:
        fid=f['film_id']
        if fid in d['records']:continue
        if used>=max_calls or len(d['attempts'])>=total_cap:break
        ev=dict(film_id=fid,status='attempted');d['attempts'].append(ev);used+=1;old.atomic(p,d);t=time.monotonic()
        try:
            raw,usage=call(SYSTEM,PROMPT+'\n'+json.dumps({'genres':f['genres'],'summary':f['summary']},ensure_ascii=False));ev.update(raw=raw,usage=usage);d['records'][fid]=validate(raw);ev['status']='complete'
        except Exception as e:ev.update(status='failed',error=str(e)[:500])
        ev['seconds']=time.monotonic()-t;old.atomic(p,d);print(f'{len(d["attempts"])}/{total_cap} {fid}: {ev["status"]}',flush=True)
    return d

def check(m,d):
    if d['config']['manifest_sha256']!=old.sha(m) or d['config']['version']!=VERSION:raise ValueError('Manifest/cache mismatch')
    g=defaultdict(set)
    for f in m['films']:g[f['group']].add(f['split'])
    if any(len(v)>1 for v in g.values()):raise ValueError('Family leakage')
def review(m,d,path):
    check(m,d);p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=['film_id','title','year','split','source_url',*FIELDS,'grounded','extraction_sha256','accuracy','potential','decision','notes']);w.writeheader()
        for f in m['films']:
            x=d['records'].get(f['film_id'])
            if x:w.writerow({**{k:f[k] for k in ('film_id','title','year','split','source_url')},**x,'extraction_sha256':old.sha(x)})

def export(m,d,review_path,out,allow_unreviewed=False):
    check(m,d);rr=list(old.rows(review_path)) if review_path else [];reviews={r['film_id']:r for r in rr}
    if len(reviews)!=len(rr) or set(reviews)-set(d['records']):raise ValueError('Duplicate/unknown review IDs')
    counts=Counter();data=defaultdict(list);provenance=[];seen={k:[] for k in FIELDS};out=Path(out)
    for f in sorted(m['films'],key=lambda f:({'test':0,'validation':1,'train':2}[f['split']],f['film_id'])):
        fid=f['film_id'];x=d['records'].get(fid);r=reviews.get(fid,{})
        if not x or not x['grounded']:counts['missing_or_ungrounded']+=1;continue
        if r and r['extraction_sha256']!=old.sha(x):raise ValueError('Stale review '+fid)
        decision=r.get('decision','').strip().lower()
        if decision not in ('','accept','reject'):raise ValueError('Invalid decision')
        if decision=='reject' or (decision!='accept' and not allow_unreviewed):counts['not_approved']+=1;continue
        if decision=='accept':
            if r.get('accuracy')!='yes' or r.get('potential') not in ('4','5'):raise ValueError('Accept requires accuracy=yes and potential 4/5: '+fid)
            x=validate(json.dumps({**{k:r[k] for k in FIELDS},'grounded':True}))
        # Same cohort for all three arms. Exact or high lexical similarity in ANY representation excludes whole record.
        sh={k:old.shingles(x[k]) for k in FIELDS}
        if any(any(old.norm(x[k])==t or (s and sh[k] and len(s&sh[k])/len(s|sh[k])>=.8) for t,s in seen[k]) for k in FIELDS):counts['duplicate_film']+=1;continue
        for k in FIELDS:seen[k].append((old.norm(x[k]),sh[k]))
        s=f['split'];meta=dict(film_id=fid,title=f['title'],year=f['year'],group=f['group'],split=s,source_url=f['source_url'],summary_sha256=f['summary_sha256'],extraction_sha256=old.sha(d['records'][fid]),review=decision or 'unreviewed',potential=r.get('potential',''),accuracy=r.get('accuracy',''),notes=r.get('notes',''),exported={})
        for k in FIELDS:
            task={'kernel':'Describe a distinctive broad film idea in one concise sentence','premise':'Describe a compelling broad film premise without an ending','foundation':'Describe a transferable cinematic creative principle'}[k]
            row={'messages':[{'role':'user','content':task+' for a '+f['primary_genre'].lower()+' film.'},{'role':'assistant','content':x[k]}]};data[k,s].append(row);meta['exported'][k]={'line':len(data[k,s]),'sha256':old.sha(row)};counts[k+'_'+s]+=1
        provenance.append(meta)
    for k in FIELDS:
        for s in ('train','validation','test'):old.write_jsonl(out/f'{k}_{s}.jsonl',data[k,s])
    old.write_jsonl(out/'provenance.jsonl',provenance);report=dict(counts=dict(counts),films=len(provenance),allow_unreviewed=allow_unreviewed,manifest_sha256=old.sha(m),limitations='Heuristic family list and lexical duplicates; semantic overlap and pretraining contamination not ruled out. Film-derived supervision, not original ideas. Review source terms before use.');old.atomic(out/'report.json',report);return report

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('select');s.add_argument('--cmu');s.add_argument('--movielens');s.add_argument('--input');s.add_argument('--count',type=int,default=200);s.add_argument('--min-votes',type=int,default=100);s.add_argument('--min-rating',type=float,default=3.5);s.add_argument('--groups');s.add_argument('--output',required=True)
    for n in ('extract','review','export'):
        s=sub.add_parser(n);s.add_argument('--manifest',required=True);s.add_argument('--cache',required=True)
        if n=='extract':s.add_argument('--model',default=os.getenv('PLOTFORGE_MODEL','gpt-5.4-mini'));s.add_argument('--max-calls',type=int,default=20);s.add_argument('--total-cap',type=int,default=220);s.add_argument('--ack-source-terms',action='store_true')
        else:s.add_argument('--output',required=True)
        if n=='export':s.add_argument('--review');s.add_argument('--allow-unreviewed',action='store_true')
    a=p.parse_args()
    if a.cmd=='select':
        if a.input and (a.cmu or a.movielens) or not a.input and not (a.cmu and a.movielens):p.error('Supply --input OR both source directories')
        source=old.load_json(a.input) if a.input else old.select(a.cmu,a.movielens,100000,a.min_votes,a.min_rating)
        m=curate(source,a.count,old.load_json(a.groups) if a.groups else None);old.atomic(a.output,m);print(m['selection']);return
    m=old.load_json(a.manifest)
    if a.cmd=='extract':
        if not a.ack_source_terms or min(a.max_calls,a.total_cap)<1:p.error('Acknowledge source terms and use positive budgets')
        from openai import OpenAI
        client=OpenAI(max_retries=0)
        def call(s,p):
            r=client.responses.create(model=a.model,instructions=s,input=p,max_output_tokens=900,text={'format':{'type':'json_object'}});return r.output_text,r.usage.model_dump() if r.usage else None
        d=extract(m,a.cache,a.model,call,a.max_calls,a.total_cap);print(len(d['records']),'extracted');return
    d=old.load_json(a.cache)
    if a.cmd=='review':review(m,d,a.output)
    else:print(export(m,d,a.review,a.output,a.allow_unreviewed))
if __name__=='__main__':main()
