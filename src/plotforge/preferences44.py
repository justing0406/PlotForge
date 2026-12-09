# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
"""Human-only original premise preference pairs; never train on reserved evaluation prompts."""
import argparse,math,json,random
from collections import defaultdict,Counter
from pathlib import Path
from . import cinematic_dataset as old
from .generative43 import fresh

def pairs(rows,reserved,cap=3):
    if cap<1:raise ValueError('Positive cap required')
    blocked={old.norm(b['brief']) for b in reserved};groups=defaultdict(list);seen=set();excluded=Counter()
    for r in rows:
        if r.get('rating_source','').lower() not in ('human','human_original') or r.get('source_type')!='original':excluded['not_human_original']+=1;continue
        if not r.get('rating','').strip():continue
        rating=float(r['rating']);brief=r['brief'].strip();idea=r['idea'].strip();rater=r['rater'].strip()
        if not 1<=rating<=5 or not all((brief,idea,rater)):raise ValueError('Invalid rating or missing text/rater')
        norm=old.norm(brief)
        if norm in blocked:excluded['reserved_brief']+=1;continue
        key=(rater,norm,old.norm(idea))
        if key in seen:raise ValueError('Duplicate rater/brief/idea')
        seen.add(key);groups[rater,brief].append((rating,idea))
    result=[];positive=set();negative=set();used=Counter()
    for (rater,brief),rs in sorted(groups.items()):
        for score,chosen in sorted(rs,reverse=True):
            if score<4:continue
            cid=old.sha(old.norm(chosen));candidates=sorted((r,txt) for r,txt in rs if r<=2 and old.norm(txt)!=old.norm(chosen))
            for _,rejected in candidates:
                if used[cid]>=cap:break
                rid=old.sha(old.norm(rejected))
                if used[rid]>=cap:continue
                used[cid]+=1;used[rid]+=1;positive.add(cid);negative.add(rid)
                result.append(dict(prompt=brief,chosen=chosen,rejected=rejected,rater=rater,split=old.split_for('brief:'+old.norm(brief)),supervision='inferred_same_rater_absolute_ratings'))
    # Same text may occur under multiple briefs: fail rather than leak.
    splits=defaultdict(set)
    for r in result:
        for k in ('chosen','rejected'):splits[old.norm(r[k])].add(r['split'])
    if any(len(s)>1 for s in splits.values()):raise ValueError('Repeated response crosses splits')
    return result,dict(pairs=len(result),distinct_positive=len(positive),distinct_negative=len(negative),split_counts=dict(Counter(r['split'] for r in result)),excluded=dict(excluded),ready_for_pilot=len({old.norm(r['chosen']) for r in result if r['split']=='train'})>=30 and len({old.norm(r['prompt']) for r in result if r['split']=='train'})>=10 and all(any(r['split']==s for r in result) for s in ('train','validation','test')))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--review',required=True);p.add_argument('--reserved',default='data/v421_eval_briefs.json');p.add_argument('--output',required=True);a=p.parse_args();out=fresh(a.output);rs,report=pairs(list(old.rows(a.review)),old.load_json(a.reserved));out.mkdir(parents=True);old.write_jsonl(out/'pairs.jsonl',rs);old.atomic(out/'report.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
