# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
"""Local research film catalog. Unambiguous title/year joins, no paid requests."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from .cinematic_dataset import norm, year, open_source, rows, sha

VERSION = '5.1.0'
GENRES = ('psychological thriller','psychological horror','crime thriller','dark comedy','absurdism','science fiction','surrealism','drama','dramedy','romantic comedy','mystery','horror')
ALIASES = {g:{g} for g in GENRES}
ALIASES.update({'psychological thriller':{'psychological thriller','psychothriller','psycho thriller'},'psychological horror':{'psychological horror','psycho horror'},'dark comedy':{'dark comedy','black comedy','black humor','black humour'},'absurdism':{'absurdism','absurdist','absurdist comedy','absurdist film','absurdist humor'},'science fiction':{'science fiction','sci fi','sci-fi','science fiction film'},'surrealism':{'surrealism','surrealist','surrealist film','surreal'},'dramedy':{'dramedy','comedy drama','drama comedy','comedy-drama'},'romantic comedy':{'romantic comedy','rom com','romcom'},'crime thriller':{'crime thriller','crime thrillers'},'horror':{'horror','horror film'},'drama':{'drama','drama film'},'mystery':{'mystery','mystery film','mystery suspense'}})
ALIASES = {g:{norm(x) for x in v} for g,v in ALIASES.items()}
COMPOUND = {'crime thriller':{'crime','thriller'},'dramedy':{'comedy','drama'},'romantic comedy':{'romance','comedy'}}
RELATED = {'psychological thriller':{'thriller','mystery'},'psychological horror':{'horror','thriller'},'crime thriller':{'crime','thriller'},'dark comedy':{'comedy','satire'},'absurdism':{'comedy','fantasy','satire'},'surrealism':{'fantasy','experimental film'},'science fiction':{'fantasy'},'drama':{'romance'},'dramedy':{'drama','comedy'},'romantic comedy':{'romance','comedy'},'mystery':{'thriller'},'horror':{'thriller'}}
DEFAULT_INDEX='datasets/v51/movie_index.sqlite3'

def labels(raw):
    try: x=json.loads(raw)
    except (ValueError,TypeError): return []
    return sorted({v.strip() for v in x.values() if isinstance(v,str) and v.strip()}) if isinstance(x,dict) else []

def build(cmu,ml,output,replace=False):
    cmu,ml,output=Path(cmu),Path(ml),Path(output)
    if output.exists() and not replace: raise ValueError('Index already exists; use --replace deliberately')
    meta={}; idx=defaultdict(list); stats=Counter()
    with open_source(cmu/'movie.metadata.tsv') as f:
        for line in f:
            a=line.rstrip('\n').split('\t')
            if len(a)<9 or not year(a[3]):continue
            k=(norm(a[2]),year(a[3]));idx[k].append(a[0]);meta[a[0]]=(a[2],k[1],labels(a[8]))
    plots={}
    with open_source(cmu/'plot_summaries.txt') as f:
        for line in f:
            a=line.rstrip('\n').split('\t',1)
            if len(a)==2 and len(a[1].split())>=50:plots[a[0]]=a[1]
    keys=Counter();matches={}
    for r in rows(ml/'movies.csv'):
        m=re.search(r'\s*\((\d{4})\)\s*$',r['title'])
        if not m:continue
        k=(norm(r['title'][:m.start()]),int(m[1]));keys[k]+=1
        ids=idx.get(k,[]);g=r['genres'].split('|')
        if len(ids)!=1 or ids[0] not in plots or 'Documentary' in g:continue
        if g==['(no genres listed)'] and not meta[ids[0]][2]:continue
        matches[r['movieId']]=(k,ids[0],g)
    matches={mid:v for mid,v in matches.items() if keys[v[0]]==1}
    print(f'Unambiguous title/year matches: {len(matches):,}. Aggregating ratings...',flush=True)
    votes=Counter(); sums=defaultdict(float)
    with (ml/'ratings.csv').open(encoding='utf-8',newline='') as f:
        for i,r in enumerate(csv.reader(f)):
            if i==0:continue
            if len(r)>=3 and r[1] in matches:
                try: score=float(r[2])
                except ValueError:continue
                if .5<=score<=5:votes[r[1]]+=1;sums[r[1]]+=score
            if i and i%5000000==0:print(f'  {i:,} rating rows processed',flush=True)
    # Count distinct users applying exact genre tags; no user IDs persisted.
    allowed=set().union(*ALIASES.values()); tag_users=defaultdict(set)
    if (ml/'tags.csv').exists():
        print('Aggregating exact genre tags...',flush=True)
        for r in rows(ml/'tags.csv'):
            if r['movieId'] not in matches:continue
            tag=norm(r['tag'])
            if tag in allowed:tag_users[r['movieId'],tag].add(r['userId'])
    tags=defaultdict(dict)
    for (mid,tag),users in tag_users.items():
        if len(users)>=2:tags[mid][tag]=len(users)
    output.parent.mkdir(parents=True,exist_ok=True);tmp=output.with_suffix(output.suffix+'.tmp')
    if tmp.exists():tmp.unlink()
    seen=set();fingerprint=hashlib.sha256()
    try:
        with sqlite3.connect(tmp) as db:
            db.executescript('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL); CREATE TABLE films(id TEXT PRIMARY KEY,movie_id TEXT UNIQUE NOT NULL,title TEXT NOT NULL,year INTEGER NOT NULL,cmu_genres TEXT NOT NULL,ml_genres TEXT NOT NULL,tags TEXT NOT NULL,mean_rating REAL NOT NULL,votes INTEGER NOT NULL,summary TEXT NOT NULL,summary_hash TEXT NOT NULL); CREATE INDEX quality_idx ON films(mean_rating,votes);')
            for mid,(k,fid,g) in sorted(matches.items()):
                if not votes[mid]:stats['unrated']+=1;continue
                text=plots[fid];h=sha(norm(text))
                if h in seen:stats['duplicate_summary']+=1;continue
                seen.add(h);title,y,cg=meta[fid]
                record=(fid,mid,title,y,json.dumps(cg),json.dumps(g),json.dumps(tags[mid],sort_keys=True),sums[mid]/votes[mid],votes[mid],text,sha(text))
                db.execute('INSERT INTO films VALUES(?,?,?,?,?,?,?,?,?,?,?)',record)
                fingerprint.update((json.dumps(record[:9]+record[10:],ensure_ascii=False)+'\n').encode())
            report={'version':VERSION,'matched':len(matches),'indexed':len(seen),'excluded':dict(stats),'tag_file_present':(ml/'tags.csv').exists(),'source':'CMU Movie Summary Corpus + MovieLens 32M; local research','tag_min_distinct_users':2,'catalog_fingerprint':fingerprint.hexdigest(),'join':'unique normalized title and release year on both sides; exact summary deduplication'}
            db.execute('INSERT INTO metadata VALUES(?,?)',('report',json.dumps(report)))
        tmp.replace(output)
    except BaseException:
        if tmp.exists():tmp.unlink()
        raise
    return report

def match(row,genre,strategy='same'):
    cmu={norm(x) for x in row['cmu_genres']};ml={norm(x) for x in row['ml_genres']};both=cmu|ml
    exact=ALIASES[genre]
    if cmu&exact:return 'CMU genre: '+', '.join(sorted(cmu&exact))
    if ml&exact:return 'MovieLens genre: '+', '.join(sorted(ml&exact))
    if set(row['tags'])&exact:return 'MovieLens community tag: '+', '.join(sorted(set(row['tags'])&exact))
    if genre in COMPOUND and COMPOUND[genre]<=both:return 'Combined genre labels: '+', '.join(sorted(COMPOUND[genre]))
    if strategy=='all':return 'Unrestricted genre (explicit opt-in)'
    if strategy=='related' and RELATED[genre]&both:return 'Broader/related labels (not exact): '+', '.join(sorted(RELATED[genre]&both))
    return None

class Catalog:
    def __init__(self,path):
        self.path=Path(path).resolve()
        if not self.path.is_file():raise ValueError('Movie index not found. Run catalog51 build first.')
        with closing(self.connect()) as db:self.report=json.loads(db.execute('SELECT value FROM metadata WHERE key=?',('report',)).fetchone()[0])
        if self.report.get('version')!=VERSION:raise ValueError('Index version mismatch; rebuild with catalog51')
    def connect(self):
        db=sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row;return db
    @staticmethod
    def decode(row):
        r=dict(row)
        for k in ('cmu_genres','ml_genres','tags'):r[k]=json.loads(r[k])
        return r
    def pool(self,genre,strategy='same',rating=3.5,votes=100):
        if genre not in GENRES or strategy not in ('same','related','all') or type(rating) not in (int,float) or not math.isfinite(rating) or not 0<=rating<=5 or type(votes)!=int or not 1<=votes<=1000000:raise ValueError('Invalid genre or quality filters')
        with closing(self.connect()) as db:
            data=[]
            for x in db.execute('SELECT id,movie_id,title,year,cmu_genres,ml_genres,tags,mean_rating,votes,summary_hash FROM films WHERE mean_rating>=? AND votes>=? ORDER BY id',(rating,votes)):
                r=self.decode(x);why=match(r,genre,strategy)
                if why:r['match']=why;data.append(r)
            return data
    def get(self,ids):
        if not ids:return []
        with closing(self.connect()) as db:
            out=[]
            for i in ids:
                row=db.execute('SELECT * FROM films WHERE id=?',(i,)).fetchone()
                if row is None:raise ValueError('Unknown catalog source')
                out.append(self.decode(row))
            return out
    def counts(self,rating=3.5,votes=100):
        return {g:len(self.pool(g,'same',rating,votes)) for g in GENRES}

def sample(pool,count,k,seed):
    """Seeded random sampling from unused sources when possible; avoid repeat combinations."""
    if not 1<=count<=8 or not 2<=k<=5:raise ValueError('Invalid sample size')
    if len(pool)<k or math.comb(len(pool),k)<count:raise ValueError(f'Only {len(pool)} eligible films; reduce source/candidate count or quality filters, or explicitly enable related genres.')
    ids=sorted(x['id'] for x in pool);rng=random.Random(seed);used=set();seen=set();out=[]
    for _ in range(count):
        fresh=[i for i in ids if i not in used]
        for attempt in range(100):
            if len(fresh)>=k:pick=rng.sample(fresh,k)
            elif fresh:pick=fresh+rng.sample([i for i in ids if i in used],k-len(fresh));rng.shuffle(pick)
            else:pick=rng.sample(ids,k)
            key=tuple(sorted(pick))
            if key not in seen:break
        else:
            key=next(c for c in itertools.combinations(ids,k) if c not in seen);pick=list(key);rng.shuffle(pick)
        used.update(pick);seen.add(key);out.append(pick)
    return out

def provenance(row,why,excerpt_words=300):
    return {k:row[k] for k in ('id','movie_id','title','year','cmu_genres','ml_genres','tags','mean_rating','votes','summary_hash')} | {'genre_match':why,'source_url':'https://en.wikipedia.org/?curid='+row['id'],'rating_source':'MovieLens 32M','summary_source':'CMU Movie Summary Corpus','context_words':min(excerpt_words,len(row['summary'].split())),'context_truncated':len(row['summary'].split())>excerpt_words}

def excerpt(row):return ' '.join(row['summary'].split()[:300])

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    b=s.add_parser('build');b.add_argument('--cmu',default='data/v42_sources/MovieSummaries');b.add_argument('--movielens',default='data/v42_sources/ml-32m');b.add_argument('--output',default=DEFAULT_INDEX);b.add_argument('--replace',action='store_true');b.add_argument('--ack-source-terms',action='store_true')
    for cmd in ('stats','sample'):
        a=s.add_parser(cmd);a.add_argument('--index',default=DEFAULT_INDEX);a.add_argument('--min-rating',type=float,default=3.5);a.add_argument('--min-votes',type=int,default=100)
        if cmd=='sample':a.add_argument('--genre',required=True,choices=GENRES);a.add_argument('--strategy',choices=('same','related','all'),default='same');a.add_argument('--count',type=int,default=4);a.add_argument('--sources',type=int,default=3);a.add_argument('--seed',type=int,default=51)
    a=p.parse_args()
    if a.cmd=='build':
        if not a.ack_source_terms:p.error('Review source terms in V51_NOTES.md, then use --ack-source-terms')
        print(json.dumps(build(a.cmu,a.movielens,a.output,a.replace),indent=2));c=Catalog(a.output);print(json.dumps(c.counts(),indent=2));return
    c=Catalog(a.index)
    if a.cmd=='stats':print(json.dumps({'index':c.report,'eligible_counts':c.counts(a.min_rating,a.min_votes)},indent=2));return
    pool=c.pool(a.genre,a.strategy,a.min_rating,a.min_votes);byid={x['id']:x for x in pool}
    print(json.dumps({'eligible':len(pool),'samples':[[byid[i] for i in group] for group in sample(pool,a.count,a.sources,a.seed)]},indent=2))
if __name__=='__main__':main()
