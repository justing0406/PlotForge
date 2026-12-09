"""AI-authored pilot structural RAG: field chunks, BM25, dense retrieval, RRF, reranking."""
import json, math, re, hashlib
from collections import Counter
from pathlib import Path
from .diversity import cosine
DEFAULT_DATA = Path(__file__).resolve().parents[2] / 'data' / 'film_techniques.jsonl'
STOP=set('a an the and or of to in on for by with from as is are be it its that this their his her'.split())
def tokens(text):
    return [t for t in re.findall(r'[a-z0-9]+',text.lower()) if t not in STOP]

def load_cards(path=DEFAULT_DATA):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or len({r['id'] for r in rows})!=len(rows): raise ValueError('Empty or duplicate technique IDs')
    for r in rows:
        if not all(isinstance(r.get(k),str) and r[k].strip() for k in ('id','film','tags','technique','guardrail')): raise ValueError('Invalid card')
    return rows

def chunk(card):
    # Index structural tags and transferable principle, not title or plot details.
    return card['tags']+'\n'+card['technique']

def bm25(query,documents):
    counts=[Counter(tokens(d)) for d in documents]; lengths=[sum(c.values()) for c in counts]
    avg=sum(lengths)/len(lengths) or 1; n=len(counts); out=[]
    for c,l in zip(counts,lengths):
        score=0.
        for t in set(tokens(query)):
            df=sum(t in d for d in counts); f=c[t]
            score+=math.log(1+(n-df+.5)/(df+.5))*f*2.2/(f+1.2*(.25+.75*l/avg))
        out.append(score)
    return out

def ranks(scores):
    return {i:r+1 for r,i in enumerate(sorted(range(len(scores)),key=lambda i:(-scores[i],i)))}

class TechniqueIndex:
    def __init__(self,cards,embed=None,mode='hybrid',cache=None,model=''):
        if mode not in ('hybrid','dense','lexical'): raise ValueError('Invalid retrieval mode')
        self.cards=cards; self.docs=[chunk(c) for c in cards]; self.embed=embed; self.mode=mode; self.vectors=None
        if mode!='lexical':
            if embed is None: raise ValueError('Embedding function required')
            fingerprint=hashlib.sha256(json.dumps([model,self.docs],ensure_ascii=False).encode()).hexdigest()
            p=Path(cache) if cache else None
            if p and p.exists():
                stored=json.loads(p.read_text())
                if stored.get('fingerprint')==fingerprint: self.vectors=stored['vectors']
            if self.vectors is None:
                self.vectors=embed(self.docs)
                if p:
                    p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps({'fingerprint':fingerprint,'vectors':self.vectors}))
            if len(self.vectors)!=len(cards): raise ValueError('Index vector count mismatch')
    def retrieve(self,query,k=3,rerank=True):
        if not 1<=k<=len(self.cards): raise ValueError('Invalid retrieval count')
        lex=bm25(query,self.docs); dense=None
        if self.vectors is not None:
            q=self.embed([query])[0]; dense=[cosine(q,v) for v in self.vectors]
        lr=ranks(lex); dr=ranks(dense) if dense is not None else {}
        # Reciprocal rank fusion avoids incomparable raw BM25 and cosine scales.
        base=[(1/(10+lr[i]) if self.mode!='dense' and lex[i]>0 else 0)+(1/(10+dr[i]) if dense is not None else 0) for i in range(len(lex))]
        order=sorted(range(len(base)),key=lambda i:(-base[i],i)); remaining=order[:min(len(order),max(k,3*k))]; selected=[]; trace=[]
        while len(selected)<k:
            def objective(i):
                relevance=base[i]/max(max(base),1e-12)
                overlap=max((len(set(tokens(self.docs[i])) & set(tokens(self.docs[j])))/max(1,len(set(tokens(self.docs[i])) | set(tokens(self.docs[j])))) for j in selected),default=0)
                return relevance-.25*overlap if rerank else relevance
            i=max(remaining,key=lambda i:(objective(i),-i)); trace.append({'id':self.cards[i]['id'],'bm25':lex[i],'cosine':dense[i] if dense is not None else None,'fusion':base[i],'objective':objective(i)}); selected.append(i); remaining.remove(i)
        return [self.cards[i] for i in selected],trace

def guidance(cards):
    # No titles, dates, plot summaries or film-specific guardrail text injected.
    return '\n'.join(f'- {c["id"]}: {c["technique"]}' for c in cards)
