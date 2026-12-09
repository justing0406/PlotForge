"""AI-generated V2.1 concept exploration and MMR selection."""
import json
import math
from itertools import combinations
from dataclasses import dataclass, asdict
from .core import Engine, Candidate, CRITERIA

FIELDS = ('logline', 'protagonist_goal', 'central_mechanism', 'source_of_conflict', 'escalation', 'ending')

@dataclass(frozen=True)
class Concept:
    id: str
    logline: str
    protagonist_goal: str
    central_mechanism: str
    source_of_conflict: str
    escalation: str
    ending: str

    def embedding_text(self):
        return '\n'.join(getattr(self, k) for k in FIELDS)


def parse_json(raw):
    return json.loads(raw.strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip())


def cosine(a, b):
    if not a or len(a) != len(b):
        raise ValueError('Embedding dimensions must match and be nonempty')
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    if not na or not nb or not math.isfinite(na*nb):
        raise ValueError('Invalid embedding norm')
    return max(-1., min(1., sum(x*y for x,y in zip(a,b))/(na*nb)))


def select_mmr(scores, vectors, k, weight=.65):
    """Scores in [0,1]; cosine similarity rescaled to [0,1]."""
    if len(scores) != len(vectors) or not 1 <= k <= len(scores) or not 0 <= weight <= 1:
        raise ValueError('Invalid MMR configuration')
    if any(not 0 <= s <= 1 for s in scores):
        raise ValueError('Invalid quality score')
    remaining = list(range(len(scores)))
    selected = []
    trace = []
    while len(selected) < k:
        values = {i: (scores[i] if not selected else weight*scores[i] - (1-weight)*max((1+cosine(vectors[i],vectors[j]))/2 for j in selected)) for i in remaining}
        best = max(remaining, key=lambda i: (values[i], -i))
        trace.append({'selected_index': best, 'objective': values[best], 'candidate_objectives': values})
        selected.append(best)
        remaining.remove(best)
    return selected, trace


def diversity(vectors):
    distances = [1-cosine(a,b) for a,b in combinations(vectors,2)]
    return {'pairs':len(distances), 'mean_cosine_distance':sum(distances)/len(distances) if distances else None, 'min_cosine_distance':min(distances) if distances else None}


def concept_pool(engine: Engine, embed, brief, count=16, keep=3, weight=.65, use_tropes=True, use_mmr=True):
    if not 1 <= keep <= count <= 24 or not 0 <= weight <= 1:
        raise ValueError('Invalid concept configuration')
    tropes = []
    if use_tropes:
        tropes = parse_json(engine.ask(f'Creative brief: {brief}\nPredict 5 obvious narrative structures a generic writer would default to. Return JSON array of five short strings.'))
        if not isinstance(tropes,list) or len(tropes)!=5 or not all(isinstance(x,str) and x.strip() for x in tropes):
            raise ValueError('Invalid trope list')
    raw = engine.ask(f'Creative brief: {brief}\nGenerate exactly {count} distinct short-film concepts in a JSON array. Each object must contain these string fields: {", ".join(FIELDS)}. Each field should be concise (roughly 5–15 words). Vary the underlying mechanism, goals, conflicts and endings, not just names or setting. Preserve the brief. Familiar devices are allowed when used in a surprising way. Predicted default structures to move beyond: {json.dumps(tropes)}. Return only JSON.')
    rows = parse_json(raw)
    if not isinstance(rows,list) or len(rows)!=count:
        raise ValueError(f'Expected {count} concepts')
    concepts=[]
    for i,row in enumerate(rows):
        if not isinstance(row,dict) or any(not isinstance(row.get(k),str) or not row[k].strip() for k in FIELDS):
            raise ValueError(f'Invalid concept {i}')
        concepts.append(Concept(f'concept-{i}', **{k:row[k] for k in FIELDS}))
    raw = engine.ask(f'Creative brief: {brief}\nConcepts: {json.dumps([asdict(c) for c in concepts])}\nEvaluate each concept independently for dramatic potential, causal viability, originality and fit to the brief. Return only a JSON object mapping every concept id to an integer quality score from 0 to 10. Reserve 8–10 for exceptional ideas.')
    ratings = parse_json(raw)
    if not isinstance(ratings,dict) or set(ratings)!= {c.id for c in concepts} or any(type(v) is not int or not 0<=v<=10 for v in ratings.values()):
        raise ValueError('Invalid concept ratings')
    scores=[ratings[c.id]/10 for c in concepts]
    vectors=embed([c.embedding_text() for c in concepts])
    if len(vectors)!=count:
        raise ValueError('Embedding count mismatch')
    # Keep embeddings in all conditions so diversity is measured consistently.
    selected, trace=select_mmr(scores,vectors,keep,weight if use_mmr else 1.)
    return dict(trope_predictions=tropes,concepts=[asdict(c) for c in concepts],concept_ratings=ratings,concept_embeddings=vectors,selection_trace=trace,selected_ids=[concepts[i].id for i in selected],diversity={'all':diversity(vectors),'selected':diversity([vectors[i] for i in selected])})


def explore(engine: Engine, embed, brief, count=16, keep=3, weight=.65, use_tropes=True, use_mmr=True, roles=CRITERIA):
    if not roles:
        raise ValueError('At least one critic is required')
    pool = concept_pool(engine,embed,brief,count,keep,weight,use_tropes,use_mmr)
    concepts = {c['id']:c for c in pool['concepts']}
    archive=[]
    for cid in pool['selected_ids']:
        candidate=Candidate(engine.draft(brief, 'Develop this specific concept without replacing its central mechanism or ending: '+json.dumps(concepts[cid])),cid)
        engine.review(brief,candidate,roles)
        archive.append(candidate)
    winner=max(archive,key=engine.rank)
    return dict(plot=winner.plot,winner=asdict(winner),archive=[asdict(c) for c in archive],quality_gate_passed=not any(r['fatal'] for r in winner.reviews.values()),**pool)
