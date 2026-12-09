"""Custom narrative search and controlled baselines. AI-generated starter implementation."""
import json
from dataclasses import dataclass, field
from typing import Callable

SYSTEM = 'You are a rigorous independent film development professional. Follow the requested task. Avoid formulaic storytelling and unsupported assumptions.'
FORMAT = 'Return a complete 250–400 word short-film plot, including the ending. Prioritize causal coherence, compelling choices and cinematic storytelling. Treat ambiguity as intentional only when supported by the story.'
CRITERIA = ('logic', 'originality', 'viewer')
FOCUS = {
    'logic': 'Identify contradictions, missing causal links, character knowledge errors and unmotivated choices. Distinguish intentional ambiguity from contradictions.',
    'originality': 'Identify generic tropes, predictable resolutions and derivative structures. Do not equate novelty with random complexity.',
    'viewer': 'Read only the plot as a first-time audience member. Identify confusing events, weak escalation, redundant beats and exposition that would not work on screen.'}
@dataclass
class Candidate:
    plot: str
    id: str
    parent: str | None = None
    reviews: dict = field(default_factory=dict)

class Engine:
    def __init__(self, call: Callable[[str,str],str]):
        self.call = call
    def ask(self, prompt):
        return self.call(SYSTEM, prompt)
    def draft(self, brief, direction=''):
        return self.ask(f'Creative brief: {brief}\nDirection: {direction}\n{FORMAT}')
    def baseline(self, brief):
        return self.draft(brief, 'Develop the strongest original plot you can.')
    def iterative(self, brief, rounds=2):
        plot = self.baseline(brief)
        for _ in range(rounds):
            critique = self.ask(f'Brief: {brief}\nPlot: {plot}\nCritique logic, originality, motivation and audience clarity. Identify concrete problems without rewriting.')
            plot = self.revise(brief, plot, critique, 'Make the strongest revision.')
        return plot
    def revise(self, brief, plot, feedback, direction):
        return self.ask(f'Brief: {brief}\nCurrent plot: {plot}\nFeedback: {feedback}\nRevision strategy: {direction}\nYou may remove or replace weak story mechanics. Preserve explicit brief constraints. {FORMAT}')
    def review(self, brief, candidate, roles):
        for role in roles:
            prompt = f'Brief: {brief}\nPlot: {candidate.plot}\n{FOCUS[role]}\nReturn only JSON with score (integer 0–10; 10 excellent), fatal (boolean; true for a fundamental failure), issues (array of specific strings).'
            for attempt in range(3):
                raw = self.ask(prompt if attempt == 0 else prompt + '\nPrevious response was invalid JSON or had the wrong schema. Return a complete valid JSON object with a closed issues array.')
                try:
                    result = json.loads(raw.strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip())
                    if not isinstance(result, dict) or type(result.get('score')) is not int or not 0 <= result['score'] <= 10 or type(result.get('fatal')) is not bool or not isinstance(result.get('issues'), list) or not all(isinstance(x, str) for x in result['issues']):
                        raise ValueError('Invalid review schema')
                    break
                except (ValueError, TypeError) as e:
                    if attempt == 2:
                        raise ValueError(f'Invalid {role} review for {candidate.id} after 3 attempts: {raw}') from e
            candidate.reviews[role] = result
        return candidate
    @staticmethod
    def rank(candidate):
        reviews = list(candidate.reviews.values())
        return (-sum(r['fatal'] for r in reviews), sum(r['score'] for r in reviews)/len(reviews))
    def search(self, brief, width=2, rounds=2, roles=CRITERIA, branching=True):
        if width < 1 or rounds < 0 or not roles: raise ValueError('Invalid search configuration')
        directions = ['Build around character choices and an unusual causal mechanism.', 'Build around an unexpected but coherent change in perspective.', 'Find a restrained, surprising structure with minimal exposition.']
        archive = [Candidate(self.draft(brief, directions[i % len(directions)]), f'root-{i}') for i in range(width if branching else 1)]
        for c in archive: self.review(brief,c,roles)
        pool = archive[:]
        for r in range(rounds):
            parents = sorted(pool,key=self.rank,reverse=True)[:width if branching else 1]
            children = []
            for p in parents:
                strategies = ['Repair the weakest causal links economically.', 'Reconsider the structure entirely; remove unnecessary mechanics.'] if branching else ['Make the strongest revision.']
                for j, strategy in enumerate(strategies):
                    c = Candidate(self.revise(brief,p.plot,json.dumps(p.reviews),strategy),f'r{r}-{p.id}-{j}',p.id)
                    self.review(brief,c,roles)
                    children.append(c)
            archive.extend(children)
            pool = sorted(parents+children,key=self.rank,reverse=True)[:width if branching else 1]
        winner = max(pool,key=self.rank)
        return winner, archive
