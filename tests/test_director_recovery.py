# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
"""Offline regression tests for the V4.1.1 length and replay hotfix."""
import json
import tempfile
import unittest
from pathlib import Path
from plotforge.director import (run, plot, finalize_plot, prepare_recovery,
    closest_draft, WRITER, FORMAT, LEGACY_VERSION, VERSION)
from plotforge.learned_engine import Journal, BudgetReached
from plotforge.multilevel import load
import test_director


def words(n, label='draft'):
    return ' '.join([label]*n)


class RecoveryTests(unittest.TestCase):
    def journal(self, path, cfg, call, budget=100):
        return Journal(path,cfg,call,lambda _: ([],None),budget)

    def test_edit_uses_measured_count_and_existing_draft(self):
        cfg=test_director.DirectorTests().config(version=VERSION); original=words(456)
        calls=[]
        def call(s,p):
            calls.append(p)
            if p.startswith('FILL GAPS'):return original,None
            data=json.loads(p.splitlines()[1]);self.assertEqual(data['draft'],original)
            self.assertEqual(data['measured_words'],456);self.assertIn('Remove approximately 126 words',p)
            return words(330,'edited'),None
        with tempfile.TemporaryDirectory() as t:
            j=self.journal(Path(t)/'run.json',cfg,call)
            self.assertEqual(len(plot(j,'FILL GAPS\nExample').split()),330)
            self.assertEqual(len(calls),2)
            self.assertEqual(j.data['length_events'][0]['attempt_word_counts'],[456,330])

    def test_soft_intermediate_and_strict_final(self):
        cfg=test_director.DirectorTests().config(version=VERSION)
        def call(s,p):return words(456),None
        with tempfile.TemporaryDirectory() as t:
            j=self.journal(Path(t)/'run.json',cfg,call)
            draft=plot(j,'FILL GAPS\nExample');self.assertEqual(len(draft.split()),456)
            self.assertEqual(finalize_plot(j,'FINAL C',draft),draft)
            self.assertEqual(j.used,5)
            self.assertFalse(j.data['length_events'][-1]['within_final_range'])

    def test_closest_prefers_usable_plot_over_fragment(self):
        self.assertEqual(closest_draft([words(149),words(650)]),words(650))

    def test_invalid_final_excluded_from_annotation(self):
        cfg=test_director.DirectorTests().config(version=VERSION)
        base,_=test_director.DirectorTests().fake(stop=True,accept=False)
        def call(s,p):
            if p.startswith(('FILL GAPS','LENGTH EDIT','REVISE')):return words(456,'long'),None
            return base(s,p)
        with tempfile.TemporaryDirectory() as t:
            j=self.journal(Path(t)/'run.json',cfg,call)
            x=run(j);self.assertEqual(x['status'],'partial')
            self.assertEqual(x['invalid_length_arms'],['C']);self.assertNotIn('C',x['arm_plot_ids'])
            self.assertTrue(all(250<=len(r['plot'].split())<=400 for r in x['archive']))
            self.assertEqual(len(load([j.path],'plot')[0]),len(x['archive']))
            self.assertTrue(x['request_matched'])

    def test_final_fallback_uses_accepted_valid_ancestor(self):
        cfg=test_director.DirectorTests().config(version=VERSION,rounds=1,min_rounds=1)
        base,_=test_director.DirectorTests().fake()
        def call(s,p):
            if p.startswith(('REVISE','LENGTH EDIT')):return words(456,'child1'),None
            return base(s,p)
        with tempfile.TemporaryDirectory() as t:
            j=self.journal(Path(t)/'run.json',cfg,call)
            x=run(j);self.assertTrue(x['revision_history'][0]['accepted'])
            self.assertEqual(x['final_length_fallback_id'],'director-root')
            self.assertEqual(x['plot'],x['initial_director_plot']);self.assertEqual(x['status'],'completed')

    def test_legacy_prefix_budget_and_replay(self):
        # Synthetic journal containing the exact legacy retry prompts. Recovery
        # is deliberately allowed only at initial generation length failures.
        cfg=test_director.DirectorTests().config(version=LEGACY_VERSION)
        prompt='FILL GAPS\nExample'; legacy_drafts=[words(516),words(456),words(497)]
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'run.json';it=iter(legacy_drafts)
            j=self.journal(path,cfg,lambda s,p:(next(it),None))
            for i in range(3):
                j.ask(WRITER,prompt+'\n'+FORMAT+(' Previous answer failed length validation; correct the length.' if i else ''))
            j.data.update(status='failed',error='Plot failed 250–400 word validation after three attempts');j.save()
            saved=json.loads(path.read_text())['requests']
            new_calls=[]
            def call(s,p):
                new_calls.append(p)
                data=json.loads(p.splitlines()[1]);self.assertEqual(data['measured_words'],456)
                return (words(470) if len(new_calls)==1 else words(330)),None
            j=self.journal(path,cfg,call,1);prepare_recovery(j)
            with self.assertRaises(BudgetReached):plot(j,prompt)
            j=self.journal(path,cfg,call,1);prepare_recovery(j)
            self.assertEqual(plot(j,prompt),words(330));self.assertEqual(j.used,1)
            self.assertEqual(j.data['requests'][:3],saved)
            self.assertEqual(j.data['v411_recovery']['legacy_request_count'],3)
            j=self.journal(path,cfg,lambda *a:self.fail('unexpected API call'),1);prepare_recovery(j)
            self.assertEqual(plot(j,prompt),words(330));self.assertEqual(j.used,0)

    def test_unsupported_legacy_file_unchanged(self):
        cfg=test_director.DirectorTests().config(version=LEGACY_VERSION)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'run.json';j=self.journal(p,cfg,lambda *a:self.fail('unexpected call'))
            j.data['status']='completed';j.save();before=p.read_bytes()
            with self.assertRaisesRegex(ValueError,'Unsupported legacy checkpoint'):prepare_recovery(j)
            self.assertEqual(p.read_bytes(),before)
