#!/usr/bin/env python3
"""scripts/reopen_model_closed.py: reopen records a model closed (author agent or owner, latest close a model's), skip the rest, --dry changes nothing."""
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'template/.claude/scripts'))
sys.dont_write_bytecode = True
import memrove_core as core  # noqa: E402
import memrove_v3_forgetscan as fscan  # noqa: E402
from memrove_v3_projections import update_record  # noqa: E402

spec = importlib.util.spec_from_file_location('reopen_model_closed', ROOT / 'scripts/reopen_model_closed.py')
reopen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reopen)
DAY = '2026-12-10'


class ReopenTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='reopen-')).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.vault, self.state = self.tmp / 'v', self.tmp / 's'
        self.vault.mkdir()
        self.c = core.Core(self.vault, self.state)

    def rec(self, text, kind='decision', **extra):
        rid = self.c.ingest({'kind': kind, 'text': text, 'why': 'w', 'valid_from': DAY})[0]['id']
        self.c._patch(rid, 'test', **{'source_system': 'memrove-cli', **extra})
        return rid

    def get(self, rid):
        return self.c.expand(rid)['record']

    def drop(self, rid):   # what J1 and the lesson judge did before B1
        return update_record(self.c.sync, rid, {'status': 'dropped_llm'})

    def run_script(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(reopen.main(['--vault', str(self.vault), '--state', str(self.state), *args]), 0)
        return json.loads(out.getvalue())

    def world(self):
        w = {}
        w['agent'] = self.rec('use sqlite for the store')
        w['quote'] = self.rec('never mock the database', source_system='capture', verified_by='user_quote')
        w['lesson'] = self.rec('retry flaky batches', kind='lesson')
        w['later'] = self.rec('agent closed this one itself')
        w['haiku'] = self.rec('a Haiku inference', source_system='memrove-j2', verified_by='llm')
        w['stale'] = self.rec('use postgres for the store')
        a, b = self.rec('the store is sqlite'), self.rec('we use sqlite for the store')
        w['a'], w['b'] = a, b
        for k in ('agent', 'quote', 'lesson', 'later', 'haiku'):
            self.drop(w[k])
        update_record(self.c.sync, w['later'], {'valid_to': '2026-12-11'})   # an agent's close, after the model's
        self.c._patch(w['stale'], 'close', valid_to=DAY, reflect={'day': DAY, 'verdict': 'stale', 'by': 1, 'quote': 'q', 'why': 'w'})
        res = self.c.update(a, {'text': 'the store is sqlite, merged', 'source': 'memrove-reflect', 'valid_from': DAY})   # a merge as reflect made it before B1
        self.c._patch(b, 'close', valid_to=DAY, superseded_by=res['id'])
        self.c._patch(res['id'], 'reflect', reflect={'day': DAY, 'verdict': 'merged', 'from': [a, b]}, inputs=json.loads(fscan.rec_inputs(self.c.store, [a, b])))
        w['merged'] = res['id']
        return w

    def test_dry_counts_only_and_writes_nothing(self):
        w = self.world()
        before = {i: self.get(i) for i in w.values()}
        out = self.run_script()
        self.assertEqual(out['dry'], True)
        self.assertEqual(out['to_reopen'], {'j1': 2, 'lesson_judge': 1, 'reflect_stale': 1, 'reflect_merge': 2})
        self.assertEqual((out['skipped_not_agent_or_owner'], out['skipped_latest_close_not_model']), (1, 1))
        self.assertEqual({i: self.get(i) for i in w.values()}, before)
        self.assertFalse((self.state / reopen.LOG).exists())

    def test_apply_reopens_the_right_records_and_logs_them(self):
        w = self.world()
        out = self.run_script('--apply', '--backup-dir', str(self.tmp / 'bk'))
        self.assertEqual(out['reopened'], 6)
        self.assertTrue((self.tmp / 'bk' / 'manifest.json').exists())
        agent, quote, lesson = (self.get(w[k]) for k in ('agent', 'quote', 'lesson'))
        self.assertEqual((agent['status'], agent['j1_proposal'], quote['status'], lesson['status'], lesson['lesson_proposal']), ('active', 'not_standing_rule', 'active', 'active', 'not_reusable'))
        self.assertEqual(self.get(w['later']).get('valid_to'), '2026-12-11')   # skip: an agent closed it later
        self.assertEqual((self.get(w['later'])['status'], self.get(w['haiku'])['status']), ('dropped_llm', 'dropped_llm'))   # skip: Haiku-authored
        stale = self.get(w['stale'])
        self.assertEqual((stale.get('valid_to'), stale.get('reflect'), stale['reflect_proposal']['verdict']), (None, None, 'stale'))
        self.assertEqual([self.get(i).get('valid_to') for i in (w['a'], w['b'])], [None, None])
        self.assertEqual(self.get(w['b'])['superseded_by'], [])
        self.assertEqual(self.get(w['merged'])['status'], 'stale')
        rows = [json.loads(l) for l in (self.state / reopen.LOG).read_text().splitlines()]
        logged = [r['id'] for r in rows if r['state'] == 'pending']
        self.assertEqual([r['state'] for r in rows][-1], 'done')
        self.assertEqual(sorted(logged), sorted([w['agent'], w['quote'], w['lesson'], w['stale'], w['a'], w['b']]))
        self.assertEqual(self.run_script()['to_reopen'], {'j1': 0, 'lesson_judge': 0, 'reflect_stale': 0, 'reflect_merge': 0})   # nothing left: a second run is a no-op

    def test_apply_without_a_backup_dir_is_refused(self):
        self.world()
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()), mock.patch('sys.stderr', io.StringIO()):
            reopen.main(['--vault', str(self.vault), '--state', str(self.state), '--apply'])

    def test_a_merge_with_a_haiku_predecessor_is_left_whole(self):
        a, b = self.rec('the store is sqlite'), self.rec('we use sqlite for the store', source_system='memrove-j2', verified_by='llm')
        res = self.c.update(a, {'text': 'merged', 'source': 'memrove-reflect', 'valid_from': DAY})
        self.c._patch(b, 'close', valid_to=DAY, superseded_by=res['id'])
        self.c._patch(res['id'], 'reflect', reflect={'day': DAY, 'verdict': 'merged', 'from': [a, b]}, inputs=json.loads(fscan.rec_inputs(self.c.store, [a, b])))
        out = self.run_script()
        self.assertEqual((out['to_reopen']['reflect_merge'], out['skipped_partial_merge']), (0, 1))

    def two_stale(self):
        ids = []
        for t in ('alpha rule one', 'beta rule two'):
            i = self.rec(t)
            self.c._patch(i, 'close', valid_to=DAY, reflect={'day': DAY, 'verdict': 'stale', 'by': 1, 'quote': 'secret chat quote', 'why': 'w'})
            ids.append(i)
        return ids

    def test_a_record_with_no_source_file_is_skipped_the_rest_reopen_and_a_rerun_works(self):   # D1
        a, b = self.two_stale()
        (self.vault / self.get(b)['source']).unlink()
        out = self.run_script('--apply', '--backup-dir', str(self.tmp / 'bk'))
        self.assertEqual((out['reopened'], len(out['skipped']), out['skipped'][0]['id']), (1, 1, b))
        self.assertEqual((self.get(a).get('valid_to'), self.get(b).get('valid_to')), (None, DAY))
        self.assertNotIn('valid_to', (self.vault / self.get(a)['source']).read_text())   # store and file agree
        again = self.run_script('--apply', '--backup-dir', str(self.tmp / 'bk2'))
        self.assertEqual((again['reopened'], len(again['skipped'])), (0, 1))

    def test_no_vault_file_is_edited_for_a_rolled_back_pass(self):   # D1: the vault edit comes after the commit
        a, b = self.two_stale()
        with mock.patch.object(reopen, '_log', side_effect=OSError('disk full')), self.assertRaises(OSError):
            self.run_script('--apply', '--backup-dir', str(self.tmp / 'bk'))
        self.assertEqual([self.get(i).get('valid_to') for i in (a, b)], [DAY, DAY])
        self.assertTrue(all('valid_to' in (self.vault / self.get(i)['source']).read_text() for i in (a, b)))

    def test_the_id_log_is_written_before_the_commit(self):   # D2
        a, b = self.two_stale()
        real = reopen._log
        def log_then_die(path, rows):
            real(path, rows)
            if rows[0]['state'] == 'done':
                raise KeyboardInterrupt
        with mock.patch.object(reopen, '_log', log_then_die), self.assertRaises(KeyboardInterrupt):
            self.run_script('--apply', '--backup-dir', str(self.tmp / 'bk'))   # killed after the commit, before the done line
        rows = [json.loads(l) for l in (self.state / reopen.LOG).read_text().splitlines()]
        self.assertEqual(sorted(r['id'] for r in rows if r['state'] == 'pending'), sorted([a, b]))
        self.assertEqual([self.get(i).get('valid_to') for i in (a, b)], [None, None])

    def test_a_log_that_cannot_be_opened_rolls_the_pass_back_and_a_rerun_logs_the_ids(self):   # D2 (exp2 E2)
        a, b = self.two_stale()
        real = Path.open
        def bad(path, *x, **k):
            if path.name == reopen.LOG:
                raise OSError('disk full')
            return real(path, *x, **k)
        with mock.patch.object(Path, 'open', bad), self.assertRaises(OSError):
            self.run_script('--apply', '--backup-dir', str(self.tmp / 'bk'))
        self.assertEqual([self.get(i).get('valid_to') for i in (a, b)], [DAY, DAY])
        self.assertEqual(self.run_script('--apply', '--backup-dir', str(self.tmp / 'bk2'))['reopened'], 2)
        self.assertEqual(len([l for l in (self.state / reopen.LOG).read_text().splitlines() if '"pending"' in l]), 2)

    def test_the_reopened_record_keeps_no_chat_text_in_its_advice(self):   # D3
        (a, _) = self.two_stale()
        self.run_script('--apply', '--backup-dir', str(self.tmp / 'bk'))
        self.assertEqual(self.get(a)['reflect_proposal'], {'day': DAY, 'verdict': 'stale'})
        self.assertNotIn('secret chat quote', json.dumps(self.get(a)))

    def test_a_rebuild_from_the_vault_keeps_the_merge_stale_and_the_predecessor_open(self):   # D5
        w = self.world()
        self.run_script('--apply', '--backup-dir', str(self.tmp / 'bk'))
        c2 = core.Core(self.vault, self.tmp / 's2')
        c2.sync.sync(full=True)
        got = lambda i: c2.expand(i)['record']
        self.assertEqual(got(w['merged']).get('status'), 'stale')
        self.assertEqual([got(w[k]).get('valid_to') for k in ('a', 'b')], [None, None])


if __name__ == '__main__':
    unittest.main()
