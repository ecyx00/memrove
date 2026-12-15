#!/usr/bin/env python3
"""Write pipeline (state audit 2026-11-27): an outage is no verdict, capture keeps its cursor on a conflict, one lock holder, usage count, backup, hide, cursor order."""
from datetime import date, timedelta
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'template/.claude/scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.dont_write_bytecode = True
import v3_llm_test as base  # noqa: E402
import memrove_v3_backup as backup  # noqa: E402
import memrove_v3_capture as cap  # noqa: E402
import memrove_v3_chatlog as chatlog  # noqa: E402
import memrove_v3_imports as imports  # noqa: E402
import memrove_v3_llm as llm  # noqa: E402
import memrove_v3_queue as queue  # noqa: E402
from memrove_v3_sync import _hash  # noqa: E402

GOOD = json.dumps({'did': ['x'], 'decisions': [], 'rejected': [], 'open': []})
OUTAGES = ('claude-exit-1: Failed to authenticate: OAuth session expired', 'claude-timeout', 'claude-exit-1: rate limit reached')


def transcript(root, name, text='Bundan sonra her zaman testleri once yaz lutfen.'):
    tp = root / f'{name}.jsonl'
    tp.write_text(base.line(type='user', uuid='u1', message={'content': text}), encoding='utf-8')
    return tp


class J2Outage(base.Base):
    """Findings 1 and 2: auth, rate limit and timeout are no try, move no cursor and stop the run; an unparsable answer still quarantines."""

    def ev(self, name, tp):
        return {'event': 'SessionEnd', 'session': name, 'transcript_path': str(tp), 'project': 'p', 'day': '2026-11-27', 'at': 1}

    def test_outage_counts_no_try_and_keeps_the_cursor(self):
        for err in OUTAGES:
            with self.subTest(err=err):
                self.setUp()
                llm.RUNNER = lambda s, p, v=None: self.calls.append(p) or (None, 0.0, err)
                evs = [self.ev('s1', transcript(self.root, 's1')), self.ev('s2', transcript(self.root, 's2'))]
                for _ in range(queue.DEFAULT_TRIES + 1):
                    llm.session_notes(None, self.vault, self.state, evs)
                q = json.loads((self.state / 'j2-queue.json').read_text())
                self.assertEqual((q['quarantine'], q['tries']), ([], {}))
                self.assertEqual(json.loads((self.state / 'llm-cursors.json').read_text()), {})
                self.assertEqual(len(self.calls), queue.DEFAULT_TRIES + 1, 'an outage stops the run: one call per run, not one per session')
                self.assertEqual(queue.status(self.state)['last_error']['error'], err[:300])  # still visible to doctor
                llm.RUNNER = lambda s, p, v=None: (GOOD, 0.0, None)
                self.assertEqual(llm.session_notes(self.engine, self.vault, self.state, evs), 2)

    def test_unparsable_answer_still_quarantines_after_max_tries(self):
        llm.RUNNER = lambda s, p, v=None: ('no json here', 0.0, None)
        ev = self.ev('s1', transcript(self.root, 's1'))
        for _ in range(queue.DEFAULT_TRIES):
            llm.session_notes(None, self.vault, self.state, [ev])
        self.assertEqual(queue.status(self.state)['quarantined'], 1)

    def test_import_window_after_a_timeout_stays_unextracted(self):
        db = imports._db(self.state)
        db.execute("INSERT INTO x(id,src,session,project,date,kind,text) VALUES ('x-1','chatgpt','sess1','p','2026-11-01T10:00:00','user','Bundan sonra her zaman once test yaz.')")
        db.commit()
        db.close()
        left = lambda: sqlite3.connect(self.state / 'chatlog' / 'imports.db').execute('SELECT count(*) FROM x WHERE j2=0').fetchone()[0]
        llm.RUNNER = lambda s, p, v=None: (None, 0.0, 'claude-timeout')
        out = imports.extract(self.engine, self.vault, self.state, link=False)
        self.assertEqual((left(), out['stopped']), (1, 'failed'))
        llm.RUNNER = lambda s, p, v=None: ('no json here', 0.0, None)   # the model's own verdict: skipped for good, as before
        imports.extract(self.engine, self.vault, self.state, link=False)
        self.assertEqual(left(), 0)


class Capture(base.Base):
    def test_conflict_keeps_the_cursor_and_the_retry_writes_the_quote(self):
        quote = 'Bundan sonra testleri her zaman önce yaz.'
        tp = self.root / 't.jsonl'
        tp.write_text(base.line(type='user', message={'content': quote}), encoding='utf-8')
        typ, q = cap.capture(quote)[0]
        rid = 'q-' + cap._sha('p' + typ + q, 16)
        entry = self.engine.journal / (_hash(f'notes/captured/{rid}.md') + '.json')   # what a write killed between journal and note leaves
        entry.write_text(json.dumps({'source': f'notes/captured/{rid}.md', 'old_hash': None, 'content': 'x', 'kind': 'note'}))
        ev = {'event': 'SessionEnd', 'session': 's1', 'transcript_path': str(tp), 'cwd': str(self.root), 'project': 'p'}
        cap.run(self.engine, ev)
        cf = self.engine.state / 'capture-cursors.json'
        cursor = lambda: json.loads(cf.read_text()).get('s1', {}).get('cursor', 0) if cf.exists() else 0
        self.assertEqual((rid in self.records(), cursor()), (False, 0))
        entry.unlink()   # sync resolved it
        cap.run(self.engine, ev)
        self.assertEqual((rid in self.records(), cursor()), (True, tp.stat().st_size))

    def test_resumed_old_session_is_not_the_first_one_evicted(self):
        f = self.engine.state / 'capture-cursors.json'
        f.write_text(json.dumps({f's{i}': {'cursor': 0, 'tasks': {}} for i in range(200)}))
        tp = transcript(self.root, 't', 'plain words, nothing to capture here')
        cap.run(self.engine, {'event': 'SessionEnd', 'session': 's0', 'transcript_path': str(tp), 'cwd': str(self.root), 'project': 'p'})
        cap.run(self.engine, {'event': 'SessionEnd', 'session': 'new', 'transcript_path': str(tp), 'cwd': str(self.root), 'project': 'p'})
        self.assertIn('s0', json.loads(f.read_text()))


class J2State(base.Base):
    def test_decay_goes_on_after_a_record_whose_source_is_gone(self):
        old = (date.today() - timedelta(days=40)).isoformat()
        for rid in ('p-0-gone', 'p-1-ok'):
            self.engine.note_create(f'notes/inferred/{rid}.md', 'Use tabs ' + rid, {'id': rid, 'kind': 'decision', 'project': 'repo', 'verified_by': 'llm', 'origin': 'llm',
                                                                                 'status': 'active', 'last_seen': old, 'session': 's1'})
        (self.vault / 'notes/inferred/p-0-gone.md').unlink()
        self.assertEqual(llm.decay(self.engine), 1)
        self.assertEqual(self.records()['p-1-ok']['weight'], 0.5)

    def test_lock_has_one_live_holder_however_long_it_runs(self):
        lock = llm._locked(self.state)
        self.assertTrue(lock)
        os.utime(self.state / 'llm.lock', (time.time() - 3600, time.time() - 3600))   # a run of an hour: not stale while its process lives
        self.assertIsNone(llm._locked(self.state))
        lock.release()
        dead = subprocess.Popen([sys.executable, '-c', 'pass'])
        dead.wait()
        (self.state / 'llm.lock').write_text(str(dead.pid))   # killed holder: the OS freed its flock, the file is only a name
        self.assertTrue(llm._locked(self.state))

    def test_usage_count_is_atomic_and_a_torn_file_stops_instead_of_resetting(self):
        usage = self.state / 'llm-usage.json'
        (self.state / 'llm-config.json').write_text('{"daily_cap": 40}')
        usage.write_text(json.dumps({'day': date.today().isoformat(), 'calls': 40, 'by_job': {'j2': 40}}))
        st = {}
        self.assertIsNone(llm.call(self.state, self.vault, 'j2', 'x', status=st))
        self.assertEqual(st['reason'], 'cap')
        usage.write_text('{"day": "' + date.today().isoformat() + '", "ca')
        st = {}
        self.assertIsNone(llm.call(self.state, self.vault, 'j2', 'x', status=st))   # torn: kept aside, the day counts as spent, no call
        self.assertEqual((st['reason'], self.calls), ('cap', []))
        self.assertTrue((self.state / 'llm-usage.json.bad').read_text().startswith('{"day"'))
        self.assertEqual(queue.status(self.state)['last_error']['where'], 'j2')
        self.assertIn('unreadable', queue.status(self.state)['last_error']['msg'])
        self.assertIsNone(llm.call(self.state, self.vault, 'j2', 'x'))   # still spent later the same day
        self.reply['j2'] = {}
        yesterday = {'day': (date.today() - timedelta(days=1)).isoformat(), 'calls': 40}
        usage.write_text(json.dumps(yesterday))   # the next day starts a fresh count with no manual step
        self.assertIsNotNone(llm.call(self.state, self.vault, 'j2', 'x'))
        self.assertEqual(json.loads(usage.read_text())['calls'], 1)
        self.assertEqual([p.name for p in self.state.glob('llm-usage.json.*')], ['llm-usage.json.bad'])

    def test_registry_entry_written_during_the_calls_survives(self):
        tp = transcript(self.root, 's1')

        def runner(system, payload, vault=None):   # a hook worker that found the lock held registers a session while this worker waits for the model
            queue.register(self.state, [{'event': 'SessionEnd', 'session': 'late', 'transcript_path': str(tp), 'project': 'p', 'at': 5}])
            return GOOD, 0.0, None
        llm.RUNNER = runner
        llm.session_notes(self.engine, self.vault, self.state, [{'event': 'SessionEnd', 'session': 's1', 'transcript_path': str(tp), 'project': 'p', 'at': 1}])
        self.assertEqual(set(json.loads((self.state / 'llm-sessions.json').read_text())), {'s1', 'late'})

    def test_resumed_old_session_keeps_its_j2_cursor(self):
        cf = self.state / 'llm-cursors.json'
        cf.write_text(json.dumps({f's{i}': 1 for i in range(200)}))
        tp = transcript(self.root, 't')
        for sid in ('s0', 'new'):
            llm.session_notes(self.engine, self.vault, self.state, [{'event': 'SessionEnd', 'session': sid, 'transcript_path': str(tp), 'project': 'p', 'day': '2026-11-27', 'at': 1}])
        self.assertEqual(json.loads(cf.read_text())['s0'], tp.stat().st_size)


class Round2(base.Base):
    def test_aup_refusal_is_a_verdict_everywhere_one_rule(self):
        import memrove_v3_chattree as tree
        for err in ('claude-exit-1: This request violates our Usage Policy', 'blocked, see https://anthropic.com/legal/AUP', "I can't help with this"):
            self.assertTrue(queue.verdict(err) and tree.refused_err(err), err)
        for err in OUTAGES + (None,):
            self.assertFalse(queue.verdict(err) or tree.refused_err(err), err)

    def test_subcard_counts_an_aup_refusal_against_the_window(self):
        import memrove_v3_subcard as sc

        def call(state, vault, job, payload, root=None, budget=None, system=None, status=None, meta=None):
            status.update(reason='failed', err='claude-exit-1: usage policy')
        with mock.patch.object(sc.llm, 'call', call):
            _, why, bad = sc._call(self.state, self.vault, [(0, 0, 'text')], None, None, mock.Mock(is_set=lambda: False))
        self.assertEqual((why, bad), ('', True))

    def test_repeated_conflict_moves_on_and_keeps_the_quote_where_doctor_looks(self):
        quote = 'Bundan sonra testleri her zaman önce yaz.'
        tp = self.root / 't.jsonl'
        tp.write_text(base.line(type='user', message={'content': quote}), encoding='utf-8')
        typ, q = cap.capture(quote)[0]
        rid = 'q-' + cap._sha('p' + typ + q, 16)
        entry = self.engine.journal / (_hash(f'notes/captured/{rid}.md') + '.json')
        entry.write_text(json.dumps({'source': f'notes/captured/{rid}.md', 'old_hash': None, 'content': 'x', 'kind': 'note'}))
        ev = {'event': 'SessionEnd', 'session': 's1', 'transcript_path': str(tp), 'cwd': str(self.root), 'project': 'p'}
        cursor = lambda: json.loads((self.engine.state / 'capture-cursors.json').read_text())['s1']['cursor']
        for _ in range(cap.MAX_CONFLICTS - 1):
            cap.run(self.engine, ev)
            self.assertEqual(cursor(), 0)
        cap.run(self.engine, ev)
        self.assertEqual(cursor(), tp.stat().st_size)
        kept = [json.loads(x) for x in (self.engine.state / 'capture-conflicts.jsonl').read_text().splitlines()]
        self.assertEqual([(k['id'], k['text']) for k in kept], [(rid, q)])
        self.assertEqual(queue.status(self.engine.state)['last_error']['where'], 'capture')

    def test_rescan_rewrites_the_cursor_file_atomically(self):
        d = self.root / 'tr'
        d.mkdir()
        (d / 'sR.jsonl').write_text(base.line(type='user', message={'content': 'Postgres yerine SQLite ile devam edelim bu projede.'}, cwd=str(self.root)), encoding='utf-8')
        self.reply['j2'] = {'did': ['x'], 'decisions': [], 'rejected': [], 'open': []}
        llm.backfill(self.engine, self.vault, self.state, d)
        with mock.patch.object(llm.chatlog, 'write_json', wraps=chatlog.write_json) as w:
            llm.backfill(self.engine, self.vault, self.state, d, rescan='sR')
        self.assertIn(self.state / 'llm-cursors.json', [c.args[0] for c in w.call_args_list])


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='v3-wp-')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_backup_keeps_notes_named_lock_and_snapshots_every_db(self):
        v, s = self.root / 'v', self.root / 's'
        (v / 'notes').mkdir(parents=True)
        (s / 'chatlog').mkdir(parents=True)
        for n in ('Blockchain-notes.md', 'Clock-in decisions.md'):
            (v / 'notes' / n).write_text('# n\n')
        sqlite3.connect(s / 'chatlog' / 'docs.db').executescript('create table t(a); insert into t values (1);')
        sqlite3.connect(s / 'memory.sqlite3').executescript('create table metadata(key,value); create table records(id,payload); create table markdown_sources(id,source);')
        (s / 'llm.lock').write_text('1')
        (s / 'chatlog' / 'lock').write_text('')
        (s / 'chatlog' / 'seen.txt').write_text('a\n')
        plain = []
        orig = shutil.copy2
        with mock.patch.object(backup.shutil, 'copy2', lambda a, d: (plain.append(Path(a).name), orig(a, d))[1]):
            backup.backup(v, s, self.root / 'bk')
        files = set(json.loads((self.root / 'bk' / 'manifest.json').read_text())['files'])
        self.assertTrue({'Vault/notes/Blockchain-notes.md', 'Vault/notes/Clock-in decisions.md', 'state/chatlog/docs.db', 'state/chatlog/seen.txt'} <= files)
        self.assertEqual({f for f in files if f.endswith('lock')}, set())
        self.assertEqual([p for p in plain if p.endswith('.db')], [])
        self.assertEqual(sqlite3.connect(self.root / 'bk' / 'state' / 'chatlog' / 'docs.db').execute('select a from t').fetchone(), (1,))

    def test_hide_waits_for_the_hidden_lock(self):
        state = self.root / 'state'
        with chatlog.lock(state, wait=True, name='hidden.lock'):
            p = subprocess.Popen([sys.executable, '-c', 'import sys; sys.path.insert(0, sys.argv[1]); import memrove_v3_chatlog as c; c.hide(sys.argv[2], chat=[7])',
                                  str(ROOT / 'template/.claude/scripts'), str(state)])
            time.sleep(0.5)
            self.assertIsNone(p.poll(), 'a second forget must wait for the first one to finish writing')
        self.assertEqual(p.wait(timeout=20), 0)
        self.assertEqual(chatlog.hidden(state), {7})

    def test_write_json_sweeps_a_dead_writers_temp_file(self):
        f = self.root / 'cursors.json'
        dead, fresh = self.root / 'cursors.json.79735.tmp', self.root / 'cursors.json.4242.tmp'
        dead.write_text('x')
        fresh.write_text('x')
        os.utime(dead, (time.time() - 7200, time.time() - 7200))
        chatlog.write_json(f, {'a': 1})
        self.assertEqual((dead.exists(), fresh.exists()), (False, True))


if __name__ == '__main__':
    unittest.main()
