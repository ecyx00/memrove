#!/usr/bin/env python3
"""Forget reaches every derived copy: provenance (inputs) in each derived row's own store, one scan on forget, backups rotated.
Each test below failed on 9d0152e (state audits derived D1-D4, D6, D9, architecture X1, .bak copies). Temp dirs and stub model runners only."""
import contextlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'template/.claude/scripts'), str(ROOT / 'tests')]
sys.dont_write_bytecode = True
os.environ['MEMROVE_MODELD_SOCK'] = '/nonexistent/modeld.sock'  # daemon down: BM25 only
import memrove_core as core  # noqa: E402
import memrove_v3_backup as backup  # noqa: E402
import memrove_v3_card as card  # noqa: E402
import memrove_v3_chatlog as chatlog  # noqa: E402
import memrove_v3_chatsearch as cs  # noqa: E402
import memrove_v3_chattree as ct  # noqa: E402
import memrove_v3_docs as docs  # noqa: E402
import memrove_v3_embed as emb  # noqa: E402
import memrove_v3_entities as ent  # noqa: E402
import memrove_v3_forgetscan as fscan  # noqa: E402
import memrove_v3_hook as hook  # noqa: E402
import memrove_v3_ideacards as ic  # noqa: E402
import memrove_v3_llm as llm  # noqa: E402
import memrove_v3_trace as trace  # noqa: E402
import memrove_v3_wiki as wiki  # noqa: E402
import v3_wiki_test as T  # noqa: E402
from memrove_v3_sync import SyncEngine  # noqa: E402

DAY, SID = '2026-10-07', 'abcdef123456789'
N = 'zqnd7714'  # the needle: a token no other text of a test holds
TEXT = f'we always rotate the {N} credentials every ninety days'
DERIVED = f'owner keeps {N} credential rotation at ninety days'


def runner_for(**by_system):
    """A stub model: the reply is chosen by the prompt (system) object; anything else gets `other`."""
    def run(system, payload, vault=None, model=None):
        for key, reply in by_system.items():
            if system is {'ic': ic.SYSTEM, 'card': card.SYSTEM}.get(key):
                return json.dumps(reply(payload) if callable(reply) else reply), 0.0, None
        other = by_system.get('other')
        return (json.dumps(other), 0.0, None) if other is not None else (None, 0.0, 'no stub for this prompt')
    return run


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='fp-')).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.vault = self.tmp / 'v'
        self.vault.mkdir()
        self.c = core.Core(self.vault, self.tmp / 's')
        self.state = Path(self.c.state)
        (self.state / 'llm-config.json').write_text('{"card_job": true}', encoding='utf-8')   # the Haiku card job is off by default (B2); these tests drive it
        for k in ('MEMROVE_NO_LLM', 'MEMROVE_INVOKED_BY'):
            self.addCleanup(os.environ.__setitem__, k, os.environ[k]) if k in os.environ else None
            os.environ.pop(k, None)
        self.addCleanup(setattr, llm, 'RUNNER', llm.RUNNER)
        p = mock.patch.object(llm, 'disabled', return_value=False)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(ic, 'embed_missing', return_value=0)
        p.start()
        self.addCleanup(p.stop)

    def msg(self, text=TEXT):
        return chatlog.append(self.state, [{'kind': 'user', 'text': text, 'date': DAY + 'T10:00:00+00:00', 'src': 'claude'}])[0]['i']

    def rec(self, text, session=None, **kw):
        rid = self.c.ingest({'kind': 'decision', 'text': text, 'why': 'w', 'valid_from': DAY, **kw}, scope={'session': session})[0]['id']
        self.c._patch(rid, 'test', egress='external_ok')
        return rid

    def payload(self, rid):
        with self.c.store._connect() as db:
            row = db.execute('SELECT payload FROM records WHERE id=?', (rid,)).fetchone()
        return json.loads(row[0]) if row else None

    def reflect(self, answer):
        llm.RUNNER = runner_for(other=answer)
        return self.c.reflect(kind='dream', day=DAY)

    def old_merge(self, a, b, text, day=DAY):
        """A merge as reflect made it before B1 (reflect no longer merges): the merged record continues `a`, `b` is closed under it. -> the merged id"""
        res = self.c.update(a, {'text': text, 'source': 'memrove-reflect', 'valid_from': day})
        self.c._patch(b, 'close', valid_to=day, superseded_by=res['id'])
        self.c._patch(res['id'], 'reflect', reflect={'day': day, 'verdict': 'merged', 'from': [a, b]}, inputs=json.loads(fscan.rec_inputs(self.c.store, [a, b])))
        return res['id']


class NeedleTest(Base):
    """Done 1: plant a needle, run every derived writer, forget, find it nowhere under the state dir (backups included)."""

    def test_needle_nowhere_under_state_dir(self):
        mid = self.msg()
        r = self.c.ingest({'kind': 'decision', 'text': TEXT, 'why': 'w', 'valid_from': DAY}, scope={'session': SID})[0]['id']
        self.c._patch(r, 'test', egress='external_ok', content_msg=mid)
        r2 = self.rec('rotate credentials regularly please')
        o = self.rec('owner rule about credentials', user=True, valid_from='2026-09-02')
        # reflect: two proposals, no merge (B1); the merged record stands for one made before B1 (both records are the agent's)
        res = self.reflect({'duplicates': [{'ids': [r, o], 'text': DERIVED}, {'ids': [r, r2], 'text': DERIVED}]})
        self.assertEqual((res['merged'], len(res['proposals'])), ([], 2), res)
        merged = self.old_merge(r, r2, DERIVED)
        # idea cards, handoff card, chat search, records cache, vectors, chat tree
        llm.RUNNER = runner_for(ic=lambda p: [{'i': json.loads(l)['i'], 'card': DERIVED, 'project': '', 'topics': [N]} for l in p.splitlines()])
        self.assertEqual(ic.build(str(self.state), str(self.vault), max_calls=3)['cards'], 1)
        tp = self.tmp / 't.jsonl'
        tp.write_text(''.join(json.dumps({'type': 'user', 'message': {'content': u}}) + '\n' for u in ['hi', f'karar verdim, {N} anahtarlarini donduralim', 'tamam']), encoding='utf-8')
        llm.RUNNER = runner_for(card={'did': [DERIVED], 'why': [], 'open': [], 'next': f'rotate {N}'})
        ev = [{'event': 'SessionEnd', 'session': SID, 'transcript_path': str(tp), 'project': 'repo', 'day': DAY, 'at': 1}]
        self.assertEqual(card.draft_all(self.c.sync, self.vault, self.state, ev), {'drafted': 1})
        cs.sync(str(self.state))
        self.assertTrue(cs.records(str(self.state), N, top=5))
        emb.refresh(str(self.state), spec='ngram')
        ct.Memory(str(self.state)).sync()
        mem = ct.Memory(str(self.state))
        mem.sync()
        mem.save()
        # wiki page citing the message and the record, published
        git = lambda *a: subprocess.run(['git', '-C', str(self.tmp / 'repo'), *a], check=True, capture_output=True)
        (self.tmp / 'repo/docs/state').mkdir(parents=True)
        (self.tmp / 'repo/docs/state/2026-10-09-x.md').write_text('notes\n')
        (self.tmp / 'repo/a.py').write_text('x = 1\n')
        git('init')
        git('add', '.')
        git('-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-m', 'init')
        pd = self.vault / 'wiki/_concepts'
        pd.mkdir(parents=True)
        (pd / 'other.md').write_text('x')
        page = pd / 'k.md'
        body = T.CONCEPT.format(root=self.tmp / 'repo', roots='', basics=f'{N} rotates.', own=f'| measurement | [m:{mid}] | theory |')
        page.write_text(body.replace('[m:7]', f'[memrove:{r}]').replace('title: K', f'title: K {N}').replace('# K\n', f'# K {N}\n'))
        self.assertEqual(wiki.publish(page, self.c.store, str(self.state), str(self.vault)), [])
        # backups the old way: copies of the stores and the chat log, a cache left by a crashed writer
        shutil.copy(self.state / 'memory.sqlite3', self.state / 'memory.sqlite3.bak-test')
        shutil.copytree(self.state / 'chatlog', self.state / 'chatlog.bak-1')
        (self.state / 'records-cache.json.99999').write_text('{"records": {}}' + TEXT)
        own_note = self.vault / self.payload(r)['source']
        raw = fscan.raw_log(self.state)
        raw_in_snapshots = lambda: {b / p.relative_to(self.state) for b in (self.state / 'backups').glob('*') for p in raw}  # the L0 files are kept by design, in snapshots too
        scan = lambda: [p for p in fscan.find(self.state, [N], skip=raw | raw_in_snapshots())] + [p for p in fscan.find(self.vault, [N], skip=[own_note])]
        planted = {p.name for p in scan()}
        for want in ('memory.sqlite3', 'ideacards.sqlite3', 'reflect-proposals.jsonl', 'records-cache.json', 'search.db', 'k.md', 'index.json', f'{card._cid(SID)}.md'):
            self.assertIn(want, planted, f'the needle was not planted in {want}: the test would pass without the fix')
        links = lambda: {i for (i,) in sqlite3.connect(self.state / 'vectors.sqlite3').execute('SELECT id FROM link')}  # vectors hold floats keyed by record id, no text to grep
        self.assertIn(merged, links())
        out = self.c.forget(r, 'hard')['deleted']
        rotated = backup.run_owed(self.state)  # the worker's part of the forget
        self.assertNotIn(merged, links())
        self.assertEqual([str(p.relative_to(self.tmp)) for p in scan()], [], out)
        self.assertTrue(rotated['rotated'], rotated)
        self.assertEqual(sorted(p.name for p in self.state.glob('*.bak*')), [])
        self.assertEqual(len(list((self.state / 'backups').iterdir())), 1)
        self.assertIsNone(chatlog.get(str(self.state), mid))          # the raw log keeps the line (L0), no reader returns it
        self.assertIsNone(self.payload(merged))
        self.assertIsNone(self.payload(card._cid(SID)))
        self.assertIsNotNone(self.payload(o), 'the owner record that only shared a proposal is not derived from the forgotten one')
        again = self.c.forget(r, 'hard')                              # resumed path: idempotent
        self.assertTrue(again['resumed'])
        self.assertEqual(scan(), [])


class CardsRace(Base):
    """D1: a card is written after the forget, and a locked file hid the forget."""

    def world(self):
        mid = self.msg()
        rid = self.c.ingest({'kind': 'decision', 'text': TEXT, 'why': 'w'})[0]['id']
        return mid, rid

    def reply(self, p):
        return [{'i': json.loads(l)['i'], 'card': DERIVED, 'project': '', 'topics': [N]} for l in p.splitlines()]

    def test_card_built_while_the_owner_forgets_is_not_kept(self):
        mid, rid = self.world()

        def during_model_call(payload):
            self.c.forget(rid, 'hard')
            return self.reply(payload)
        llm.RUNNER = runner_for(ic=during_model_call)
        ic.build(str(self.state), str(self.vault), max_calls=3)
        self.assertEqual(ic.get_cards(str(self.state), [mid]), {})
        self.assertEqual(ic.search_cards(str(self.state), 'credential rotation'), [])

    def test_locked_cards_file_makes_forget_fail_and_a_rerun_finishes_it(self):
        mid, rid = self.world()
        db = ic.connect(str(self.state))
        ic.store(db, {mid: (DERIVED, '', N)}, {mid: TEXT})
        db.close()
        lock = sqlite3.connect(self.state / 'ideacards.sqlite3', timeout=1, isolation_level=None)
        lock.execute('BEGIN EXCLUSIVE')
        with mock.patch.object(fscan, 'TIMEOUT', 0.2), self.assertRaises(sqlite3.OperationalError):
            self.c.forget(rid, 'hard')
        lock.execute('ROLLBACK')
        lock.close()
        self.assertIsNotNone(self.payload(rid), 'a failed scrub must not delete the record: the rerun still has its text')
        self.c.forget(rid, 'hard')
        self.assertEqual(ic.get_cards(str(self.state), [mid]), {})

    def test_rows_from_before_provenance_are_found_by_their_message_id(self):
        mid, rid = self.world()
        db = ic.connect(str(self.state))
        db.execute("INSERT INTO cards(id,card,project,topics,ts,inputs) VALUES (?,?,?,?,0,NULL)", (mid, DERIVED, '', N))  # a row of an older build: no inputs column value
        db.execute('INSERT INTO cards_fts(rowid,card,topics,project) VALUES (?,?,?,?)', (mid, DERIVED, N, ''))
        db.commit()
        db.close()
        self.c.forget(rid, 'hard')
        self.assertEqual(fscan.find(self.state, [N], skip=fscan.raw_log(self.state)), [])


class Reflect(Base):
    """D2 proposals keep text; D3 a merge is derived from its predecessors."""

    def two(self, session=None):
        self.msg('deploy secretproject on fridays only')
        return self.rec('deploy secretproject on fridays only', session=session), self.rec('secretproject deploys happen only on fridays', session=session)

    def test_d2_proposal_with_a_forgotten_record_is_dropped(self):
        a = self.rec('never use tabs in the secretproject codebase', user=True, valid_from='2026-09-02')
        self.msg('we use sqlite for the store')
        b = self.rec('never use tabs in the secretproject codebase please')
        self.reflect({'duplicates': [{'ids': [a, b], 'text': 'never use tabs in the secretproject codebase'}]})
        prop = self.state / 'reflect-proposals.jsonl'
        self.assertIn('secretproject', prop.read_text())
        self.c.forget(a, 'hard')
        self.assertNotIn('secretproject', prop.read_text())

    def test_d2_proposal_quoting_forgotten_text_is_dropped(self):
        prop = self.state / 'reflect-proposals.jsonl'
        prop.write_text(json.dumps({'day': DAY, 'verdict': 'stale', 'id': 'someone-else', 'quote': TEXT, 'why': 'x'}) + '\n' + json.dumps({'day': DAY, 'verdict': 'stale', 'id': 'keep', 'quote': 'unrelated words here'}) + '\n')
        rid = self.c.ingest({'kind': 'decision', 'text': TEXT, 'why': 'w'})[0]['id']
        self.c.forget(rid, 'hard')
        self.assertEqual([json.loads(l)['id'] for l in prop.read_text().splitlines()], ['keep'])

    def test_d3_forgetting_a_session_forgets_the_merge_made_from_it(self):
        a, b = self.two(session='sess-forget-me')
        merged = self.old_merge(a, b, 'secretproject deploys only on fridays')
        self.assertEqual([i for i in json.loads(self.c.expand(merged)['record'].get('inputs') and json.dumps(self.c.expand(merged)['record']['inputs']))], [[f'rec:{a}', mock.ANY], [f'rec:{b}', mock.ANY]] if False else [i for i in self.c.expand(merged)['record']['inputs']])
        self.assertEqual({k for k, _ in self.c.expand(merged)['record']['inputs']}, {f'rec:{a}', f'rec:{b}'})
        self.c.forget({'session': 'sess-forget-me'}, 'hard')
        self.assertIsNone(self.payload(merged))
        self.assertEqual(self.c.recall('secretproject deploys fridays', k=5), [])

    def test_d3_forgetting_the_merged_record_forgets_its_predecessors(self):
        a, b = self.two()
        merged = self.old_merge(a, b, 'secretproject deploys only on fridays')
        out = self.c.forget(merged, 'hard')
        self.assertEqual(sorted(out['ids']), sorted([merged, a, b]))
        with self.c.store._connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM records WHERE payload LIKE '%secretproject%'").fetchone()[0], 0)


class Entities(Base):
    """D4: a profile served as fresh after its doc was detached, changed, or raced."""
    A, B = 'doc:repo/docs/supabase.md', 'doc:repo/docs/auth.md'

    def setUp(self):
        super().setUp()
        self.reply = {}
        self.root = self.tmp / 'repo'
        (self.root / 'docs').mkdir(parents=True)
        (self.root / 'docs/supabase.md').write_text('# Supabase settings\n\nRLS is on for every table.\n')
        (self.root / 'docs/auth.md').write_text('# Auth rules\n\nLogin goes through Supabase auth.\n')
        self.vault, self.st = self.tmp / 'ev', self.tmp / 'es'
        self.vault.mkdir()
        self.eng = SyncEngine(self.vault, self.st)
        ent._CACHE.clear()
        docs.scan(self.eng.store, self.root)

        def run(system, payload, vault=None):
            job = next(k for k, v in llm.SYSTEM.items() if v == system)
            r = self.reply.get(job)
            return (json.dumps(r) if r is not None else None), 0.0, (None if r is not None else 'boom')
        llm.RUNNER = run
        self.sb = {'name': 'Supabase', 'aliases': ['supabase'], 'kind': 'service'}

    def tag(self, a, b):
        self.reply['j3'] = {'items': [{'id': self.A, 'kind': 'reference', 'topics': [], 'entities': a}, {'id': self.B, 'kind': 'rule', 'topics': [], 'entities': b}]}
        llm.tag_docs(self.eng, self.vault, self.st)

    def entity(self):
        with self.eng.store._connect() as db:
            return {x['id']: x for x in ent.all_entities(db)}['entity:supabase']

    def test_a_detached_doc_takes_its_profile_lines_with_it(self):
        self.tag([self.sb], [self.sb])
        self.reply['j4'] = {'sections': {'what': [f'RLS is on for every table [{self.A}]', f'Login goes through auth [{self.B}]']}}
        self.assertEqual(ent.compile_entities(self.eng.store, self.vault, self.st, self.root), 1)
        ent.record_doc_entities(self.eng.store, self.B, [])
        ent._CACHE.clear()
        ent.refresh_stale(self.eng.store)
        e = self.entity()
        self.assertEqual([p['t'][-30:] for p in e['profile']], [f'RLS is on for every table [{self.A}]'[-30:]])
        self.assertTrue(e['stale'])
        self.assertNotIn('auth', ent.match(self.eng.store, 'how do I configure supabase login')[0][2])

    def test_c_a_changed_doc_stops_serving_its_old_profile_lines(self):
        self.tag([self.sb], [])
        self.reply['j4'] = {'sections': {'what': [f'RLS is on for every table [{self.A}]']}}
        ent.compile_entities(self.eng.store, self.vault, self.st, self.root)
        (self.root / 'docs/supabase.md').write_text('# Supabase settings\n\nRLS is OFF now, tables are public.\n')
        docs.scan(self.eng.store, self.root)
        ent._CACHE.clear()
        self.assertEqual(ent.refresh_stale(self.eng.store), 1)
        self.reply.pop('j4')
        with mock.patch.dict(os.environ, {'MEMROVE_NO_LLM': '1'}), mock.patch.object(llm, 'disabled', return_value=True):
            self.assertEqual(ent.compile_entities(self.eng.store, self.vault, self.st, self.root), 0)
        ent._CACHE.clear()
        self.assertEqual(ent.match(self.eng.store, 'supabase rls')[0][2], '')

    def test_b_a_retag_during_the_model_call_keeps_the_entity_stale(self):
        self.tag([self.sb], [])
        real = llm.call

        def racing(*a, **k):
            if a[2] == 'j4':  # a re-tag attaches auth.md while the model is thinking
                ent.record_doc_entities(self.eng.store, self.B, [self.sb])
            return real(*a, **k)
        self.reply['j4'] = {'sections': {'what': [f'RLS is on for every table [{self.A}]']}}
        with mock.patch.object(llm, 'call', racing):
            ent.compile_entities(self.eng.store, self.vault, self.st, self.root)
        e = self.entity()
        self.assertEqual(e['sources'], sorted([self.A, self.B]))
        self.assertTrue(e['stale'])


class Wiki(Base):
    """D6: a published page is not a one-way latch."""

    def page(self, cites):
        git = lambda *a: subprocess.run(['git', '-C', str(self.tmp / 'repo'), *a], check=True, capture_output=True)
        (self.tmp / 'repo/docs/state').mkdir(parents=True)
        (self.tmp / 'repo/docs/state/2026-10-09-x.md').write_text('notes\n')
        (self.tmp / 'repo/a.py').write_text('x = 1\n')
        git('init')
        git('add', '.')
        git('-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-m', 'init')
        d = self.vault / 'wiki/_concepts'
        d.mkdir(parents=True)
        (d / 'other.md').write_text('x')
        p = d / 'k.md'
        p.write_text(T.CONCEPT.format(root=self.tmp / 'repo', roots='', basics='A cache is an intermediate memory.', own=f'| measurement | {cites[0]} | theory |').replace('- Sorun. [m:7]', '\n'.join(f'- Sorun. {c}' for c in cites)))
        return p

    def test_a_recheck_unpublishes_a_page_that_no_longer_resolves(self):
        mid = self.msg()
        p = self.page([f'[m:{mid}]'])
        self.assertEqual(wiki.publish(p, self.c.store, str(self.state), str(self.vault)), [])
        chatlog.hide(str(self.state), [mid])  # what a forget of the message does
        self.assertTrue(wiki.check(p, self.c.store, str(self.state), str(self.vault)))
        self.assertEqual(wiki.recheck(self.c.store, str(self.state), str(self.vault)), {'k': 1})
        e = json.loads((self.vault / 'wiki/demo/index.json').read_text())['groups'][0]['pages'][0]
        self.assertEqual(e['status'], 'stale')

    def test_hard_forget_unpublishes_the_page_in_the_same_call(self):   # F4: no window; Core.forget -> _scan_derived -> forgetscan.scrub_wiki (:165) drops page and entry
        mid = self.msg()
        rid = self.c.ingest({'kind': 'decision', 'text': TEXT, 'why': 'w'})[0]['id']
        p = self.page([f'[m:{mid}]'])
        self.assertEqual(wiki.publish(p, self.c.store, str(self.state), str(self.vault)), [])
        self.c.forget(rid, 'hard')   # hides every message with the same text
        self.assertEqual(json.loads((self.vault / 'wiki/demo/index.json').read_text())['groups'][0]['pages'], [])
        self.assertFalse(p.exists())

    def test_tombstone_forget_unpublishes_the_page_in_the_same_call(self):   # r5: a tombstone left the index entry `ok` until the worker's stale scan
        rid = self.c.ingest({'kind': 'decision', 'text': 'queue store is sqlite', 'why': 'w'})[0]['id']
        p = self.page([f'[memrove:{rid}]'])
        self.assertEqual(wiki.publish(p, self.c.store, str(self.state), str(self.vault)), [])
        self.c.forget(rid, 'tombstone')
        e = json.loads((self.vault / 'wiki/demo/index.json').read_text())['groups'][0]['pages'][0]
        self.assertEqual(e['status'], 'stale')

    def test_a_failed_recheck_never_fails_a_done_forget(self):
        rid = self.c.ingest({'kind': 'decision', 'text': 'queue store is sqlite', 'why': 'w'})[0]['id']
        from unittest import mock
        with mock.patch.object(wiki, 'recheck', side_effect=OSError('locked')):
            out = self.c.forget(rid, 'tombstone')
        self.assertEqual(out['deleted']['wiki']['error'], 'OSError')

    def test_b_a_tombstoned_record_is_not_a_source(self):
        live = self.c.ingest({'kind': 'decision', 'text': 'queue store is sqlite', 'why': 'w'})[0]['id']
        dead = self.c.ingest({'kind': 'decision', 'text': 'deploy on mondays', 'why': 'w'})[0]['id']
        self.c.forget(dead, 'tombstone')
        p = self.page([f'[memrove:{live}]', f'[memrove:{dead}]'])
        errs = wiki.check(p, self.c.store, str(self.state), str(self.vault))
        self.assertEqual(errs, [f'unresolved tag [memrove:{dead}]'])

    def test_c_concurrent_publishes_keep_both_entries(self):
        root = self.tmp / 'wiki' / 'demo'
        meta = lambda s: {'project': 'demo', 'root': '/x', 'updated': '2026-10-10', 'slug': s, 'title': s, 'one_liner': s + '.'}
        wiki._index_entry(root, meta('seed'), 'Concepts')
        real, nested = json.loads, []

        def interleave(*a, **k):
            out = real(*a, **k)
            if not nested:  # writer A has just read the index; writer B runs now (in a thread: a lock makes it wait for A)
                nested.append(threading.Thread(target=wiki._index_entry, args=(root, meta('page-b'), 'Concepts')))
                nested[0].start()
                nested[0].join(1)
            return out
        with mock.patch.object(wiki.json, 'loads', interleave):
            wiki._index_entry(root, meta('page-a'), 'Concepts')
        nested[0].join(10)
        self.assertEqual(sorted(p['slug'] for p in real((root / 'index.json').read_text())['groups'][0]['pages']), ['page-a', 'page-b', 'seed'])


class EntityForget(Base):
    """I2: a profile line that cites a forgotten record is not served."""

    def test_a_profile_line_citing_a_forgotten_record_goes(self):
        rid = self.rec(TEXT)
        doc = 'doc:repo/docs/auth.md'
        with self.c.store._connect() as db:
            ent._load(db)
            ent._save(db, {'id': 'entity:auth', 'kind': 'entity', 'name': 'Auth', 'aliases': [], 'entity_kind': 'concept', 'sources': [doc, rid], 'source_hashes': {},
                           'compiled_at': None, 'stale': False, 'profile': [{'s': 'what', 't': f'rotate the {N} credentials [{rid}]'}, {'s': 'what', 't': f'login uses tokens [{doc}]'}]})
        self.c.forget(rid, 'hard')
        with self.c.store._connect() as db:
            e = ent._load(db)['entity:auth']
        self.assertEqual([p['t'] for p in e['profile']], [f'login uses tokens [{doc}]'])
        self.assertEqual(e['sources'], [doc])
        self.assertTrue(e['stale'])
        self.assertEqual(fscan.find(self.state, [N], skip=fscan.raw_log(self.state)), [])

    def test_hits_ignores_inputs_of_another_shape(self):
        for raw in ('"just text"', '{"a": 1}', '[1, 2]', '[[["x"], "h"]]', '[[]]', None):
            self.assertFalse(fscan.hits(raw, {'rec:x'}), raw)
        self.assertTrue(fscan.hits('[["rec:x", "h"], 5]', {'rec:x'}))


class CardForget(Base):
    """D9: handoff card of a forgotten session, and a failed draft that nothing retried."""

    def setUp(self):
        super().setUp()
        self.tp = self.tmp / 't.jsonl'
        self.tp.write_text(''.join(json.dumps({'type': 'user', 'message': {'content': u}}) + '\n' for u in ['merhaba', f'karar verdim, {N} icin sqlite kullanalim', 'tamam']), encoding='utf-8')
        self.ev = [{'event': 'SessionEnd', 'session': SID, 'transcript_path': str(self.tp), 'project': 'repo', 'day': DAY, 'at': 1}]
        self.calls = []

        def run(system, payload, vault=None, model=None):
            self.calls.append(payload)
            return (None, 0.0, 'network down') if self.down else (json.dumps({'did': [f'Chose sqlite for {N}'], 'why': [], 'open': [], 'next': 'go'}), 0.0, None)
        self.down = False
        llm.RUNNER = run

    def draft(self, events=None):
        return card.draft_all(self.c.sync, self.vault, self.state, self.ev if events is None else events)

    def test_a_failed_draft_is_kept_and_retried_without_a_new_event(self):
        self.down = True
        self.assertEqual(self.draft(), {'drafted': 0})
        self.assertEqual(list(json.loads((self.state / 'card-pending.json').read_text())), [SID])
        self.down = False
        self.assertEqual(self.draft([]), {'drafted': 1})
        self.assertFalse(json.loads((self.state / 'card-pending.json').read_text()))
        self.assertIn(N, card.block(self.state, 'repo'))

    def test_a_gives_up_after_max_tries_of_failed_calls(self):
        self.down = True
        for _ in range(card.MAX_TRIES + 2):
            self.draft(self.ev if not self.calls else [])
        self.assertEqual(len(self.calls), card.MAX_TRIES)

    def test_b_a_forgotten_session_is_not_sent_to_the_model_again(self):
        self.assertEqual(self.draft(), {'drafted': 1})
        self.c.forget({'session': SID}, 'hard')
        self.assertEqual(card.block(self.state, 'repo'), '')
        n = len(self.calls)
        self.assertEqual(self.draft(), {'drafted': 0})
        self.assertEqual(len(self.calls), n)
        self.assertEqual(card.block(self.state, 'repo'), '')

    def test_i4_a_forget_during_the_model_call_keeps_the_card_unwritten(self):
        self.rec('queue uses sqlite', session=SID)

        def run(system, payload, vault=None, model=None):
            self.c.forget({'session': SID}, 'hard')
            return json.dumps({'did': [f'Chose sqlite for {N}'], 'why': [], 'open': [], 'next': 'go'}), 0.0, None
        llm.RUNNER = run
        self.assertEqual(self.draft(), {'drafted': 0})
        self.assertEqual(card.block(self.state, 'repo'), '')
        self.assertEqual(fscan.find(self.state, [N], skip=fscan.raw_log(self.state)), [])

    def test_c_a_card_from_before_provenance_is_found_by_its_session(self):
        rid = self.rec('queue uses sqlite', session=SID)
        self.assertEqual(self.draft(), {'drafted': 1})
        with self.c.store._connect() as db:  # a card of an older build: no `inputs` in its payload
            p = json.loads(db.execute('SELECT payload FROM records WHERE id=?', (card._cid(SID),)).fetchone()[0])
            del p['inputs']
            db.execute('UPDATE records SET payload=? WHERE id=?', (json.dumps(p), card._cid(SID)))
        self.c.forget(rid, 'hard')
        self.assertEqual(card.block(self.state, 'repo'), '')

    def test_c_forgetting_a_record_of_the_session_takes_its_card(self):
        rid = self.rec('queue uses sqlite', session=SID)
        self.assertEqual(self.draft(), {'drafted': 1})
        self.assertIn(N, card.block(self.state, 'repo'))
        self.c.forget(rid, 'hard')
        self.assertEqual(card.block(self.state, 'repo'), '')
        self.assertEqual(self.draft(), {'drafted': 0})  # the transcript on disk would bring the text back
        self.assertEqual(card.block(self.state, 'repo'), '')


class RecordsCache(Base):
    """X1: records-cache.json kept the text of a hard-forgotten record."""

    def test_forgotten_record_leaves_the_cache_and_does_not_come_back(self):
        rid = self.rec(TEXT)
        keep = self.rec('another decision about queues and sqlite')
        self.assertTrue(cs.records(str(self.state), N, top=5))
        cache = self.state / 'records-cache.json'
        self.assertIn(N, cache.read_text())
        self.c.forget(rid, 'hard')
        self.assertNotIn(N, cache.read_text())
        cs.records(str(self.state), 'queues', top=5)
        self.assertNotIn(N, cache.read_text())
        self.assertIn(keep, json.loads(cache.read_text())['records'])

    def test_the_save_itself_prunes_ids_gone_from_the_store(self):
        rid = self.rec(TEXT)
        cs.records(str(self.state), N, top=5)
        with self.c.store._connect() as db:  # the record is gone from the store without going through forget
            db.execute('DELETE FROM records WHERE id=?', (rid,))
        cs.records(str(self.state), N, top=5)
        self.assertNotIn(rid, json.loads((self.state / 'records-cache.json').read_text())['records'])


class Backups(Base):
    """B14: after a verified forget one fresh snapshot stays and every older backup goes; the trace queue keeps hashes."""

    def test_rotation_keeps_only_the_fresh_snapshot(self):
        rid = self.rec(TEXT)
        (self.state / 'memory.sqlite3.bak-old').write_bytes(b'x' + TEXT.encode())
        (self.state / 'backups').mkdir()
        (self.state / 'backups/20260101T000000000000000Z').mkdir()
        (self.state / 'backups/20260101T000000000000000Z/memory.sqlite3').write_bytes(TEXT.encode())
        with mock.patch.object(backup, 'rotate', side_effect=AssertionError('forget must not rotate')):
            t = time.time()
            self.assertEqual(self.c.forget(rid, 'hard')['deleted']['backups'], {'rotated': False, 'owed': True})  # item 1: returns without the snapshot
            self.assertLess(time.time() - t, 10, 'the forget returns without the snapshot')
        self.assertTrue((self.state / 'memory.sqlite3.bak-old').exists())
        out = backup.run_owed(self.state)  # item 2: the worker's run rotates and clears the marker
        self.assertTrue(out['rotated'], out)
        self.assertEqual(sorted(out['deleted']), ['20260101T000000000000000Z', 'memory.sqlite3.bak-old'])
        self.assertEqual(len(list((self.state / 'backups').iterdir())), 1)
        self.assertEqual(list((self.state / backup.OWED).iterdir()), [])
        self.assertEqual(backup.run_owed(self.state), {}, 'nothing owed: no second rotation')

    def test_a_forget_during_the_rotation_keeps_its_marker(self):
        rid, rid2 = self.rec(TEXT), self.rec('a second decision about rotating other keys')
        (self.state / 'memory.sqlite3.bak-old').write_bytes(b'old')
        self.c.forget(rid, 'hard')
        real = backup.rotate

        def rotate_while_forgetting(*a, **k):
            self.c.forget(rid2, 'hard')  # lands while the worker copies
            return real(*a, **k)
        with mock.patch.object(backup, 'rotate', rotate_while_forgetting):
            self.assertTrue(backup.run_owed(self.state)['rotated'])
        self.assertEqual(len(list((self.state / backup.OWED).iterdir())), 2, 'the second forget is still owed')
        self.assertTrue(backup.run_owed(self.state)['rotated'])
        self.assertEqual(list((self.state / backup.OWED).iterdir()), [])

    def test_a_crash_before_the_worker_or_inside_it_still_rotates_and_the_marker_has_no_text(self):
        rid = self.rec(TEXT)
        (self.state / 'memory.sqlite3.bak-old').write_bytes(b'old')
        self.c.forget(rid, 'hard')  # the process ends here: no worker ran
        marks = list((self.state / backup.OWED).iterdir())
        self.assertEqual(len(marks), 2)
        self.assertNotIn(N, marks[0].name + marks[0].read_text())
        with mock.patch.object(backup, 'rotate', side_effect=OSError('disk full')), self.assertRaises(OSError):
            backup.run_owed(self.state)  # the worker dies mid-rotation: the marker stays
        self.assertEqual(list((self.state / backup.OWED).iterdir()), marks)
        self.assertTrue(backup.run_owed(self.state)['rotated'])  # a later worker, a new process in effect: only the files on disk carry the debt
        self.assertFalse((self.state / 'memory.sqlite3.bak-old').exists())

    def test_the_worker_entry_rotates(self):
        rid = self.rec(TEXT)
        (self.state / 'memory.sqlite3.bak-old').write_bytes(b'old')
        self.c.forget(rid, 'hard')
        hook.run_worker(self.vault, self.state)  # the real worker entry, an empty queue: no SessionEnd, no sweep, only the marker
        self.assertFalse((self.state / 'memory.sqlite3.bak-old').exists())
        self.assertEqual(list((self.state / backup.OWED).iterdir()), [])

    def test_a_derived_row_naming_a_forgotten_key_in_the_snapshot_deletes_nothing(self):
        rid = self.rec(TEXT)
        mid = self.msg()
        (self.state / 'memory.sqlite3.bak-old').write_bytes(b'old')
        self.c.forget(rid, 'hard')
        db = ic.connect(str(self.state))  # a derived row the scan missed (a writer that raced the forget)
        db.execute('INSERT INTO cards(id,card,project,topics,ts,inputs) VALUES (?,?,?,?,0,?)', (mid, DERIVED, '', N, json.dumps([[f'rec:{rid}', 'h']])))
        db.commit()
        db.close()
        out = backup.run_owed(self.state)  # the worker has no text: the check is by key
        self.assertFalse(out['rotated'], out)
        self.assertEqual(out['left'], [f'ideacards.sqlite3:cards:{mid}'])
        self.assertTrue((self.state / 'memory.sqlite3.bak-old').exists())
        self.assertFalse((self.state / 'backups').exists() and list((self.state / 'backups').iterdir()), 'the failed snapshot is removed')
        self.assertEqual(len(list((self.state / backup.OWED).iterdir())), 2, 'the debt stays')
        ic.connect(str(self.state)).execute('DELETE FROM cards').connection.commit()
        (self.state / backup.LEFT).unlink()  # the backoff wait has passed
        self.assertTrue(backup.run_owed(self.state)['rotated'])

    def test_the_marker_is_durable_before_the_commit(self):
        rid, rid2 = self.rec(TEXT), self.rec('another decision about rotating other keys')
        with mock.patch.object(core, 'keep_forgotten', side_effect=OSError('crash')), self.assertRaises(OSError):
            self.c.forget(rid, 'hard')  # dies before the commit: an extra rotation later is harmless
        self.assertEqual(len(list((self.state / backup.OWED).iterdir())), 1)
        for p in (self.state / backup.OWED).iterdir():
            p.unlink()
        with mock.patch.object(core.Core, '_scan_derived', side_effect=OSError('crash')), mock.patch('os.fsync', wraps=os.fsync) as sync, self.assertRaises(OSError):
            self.c.forget(rid2, 'hard')  # dies after the commit: the marker the old code wrote last is now written in a finally
        self.assertEqual(len(list((self.state / backup.OWED).iterdir())), 2)
        self.assertGreaterEqual(sync.call_count, 2, 'the marker file and its directory are synced')

    def test_a_snapshot_that_holds_the_text_deletes_nothing(self):
        rid = self.rec(TEXT)
        (self.state / 'memory.sqlite3.bak-old').write_bytes(b'old')
        (self.state / 'leak.txt').write_text(TEXT)  # a copy of the text no scan knows about
        self.c.forget(rid, 'hard')
        out = backup.rotate(self.state, [TEXT])  # the check stays in rotate; the worker has no text to pass (hashes only)
        self.assertFalse(out['rotated'])
        self.assertEqual(out['left'], ['leak.txt'])
        self.assertTrue((self.state / 'memory.sqlite3.bak-old').exists())
        self.assertFalse((self.state / 'backups').exists() and list((self.state / 'backups').iterdir()))

    def test_a_rerun_after_a_crash_rotates_the_backups_too(self):
        rid = self.rec(TEXT)
        (self.state / 'memory.sqlite3.bak-old').write_bytes(b'x' + TEXT.encode())
        self.c.forget(rid, 'hard', rotate=False)  # the forget committed and stopped before the snapshot
        self.assertTrue((self.state / 'memory.sqlite3.bak-old').exists())
        out = self.c.forget(rid, 'hard')
        self.assertTrue(out['resumed'])
        self.assertTrue(out['deleted']['backups']['owed'], out)
        self.assertTrue(backup.run_owed(self.state)['rotated'])
        self.assertFalse((self.state / 'memory.sqlite3.bak-old').exists())
        self.assertEqual(len(list((self.state / 'backups').iterdir())), 1)

    def test_find_with_many_forms_finds_each_alignment_and_a_chunk_boundary(self):
        forms = [f'needle number {i} with some padding words {i * 7919}' for i in range(fscan.MANY + 20)]
        for k, off in enumerate([0, 1, 5, 7, (1 << 24) - 20, (1 << 24) - 3, (1 << 24) + 5]):  # every offset mod 8, and across the 16 MB chunk edge
            b = bytearray(b'\x07' * ((1 << 24) + 100))
            b[off:off + len(forms[k])] = forms[k].upper().encode()  # find is case-insensitive
            (self.tmp / f'f{k}').write_bytes(bytes(b))
        (self.tmp / 'clean').write_bytes(b'\x07' * 1000)
        self.assertEqual(sorted(p.name for p in fscan.find(self.tmp, forms)), [f'f{k}' for k in range(7)])
        self.assertEqual(fscan.find(self.tmp, forms[7:]), [])

    def test_no_backup_no_snapshot(self):
        self.c.forget(self.rec(TEXT), 'hard')
        self.assertEqual(backup.run_owed(self.state), {'rotated': False, 'deleted': [], 'left': []})
        self.assertFalse((self.state / 'backups').exists())

    def test_the_trace_forget_queue_stores_hashes_not_text(self):
        rid = self.rec(TEXT)
        trace.connect(str(self.state), create=True).close()
        (self.state / 'memory.sqlite3.bak-old').write_bytes(b'old')
        with mock.patch.object(trace, 'hide_text', side_effect=sqlite3.OperationalError('trace lock is busy')):
            out = self.c.forget(rid, 'hard')['deleted']
        queue = trace.dir_of(str(self.state)) / 'forget-pending.jsonl'
        self.assertNotIn(N, queue.read_text())
        item = json.loads(queue.read_text().splitlines()[0])
        self.assertEqual(sorted(item), ['hashes', 'salt'])
        worker = backup.run_owed(self.state)
        self.assertFalse(worker['rotated'], 'a forget with a queued step is not verified: the old backups stay')
        self.assertEqual(len(list((self.state / backup.OWED).iterdir())), 2, 'and the marker stays')
        db = trace.connect(str(self.state), create=True)
        trace._apply_pending(db, str(self.state), self.tmp)
        self.assertEqual(db.execute('SELECT count(*) FROM hidden_text').fetchone()[0], len(item['hashes']))
        db.close()
        self.assertFalse(queue.exists())


class StateAudit(Base):
    """Fixes of the state audit of 26a076c (docs/state/2026-12-12-state-audit-forget.md): each test failed on that commit."""
    def setUp(self):
        super().setUp()
        (self.state / 'x.bak1').write_text('old backup')  # an older backup so rotate has work

    def test_a_scan_that_raises_after_the_commit_still_owes_the_rotation(self):
        """a worker rotated between the pre-commit marker and the commit, then the scan hit a lock: the only backup holds the text, a marker must be owed."""
        rid = self.rec(TEXT)
        real = core.keep_forgotten
        def keep_then_worker(state, listed):
            real(state, listed)
            backup.run_owed(state)  # marker exists, forgotten rows are not committed yet
        with mock.patch.object(core, 'keep_forgotten', keep_then_worker), \
                mock.patch.object(self.c, '_scan_derived', side_effect=sqlite3.OperationalError('database is locked')):
            with self.assertRaises(sqlite3.OperationalError):
                self.c.forget(rid, 'hard')
        owed = list((self.state / backup.OWED).iterdir())
        holds = [p for b in (self.state / 'backups').iterdir() for p in fscan.find(b, [TEXT])]
        self.assertTrue(owed or not holds, f'no marker owed, yet {len(holds)} file(s) of the only backup hold the forgotten text')

    def test_a_failed_rotation_removes_its_partial_snapshot(self):
        (self.state / 'zz-last.bin').write_bytes(b'y' * 10)
        self.c.forget(self.rec(TEXT), 'hard')
        real = shutil.copy2
        def bad(src, dst, *a, **k):
            real(src, dst, *a, **k)
            if Path(src).name == 'zz-last.bin':
                raise OSError(28, 'No space left on device')
        with mock.patch.object(shutil, 'copy2', bad):
            for _ in range(3):
                with self.assertRaises(OSError):
                    backup.run_owed(self.state)
        self.assertEqual(list((self.state / 'backups').iterdir()), [], 'a partial snapshot is left')

    def test_forget_does_not_lose_a_proposal_appended_during_the_rewrite(self):
        """the appender (relate, reflect) takes scrub_lock: its line waits for the rewrite and lands in the new file."""
        p = self.state / 'reflect-proposals.jsonl'
        p.write_text(json.dumps({'id': 'gone', 'text': 'a'}) + '\n')
        real, late = json.loads, []
        def append():
            with fscan.scrub_lock(self.state), p.open('a') as f:
                f.write(json.dumps({'id': 'new', 'text': 'late'}) + '\n')
        def loads(s, *a, **k):
            if not late:
                late.append(threading.Thread(target=append))
                late[0].start()
                time.sleep(0.3)  # an unlocked appender would have written into the old file by now
            return real(s, *a, **k)
        with mock.patch.object(fscan.json, 'loads', loads):
            self.assertEqual(fscan.scrub_proposals(self.state, {'rec:gone'}), 1)
        late[0].join(10)
        self.assertEqual([json.loads(x)['id'] for x in p.read_text().splitlines()], ['new'])

    def test_a_cache_save_after_a_forget_does_not_bring_the_record_back(self):
        self.rec(f'keep {N} alpha item for the cache one', session='s1')
        b = self.rec(f'secret {N}zz bravo item for the cache two')
        cs._live(str(self.state))
        cache = self.state / 'records-cache.json'
        self.assertIn('bravo', cache.read_text())
        old = cs._rec_cache_load(str(self.state))
        with self.c.store._connect() as db:
            present = {r[0] for r in db.execute('SELECT id FROM records')}
        self.c.forget(b, 'hard')
        self.assertNotIn('bravo', cache.read_text())
        cs._rec_cache_save(str(self.state), old, {'newid': ['h', 'fresh']}, present)  # the reader's stale view lands after
        self.assertNotIn('bravo', cache.read_text())
        self.assertIn('fresh', cache.read_text())

    def _drain_with_owed(self, name, queued):
        """-> the errors drain_queue recorded: a trace forget is queued, or another worker holds rotate.lock."""
        import fcntl
        (self.state / backup.OWED).mkdir()
        (self.state / backup.OWED / name).write_text('h')
        if queued:
            d = trace.dir_of(self.state)
            d.mkdir(parents=True, exist_ok=True)
            (d / 'forget-pending.jsonl').write_text('{}\n')
        rec = []
        with open(self.state / 'rotate.lock', 'a+') as held, mock.patch.object(hook, '_drain', lambda v, s: None), \
                mock.patch('memrove_v3_queue.record_error', lambda *a, **k: rec.append(a)):
            if not queued:
                fcntl.flock(held, fcntl.LOCK_EX)
            hook.drain_queue(self.vault, self.state)
        return rec

    def test_a_rotation_stopped_behind_a_queued_forget_is_recorded(self):
        self.assertTrue(self._drain_with_owed('1-a', queued=True))

    def test_a_running_rotation_is_recorded_only_when_the_debt_is_old(self):
        self.assertTrue(self._drain_with_owed('1-a', queued=False), 'a debt from 1970 behind a held lock is a stuck worker')

    def test_a_running_rotation_with_a_young_debt_stays_silent(self):
        self.assertFalse(self._drain_with_owed(f'{time.time_ns()}-a', queued=False))


if __name__ == '__main__':
    unittest.main()


class RotationBackoff(unittest.TestCase):
    """A snapshot that still holds forgotten keys is not copied again on every worker run: only after a new forget or LEFT_WAIT."""

    def test_a_left_snapshot_waits_for_a_new_forget(self):
        import json as _json
        import tempfile as _tf
        from unittest import mock as _m
        import memrove_v3_backup as b
        st = Path(_tf.mkdtemp())
        (st / b.OWED).mkdir()
        (st / b.OWED / "1-a").write_text("h")
        calls = []
        with _m.patch.object(b, "rotate", lambda s, texts=(): calls.append(1) or {"rotated": False, "deleted": [], "left": ["x"]}):
            b.run_owed(st)
            b.run_owed(st)
            self.assertEqual(len(calls), 1)
            (st / b.OWED / "2-b").write_text("h")
            b.run_owed(st)
            self.assertEqual(len(calls), 2)
        j = _json.loads((st / b.LEFT).read_text())
        j["at"] = 0
        (st / b.LEFT).write_text(_json.dumps(j))
        with _m.patch.object(b, "rotate", lambda s, texts=(): {"rotated": True, "deleted": [], "left": []}):
            self.assertTrue(b.run_owed(st)["rotated"])
        self.assertEqual(list((st / b.OWED).iterdir()), [])
        self.assertFalse((st / b.LEFT).exists())


class CacheSaveNeverWaits(unittest.TestCase):
    """The recall hook's cache save skips at once while a forget scrub holds scrub.lock: the hook path never blocks on forget."""

    def test_save_skips_while_a_scrub_holds_the_lock(self):
        import tempfile as _tf
        import time as _t
        import memrove_v3_chatsearch as cs
        import memrove_v3_forgetscan as fs
        st = Path(_tf.mkdtemp())
        (st / "chatlog").mkdir()
        with fs.scrub_lock(st) as held:
            self.assertTrue(held)
            t0 = _t.monotonic()
            cs._rec_cache_save(st, {}, {"r1": {"md5": "x"}}, set())
            self.assertLess(_t.monotonic() - t0, 0.5)
        self.assertFalse((st / "records-cache.json").exists())
