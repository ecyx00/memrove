#!/usr/bin/env python3
"""Subject cards: an item with no verbatim evidence is dropped, the card decides the tier (core windows, folded, uncarded), nodes merge only by exact folded alias,
and a new session / a new import get cards."""
import array
import io
import os
import json
import math
from contextlib import redirect_stdout
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
import unittest.mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'template/.claude/scripts'))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.dont_write_bytecode = True
import memrove_v3_chatlog as chatlog
import memrove_v3_chatsearch as cs
import memrove_v3_imports as imports
import memrove_v3_llm as llm
import memrove_v3_queue as queue
import memrove_v3_subcard as sc
import memrove_v3_subject as subject
import importlib.util
_spec = importlib.util.spec_from_file_location('memrove_v3_scripts_cli', ROOT / 'scripts' / 'memrove_v3.py')   # by path: other tests put another memrove_v3 on sys.path first
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)

WORDS = ('trading', 'sleep', 'garden')   # the fake model names the first of these that a window holds, as core; `garden` as a mention when it is not the core


class FakeEmbedder:
    name = 'fake'

    def embed(self, texts):
        return [array.array('f', [1.0, 0.0]) for _ in texts]
    embed_query = embed


class SubcardTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='v3-subcard-')
        self.addCleanup(tmp.cleanup)
        self.state, self.vault = Path(tmp.name) / 'state', Path(tmp.name) / 'vault'
        self.vault.mkdir()
        self.calls = []
        for k in ('MEMROVE_NO_LLM', 'MEMROVE_INVOKED_BY'):   # other test modules set these at import; the fake runner needs the gate open
            if k in os.environ:
                self.addCleanup(os.environ.__setitem__, k, os.environ.pop(k))
        llm.RUNNER = self.runner
        self.addCleanup(setattr, llm, 'RUNNER', llm._claude)

    def runner(self, system, payload, vault=None):
        self.calls.append(payload)
        out = []
        for n, text in re.findall(r'\[W(\d+)\]\n(.*?)(?=\n\n\[W|\Z)', payload, re.S):
            first = text.split('\n')[1][2:]
            hit = next((w for w in WORDS if w in text), None)
            core = [{'name': hit, 'area': 'life', 'aliases': [hit + 's'], 'evidence': first}] if hit else []
            core += [{'name': 'invented', 'area': '', 'aliases': [], 'evidence': 'a sentence the owner never wrote'}]
            out.append({'w': int(n), 'core': core, 'mentions': []})
        return json.dumps({'windows': out}), 0.001, None

    def _import(self, session, texts, src='chatgpt', at=0):
        db = imports._db(self.state)
        for j, text in enumerate(texts):
            db.execute('INSERT INTO x(id, src, session, project, date, kind, text) VALUES (?,?,?,?,?,?,?)', (f'x-{session}{j + at}', src, session, '', f'2026-01-{j + at + 1:02d}T10:00:00', 'user', text))
            db.execute('INSERT INTO xfts(rowid, folded) VALUES (last_insert_rowid(), ?)', (cs.index_text(text),))
        db.commit()
        db.close()

    def _rows(self, q):
        db = sc._db(self.state)
        try:
            return db.execute(q).fetchall()
        finally:
            db.close()

    def test_check_drops_items_without_verbatim_evidence_and_caps(self):
        text = 'USER MESSAGES:\n- I trade options on Fridays and sleep badly\n- the garden needs water'
        core = [{'name': f'n{i}', 'area': 'a', 'aliases': [], 'evidence': 'the garden needs water'} for i in range(7)]
        core[1]['evidence'] = 'the garden needs rain'   # not in the window
        rows, dropped = sc.check({'core': core, 'mentions': [{'name': 'sleep', 'area': '', 'aliases': ['uyku'], 'evidence': 'I TRADE options on fridays'}]}, text)
        self.assertEqual((len(rows), dropped), (5, 1))   # 7 asked, the first 5 looked at, one of them without evidence
        self.assertEqual([r[0] for r in rows], ['core'] * 4 + ['mention'])   # the case-folded span of the mention is verbatim

    def test_cards_decide_the_tier_and_uncarded_sessions_are_counted(self):
        self._import('t1', ['trading plan notes for the week', 'trading again today'] )
        self._import('t2', ['a long talk about the garden and the trading idea in passing'])   # one window: `trading` is named first -> core in the fake
        self._import('s1', ['sleep notes only', 'more sleep notes'])
        subject.build(self.state, FakeEmbedder(), tree=False)
        self.assertEqual(sc.build(self.state, self.vault, {'left': 10, 'calls': 0, 'cost': 0.0}, 1, keys={'chatgpt:t1', 'chatgpt:t2', 'chatgpt:s1'})['carded'], 3)
        ev = subject.evidence(self.state, 'trading', FakeEmbedder())
        t = sc.tier(self.state, 'trading', ev)
        self.assertEqual({(k, w) for k, w, _ in t['strong']}, {('chatgpt:t1', 1), ('chatgpt:t2', 1)})   # s1 is a candidate? no: it holds no query word; it never lists
        self._import('u1', ['trading in a session nobody carded yet'])   # a candidate with no card
        subject.build(self.state, FakeEmbedder(), tree=False)
        t = sc.tier(self.state, 'trading', subject.evidence(self.state, 'trading', FakeEmbedder()))
        self.assertEqual((t['uncarded'], len(t['strong'])), (1, 2))

    def test_weight_is_the_number_of_core_windows(self):
        big = ['trading ' + 'x' * 500 for _ in range(30)]   # 30 x 500 chars: several windows of 10,900 characters, all about trading
        self._import('w1', big)
        self._import('w2', ['trading once'])
        subject.build(self.state, FakeEmbedder(), tree=False)
        sc.build(self.state, self.vault, {'left': 50, 'calls': 0, 'cost': 0.0}, 1)
        t = sc.tier(self.state, 'trading', subject.evidence(self.state, 'trading', FakeEmbedder()))
        self.assertEqual([(k, w) for k, w, _ in t['strong']], [('chatgpt:w1', 2), ('chatgpt:w2', 1)])

    def test_query_keys_follow_the_entity_fold_and_suffix_tail(self):
        keys = {'trade', 'options trading', 'ai'}
        self.assertEqual(sc.query_keys('tradeler hakkinda ne konustuk, trade ile ilgili', keys), {'trade'})
        self.assertEqual(sc.query_keys('Options Trading', keys), {'options trading', 'trade'})   # trade, trader and trading share a stem
        self.assertEqual(sc.query_keys('trading', keys), {'options trading', 'trade'})   # a short query meets the longer name that holds it, and the inflected one
        self.assertEqual(sc.query_keys('trade', keys), {'options trading', 'trade'})
        self.assertEqual(sc.query_keys('what did we say about trader bots yesterday', keys), {'trade'})   # tail `r` on a key of 5+ letters

    def test_nodes_merge_only_by_exact_folded_alias(self):
        db = sc._db(self.state)
        for s, name, al in (('a:1', 'Trading', ['trade']), ('a:2', 'trade', ['trading']), ('a:3', 'Trade bot', ['trader', 'trade']), ('a:4', 'Alım satım', [])):
            db.execute("INSERT INTO subj VALUES (?,0,'core',?,'',?,'e')", (s, name, json.dumps(al)))
        db.commit()
        db.close()
        nd = sc.nodes(self.state)
        self.assertEqual(nd['of']['trading'], nd['of']['trade'])   # each lists the other
        self.assertNotEqual(nd['of']['trade bot'], nd['of']['trade'])   # a one-way alias (`trade` under `Trade bot`) does not chain
        db = sc._db(self.state)
        db.execute("INSERT INTO merge VALUES ('alim satim', 'trade', 1)")   # a Haiku-confirmed pair
        db.commit()
        db.close()
        nd = sc.nodes(self.state)
        self.assertEqual(nd['of']['alim satim'], nd['of']['trade'])
        self.assertEqual(sc.node_stats(self.state)['haiku_confirmed_merges'], 1)

    def test_a_new_claude_session_and_a_new_import_get_cards(self):
        sid = '0a1b2c3d-0000-4000-8000-000000000009'
        chatlog.append(self.state, [{'kind': 'user', 'text': 'my sleep is bad again this week', 'date': '2026-11-20T10:00:00', 'src': 'claude', 'k': 'c:u1', 'sid': sid}])
        out = llm.run_jobs(types.SimpleNamespace(), self.vault, self.state, [{'event': 'SessionEnd', 'session': sid, 'at': 1}])   # the worker's own entry
        self.assertEqual(out['subcards']['carded'], 1)
        self.assertEqual(self._rows("SELECT session, role, name FROM subj"), [(f'claude:{sid}', 'core', 'sleep')])
        self._import('n1', ['the garden needs work', 'garden again'])
        buf = io.StringIO()
        args = types.SimpleNamespace(home=str(self.vault), source=None, full=False, dry_run=False, extract=False, max_cost=0)
        self._import('old', ['trading from long ago'])   # in the store, not part of this import
        ctx = types.SimpleNamespace(state=self.state, vault=self.vault)
        with unittest.mock.patch.object(imports, 'run', lambda st, home, src, full, dry, touched: touched.add('chatgpt:n1') or {}), redirect_stdout(buf):
            cli.cmd_import_chats(args, ctx)
        self.assertEqual(json.loads(buf.getvalue())['cards']['carded'], 1)   # the imported session only: `old` is not carded and no call is spent on it
        self.assertEqual(self._rows("SELECT count(*) FROM win WHERE session = 'chatgpt:old'"), [(0,)])
        self.assertIn(('chatgpt:n1', 'garden'), self._rows("SELECT session, name FROM subj"))
        self.assertEqual(sc.build(self.state, self.vault, {'left': 5, 'calls': 0, 'cost': 0.0})['todo'], 1)   # nothing is carded twice: only `old` is left

    def _carded(self, keys=None, budget=None, **kw):
        return sc.build(self.state, self.vault, budget or {'left': 50, 'calls': 0, 'cost': 0.0}, 1, keys=keys, log=lambda m: None, **kw)

    def test_a_forgotten_message_leaves_no_card_behind(self):
        self._import('f1', ['trading ' + 'x' * 500 for _ in range(30)])   # two windows
        self._import('f2', ['garden notes one'])
        subject.build(self.state, FakeEmbedder(), tree=False)
        self.assertEqual(self._carded()['carded'], 3)
        chatlog.hide(self.state, imports=[f'x-f1{j}' for j in range(15, 30)] + ['x-f20'])   # the forget path prunes at once
        self.assertEqual(self._rows("SELECT session, idx FROM win ORDER BY 1, 2"), [])   # f1's first window lost messages: its old card goes too, f2 is gone
        self.assertEqual(self._rows("SELECT session FROM subj"), [])

    def test_forgetting_a_message_inside_a_window_that_still_exists_removes_its_card(self):
        self._import('f1', ['trading secretone ' + 'x' * 500] + ['trading ' + 'x' * 500 for _ in range(29)])   # two windows; the first starts with the secret
        subject.build(self.state, FakeEmbedder(), tree=False)
        self._carded()
        self.assertIn('secretone', self._rows("SELECT evidence FROM subj WHERE idx = 0")[0][0])
        chatlog.hide(self.state, imports=['x-f10'])   # window 0 shrinks, it does not vanish
        self.assertEqual(self._rows("SELECT evidence FROM subj WHERE evidence LIKE '%secretone%'"), [])
        self.assertEqual(self._rows("SELECT count(*) FROM win WHERE idx = 0"), [(0,)])   # rebuilt by the next build, not left on stale text
        self.assertEqual(self._carded()['carded'], 2)   # the cut moved: both windows are made again

    def test_a_prune_error_on_the_forget_path_is_raised(self):
        self._import('f1', ['trading plan'])
        subject.build(self.state, FakeEmbedder(), tree=False)
        self._carded()
        (self.state / 'chatlog' / 'cards.db').write_bytes(b'not a database' * 100)
        with self.assertRaises(Exception):
            chatlog.hide(self.state, imports=['x-f10'])
        self.assertIn('x-f10', chatlog.hidden(self.state, 'imports'))   # the hide itself is on disk first

    def test_merge_proposals_without_nodes_return_zero_pairs(self):
        self.assertEqual(sc.propose_merges(self.state, self.vault, {'left': 5, 'calls': 0, 'cost': 0.0}, FakeEmbedder()), {'pairs': 0, 'asked': 0, 'confirmed': 0})

    def test_an_outage_is_not_a_verdict_but_unparsable_answers_are(self):
        self._import('o1', ['trading plan'])
        subject.build(self.state, FakeEmbedder(), tree=False)
        llm.RUNNER = lambda *a: (None, 0.0, 'cli-down')
        for _ in range(sc.TRIES + 1):
            self.assertEqual(self._carded()['failed'], 1)
        self.assertEqual(self._rows("SELECT count(*) FROM fail"), [(0,)])
        llm.RUNNER = lambda *a: ('no json here', 0.0, None)
        for _ in range(sc.TRIES):
            self._carded()
        self.assertEqual(self._carded()['todo'], 0)   # three unparsable answers on the same input: it waits for a changed input
        self.assertEqual(self._rows("SELECT n FROM fail"), [(sc.TRIES,)])
        self._import('o2', ['garden notes'])   # a refusal of the model (Haiku's content policy) repeats on the same text: it counts like an unparsable answer
        llm.RUNNER = lambda *a: (None, 0.0, "claude-exit-1: API Error: Haiku 5.5 can't help with this.")
        for _ in range(sc.TRIES):
            self._carded(keys={'chatgpt:o2'})
        self.assertEqual(self._carded(keys={'chatgpt:o2'})['todo'], 0)
        llm.RUNNER = self.runner

    def test_a_run_with_its_own_budget_is_counted_and_takes_the_lock(self):
        self._import('b1', ['trading plan'])
        subject.build(self.state, FakeEmbedder(), tree=False)
        self.assertEqual(self._carded()['calls'], 1)
        usage = json.loads((self.state / 'llm-usage.json').read_text())
        self.assertEqual((usage['calls'], usage['by_job']['subcard']), (1, 1))
        held = llm._locked(self.state)   # the run released its lock; now a worker is running
        self.assertTrue(held)
        self._import('b2', ['garden notes'])
        out = self._carded()
        self.assertEqual((out['stopped'], out['calls'], len(self.calls)), ('worker-running', 0, 1))
        self.assertIsNone(llm._locked(self.state))   # not ours: the run left it held
        held.release()

    def test_the_subject_cards_have_a_share_of_the_daily_cap(self):
        self.state.mkdir(parents=True)
        (self.state / 'llm-config.json').write_text(json.dumps({'daily_cap': 20}))
        share = -(-20 * 15 // 100)
        usage = {'day': 'x', 'calls': share, 'by_job': {'subcard': share}}
        self.assertFalse(queue.allowed(self.state, 'subcard', usage))
        self.assertTrue(queue.allowed(self.state, 'card', usage))   # the jobs after it still run

    def test_a_changed_window_loses_its_old_card_even_when_the_new_call_fails(self):
        self._import('c1', ['trading plan'])
        subject.build(self.state, FakeEmbedder(), tree=False)
        self._carded()
        self.assertEqual(len(self._rows("SELECT * FROM subj WHERE session = 'chatgpt:c1'")), 1)
        self._import('c1', ['a later message about the garden'], at=1)
        subject.build(self.state, FakeEmbedder(), tree=False)
        llm.RUNNER = lambda *a: (None, 0.0, 'cli-down')
        self._carded()
        self.assertEqual(self._rows("SELECT * FROM subj"), [])
        self.assertEqual(self._rows("SELECT * FROM win"), [])

    def test_a_new_prompt_cards_the_windows_again(self):
        self._import('v1', ['trading plan'])
        subject.build(self.state, FakeEmbedder(), tree=False)
        self.assertEqual(self._carded()['carded'], 1)
        self.assertEqual(self._carded()['todo'], 0)
        old = sc.SYSTEM
        sc.SYSTEM = old + ' Also be brief.'
        self.addCleanup(setattr, sc, 'SYSTEM', old)
        self.assertEqual(self._carded()['carded'], 1)

    def test_readers_never_create_the_card_file(self):
        sc.nodes(self.state), sc.node_stats(self.state), sc.available(self.state), sc._load(self.state)
        self.assertFalse((self.state / 'chatlog' / 'cards.db').exists())


if __name__ == '__main__':
    unittest.main()
