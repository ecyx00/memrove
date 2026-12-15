#!/usr/bin/env python3
"""Handoff card: a decision session gets a card, chit-chat none (no model call), the push stays inside its cap."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'template/.claude/scripts'))
sys.dont_write_bytecode = True
import memrove_v3_card as card  # noqa: E402
import memrove_v3_llm as llm  # noqa: E402
from memrove_v3_sync import SyncEngine  # noqa: E402

SID = 'abcdef123456789'


def transcript(path, turns):
    with open(path, 'w', encoding='utf-8') as f:
        for t in turns:
            f.write(json.dumps({'type': 'user', 'message': {'content': t}}, ensure_ascii=False) + '\n')
            f.write(json.dumps({'type': 'assistant', 'message': {'content': [{'type': 'text', 'text': 'ok'}]}}) + '\n')


class CardTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='v3-card-')
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.vault, self.state = self.dir / 'vault', self.dir / 'state'
        self.vault.mkdir()
        self.state.mkdir()
        self.engine = SyncEngine(self.vault, self.state)
        self.calls = []
        llm.RUNNER = self.runner
        self.addCleanup(setattr, llm, 'RUNNER', llm._claude)
        env = mock.patch.dict(os.environ)   # the runner is fake, so the no-LLM gate opens here; restored after the test
        env.start()
        self.addCleanup(env.stop)
        for k in ('MEMROVE_NO_LLM', 'MEMROVE_INVOKED_BY'):
            os.environ.pop(k, None)
        (self.state / 'llm-config.json').write_text('{"card_job": true}', encoding='utf-8')   # the Haiku card job is off by default (B2); the tests drive it

    def runner(self, system, payload, vault=None):
        self.calls.append(payload)
        return json.dumps({'did': ['Chose sqlite for the queue'], 'why': ['no server needed'], 'open': ['migration'], 'next': 'Write the migration.'}), 0.001, None

    def run_session(self, turns):
        tp = self.dir / 't.jsonl'
        transcript(tp, turns)
        ev = [{'event': 'SessionEnd', 'session': SID, 'transcript_path': str(tp), 'project': 'repo', 'day': '2026-10-18', 'at': 1}]
        return card.draft_all(self.engine, self.vault, self.state, ev)

    def records(self):
        with self.engine.store._connect() as db:
            return {json.loads(r[0])['id']: json.loads(r[0]) for r in db.execute('SELECT payload FROM records')}

    def test_decisions_order_by_recorded_at_else_valid_from(self):
        mk = lambda i, **kw: self.engine.note_create(f'notes/captured/{i}.md', f'text {i}', dict(id=i, kind='decision', project='repo', session=SID, status='active', why='w', **kw))
        mk('d-old', recorded_at='2026-11-01T10:00:00+00:00', valid_from='2026-11-01')
        mk('d-day', valid_from='2026-11-20')   # extracted record: no recorded_at, newer day
        mk('d-new', recorded_at='2026-11-25T10:00:00+00:00', valid_from='2026-11-25')
        text, ids = card.decisions(self.state, 'repo', SID, limit=3)
        self.assertEqual(ids, ['d-new', 'd-day', 'd-old'])
        self.assertIn('(why: w) | d-new', text)
        self.assertEqual(card.decisions(self.state, 'repo', 'other-session', limit=1)[1], ['d-new'])   # a session with none: the project's newest

    def test_decisions_rank_by_relevance_to_the_query_newest_tie_break_recency_when_empty(self):
        texts = ['kafka queue retention is 7 days', 'sqlite wal checkpoint runs nightly', 'oauth token refresh uses rotating keys', 'logging goes to stdout as json', 'cache ttl is five minutes']
        for n, t in enumerate(texts):
            self.engine.note_create(f'notes/captured/d{n}.md', t, dict(id=f'd-{n}', kind='decision', project='repo', session='other', status='active', recorded_at=f'2026-11-0{n + 1}T10:00:00+00:00'))
        ids = lambda **kw: card.decisions(self.state, 'repo', SID, limit=2, **kw)[1]
        self.assertIn('d-0', ids(words='what was decided about the kafka queue retention'))   # the oldest record, by relevance
        self.assertEqual(ids(words='what was decided about the kafka queue retention', relevance=False), ['d-4', 'd-3'])   # recency arm
        self.assertEqual(ids(words=''), ['d-4', 'd-3'])   # empty query: recency
        self.assertEqual(ids(words='kafka queue retention', as_of='2026-11-01T09:00:00+00:00'), [])   # nothing existed yet

    def test_decision_session_gets_a_card_rewritten_in_place(self):
        self.engine.note_create('notes/captured/d-1.md', 'sqlite kullanalim', dict(id='d-1', kind='decision', project='repo', session=SID, status='active'))
        self.run_session(['merhaba', 'karar verdim, kuyruk için sqlite kullanalım', 'tamam devam'])
        c = self.records()['c-abcdef123456']
        self.assertEqual((c['kind'], c['did'], c['project']), ('card', ['Chose sqlite for the queue'], 'repo'))
        with self.engine.store._connect() as db:
            self.assertIn(('c-abcdef123456', 'd-1', 'cites'), db.execute('SELECT src,dst,rel FROM links').fetchall())
        self.run_session(['merhaba', 'karar verdim, kuyruk için sqlite kullanalım', 'tamam devam', 'bir de test ekle'])   # grown transcript: same id, no second card
        self.assertEqual([i for i in self.records() if i.startswith('c-')], ['c-abcdef123456'])
        self.assertEqual(self.records()['c-abcdef123456']['revision'], 2)
        self.assertIn('- next: Write the migration.', card.block(self.state, 'repo'))

    def test_haiku_card_job_is_off_by_default_the_agents_card_still_works(self):
        (self.state / 'llm-config.json').unlink()
        self.assertEqual(self.run_session(['merhaba', 'karar verdim, kuyruk için sqlite kullanalım', 'tamam devam']), {'drafted': 0, 'off': True})
        self.assertEqual((self.calls, [i for i in self.records() if i.startswith('c-')]), ([], []))
        mine = {'project': 'repo', 'session': SID, 'origin': 'agent', 'origin_type': 'agent_inference', 'valid_from': '2026-10-18',
                'did': ['agent wrote this'], 'why': [], 'open': [], 'next': 'x'}
        card.upsert(self.engine, 'c-abcdef123456', mine)   # what `memrove card` does
        self.assertIn('agent wrote this', card.block(self.state, 'repo'))

    def test_agent_written_card_is_not_overwritten_by_the_fallback(self):
        mine = {'project': 'repo', 'session': SID, 'origin': 'agent', 'origin_type': 'agent_inference', 'valid_from': '2026-10-18',
                'did': ['agent wrote this'], 'why': [], 'open': [], 'next': 'x'}
        card.upsert(self.engine, 'c-abcdef123456', mine)
        self.run_session(['merhaba', 'karar verdim, kuyruk için sqlite kullanalım', 'tamam devam'])
        self.assertEqual((self.calls, self.records()['c-abcdef123456']['did']), ([], ['agent wrote this']))

    def test_chit_chat_gets_no_card_and_no_call(self):
        self.run_session(['merhaba', 'nasılsın', 'saat kaç'])
        self.assertEqual((self.calls, [i for i in self.records() if i.startswith('c-')]), ([], []))

    def test_push_is_capped_with_truncation_line(self):
        meta = {'project': 'repo', 'session': SID, 'origin': 'llm', 'origin_type': 'agent_inference', 'valid_from': '2026-10-18',
                'did': ['did %d ' % i + 'x' * 150 for i in range(4)], 'why': ['y' * 150] * 3, 'open': ['z' * 150] * 3, 'next': 'n' * 150}
        card.upsert(self.engine, 'c-abcdef123456', meta)
        out = card.block(self.state, 'repo')
        self.assertLessEqual(len(out.encode()), card.CAP)
        self.assertEqual(out.splitlines()[-1], 'truncated, open c-abcdef123456')
        self.assertEqual(card.block(self.state, 'other'), '')

    def test_push_serves_only_active_and_review_required(self):   # diff-review-4 I1: a deny-list let untrusted, merged, needs_attention and status-less records into every session start
        served = {'active', 'review_required'}
        for n, status in enumerate(['active', 'review_required', 'untrusted', 'merged', 'needs_attention', '', None]):
            project = f'p{n}'
            card.upsert(self.engine, f'c-{n:012x}', {'project': project, 'session': SID, 'origin': 'llm', 'origin_type': 'agent_inference', 'valid_from': '2026-10-18',
                                                     'did': [f'did {n}'], 'why': [], 'open': [], 'next': 'x'})
            self.engine.note_create(f'notes/captured/d{n}.md', f'decision {n}', dict(id=f'd-{n}', kind='decision', project=project, session='other', status='active', why='w'))
            with self.engine.store._connect() as db:
                for rid in (f'c-{n:012x}', f'd-{n}'):
                    db.execute("UPDATE records SET payload=json_remove(payload,'$.status') WHERE id=?", (rid,)) if status is None else \
                        db.execute("UPDATE records SET payload=json_set(payload,'$.status',?) WHERE id=?", (status, rid))
            with self.subTest(status=status):
                shown = status in served
                self.assertEqual(f'did {n}' in card.block(self.state, project), shown)
                self.assertEqual(card.decisions(self.state, project, SID, relevance=False)[1], [f'd-{n}'] if shown else [])


if __name__ == '__main__':
    unittest.main()
