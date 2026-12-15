#!/usr/bin/env python3
"""Review = regenerate the derived rows whose input hash changed (cognitive-OS phase 1, step 4).
Per store: change an input (content edit or close) -> the derived row is marked stale, its readers do not serve it, and the store's job regenerates it on the next run.
A row with no stored inputs is `unknown`, never marked. Temp dirs and stub model runners only."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'template/.claude/scripts'), str(ROOT / 'tests')]
sys.dont_write_bytecode = True
os.environ['MEMROVE_MODELD_SOCK'] = '/nonexistent/modeld.sock'
import memrove_v3_card as card  # noqa: E402
import memrove_v3_chatlog as chatlog  # noqa: E402
import memrove_v3_docs as docs  # noqa: E402
import memrove_v3_embed as emb  # noqa: E402
import memrove_v3_entities as ent  # noqa: E402
import memrove_v3_forgetscan as fscan  # noqa: E402
import memrove_v3_graph as graph  # noqa: E402
import memrove_v3_ideacards as ic  # noqa: E402
import memrove_v3_llm as llm  # noqa: E402
import memrove_v3_queue as queue  # noqa: E402
import memrove_v3_wiki as wiki  # noqa: E402
from memrove_v3_sync import SyncEngine  # noqa: E402
from v3_forget_provenance_test import Base, DAY, SID, runner_for  # noqa: E402


class Stale(Base):
    def scan(self):
        import memrove_v3_stale as stale  # imported here so a checkout without the module fails each test at the scan, not at collection
        rep = stale.find(self.state, self.vault)
        stale.mark(rep, self.c.sync, self.state, self.vault)
        return rep

    def ids(self, rep, store, which='stale'):
        return rep[store][which]


class Cards(Stale):
    """The handoff card rests on its session's owner text."""

    def setUp(self):
        super().setUp()
        self.tp = self.tmp / 't.jsonl'
        self.say(['merhaba', 'karar verdim, sqlite kullanalim', 'tamam'])
        self.ev = [{'event': 'SessionEnd', 'session': SID, 'transcript_path': str(self.tp), 'project': 'repo', 'day': DAY, 'at': 1}]
        self.calls, self.answer = [], 'Chose sqlite'

        def run(system, payload, vault=None, model=None):
            self.calls.append(payload)
            return json.dumps({'did': [self.answer], 'why': [], 'open': [], 'next': 'go'}), 0.0, None
        llm.RUNNER = run
        self.assertEqual(card.draft_all(self.c.sync, self.vault, self.state, self.ev), {'drafted': 1})
        queue.register(self.state, self.ev)

    def say(self, users):
        self.tp.write_text(''.join(json.dumps({'type': 'user', 'message': {'content': u}}) + '\n' for u in users), encoding='utf-8')

    def test_a_changed_session_marks_the_card_stale_hides_it_and_the_draft_job_rebuilds_it(self):
        self.assertIn('Chose sqlite', card.block(self.state, 'repo'))
        self.assertEqual(self.ids(self.scan(), 'cards'), [])  # unchanged: fresh
        self.say(['merhaba', 'karar verdim, sqlite yerine postgres kullanalim', 'tamam'])
        rep = self.scan()
        self.assertEqual(self.ids(rep, 'cards'), [card._cid(SID)])
        self.assertEqual(self.payload(card._cid(SID))['status'], 'stale')
        self.assertEqual(card.block(self.state, 'repo'), '')  # not served while stale
        self.answer, n = 'Chose postgres', len(self.calls)
        self.assertEqual(card.draft_all(self.c.sync, self.vault, self.state, []), {'drafted': 1})  # no new event: the stale card itself queues the draft
        self.assertEqual(len(self.calls), n + 1)
        self.assertEqual(self.payload(card._cid(SID))['status'], 'active')
        self.assertIn('Chose postgres', card.block(self.state, 'repo'))
        self.assertEqual(self.ids(self.scan(), 'cards'), [])

    def test_a_stale_card_the_model_skips_is_not_asked_again(self):
        self.say(['merhaba', 'karar verdim, postgres'])
        self.assertEqual(self.ids(self.scan(), 'cards'), [card._cid(SID)])
        llm.RUNNER = lambda system, payload, vault=None, model=None: (self.calls.append(payload), json.dumps({'skip': True}), 0.0, None)[1:]
        n = len(self.calls)
        self.assertEqual(card.draft_all(self.c.sync, self.vault, self.state, []), {'drafted': 0})
        self.assertEqual(len(self.calls), n + 1)
        self.assertEqual(card.draft_all(self.c.sync, self.vault, self.state, []), {'drafted': 0})
        self.assertEqual(len(self.calls), n + 1)  # the judged size is remembered
        self.assertEqual(self.payload(card._cid(SID))['status'], 'stale')
        self.assertEqual(card.block(self.state, 'repo'), '')

    def test_a_model_that_is_down_leaves_the_card_stale_and_asks_again_next_run(self):
        self.say(['merhaba', 'karar verdim, postgres'])
        self.scan()
        llm.RUNNER = lambda *a, **k: (None, 0.0, 'network down')
        self.assertEqual(card.draft_all(self.c.sync, self.vault, self.state, []), {'drafted': 0})
        self.assertEqual(self.payload(card._cid(SID))['status'], 'stale')
        llm.RUNNER = lambda *a, **k: (json.dumps({'did': ['Chose postgres'], 'why': [], 'open': [], 'next': 'go'}), 0.0, None)
        self.assertEqual(card.draft_all(self.c.sync, self.vault, self.state, []), {'drafted': 1})

    def test_a_stale_card_whose_model_call_keeps_failing_is_asked_at_most_max_tries_times(self):
        self.say(['merhaba', 'karar verdim, postgres'])
        self.scan()
        llm.RUNNER = lambda *a, **k: (self.calls.append(1), None, 0.0, 'boom')[1:]
        n = len(self.calls)
        for _ in range(card.MAX_TRIES + 3):
            card.draft_all(self.c.sync, self.vault, self.state, [])
        self.assertEqual(len(self.calls) - n, card.MAX_TRIES)

    def test_a_late_mark_does_not_hide_a_handoff_card_redrafted_since_find_read_it(self):
        import memrove_v3_stale as stale
        self.say(['merhaba', 'karar verdim, sqlite yerine postgres kullanalim', 'tamam'])
        rep = stale.find(self.state, self.vault)
        self.assertEqual(rep['cards']['stale'], [card._cid(SID)])
        self.answer = 'Chose postgres'
        self.assertEqual(card.draft_all(self.c.sync, self.vault, self.state, self.ev), {'drafted': 1})
        n = len(self.calls)
        self.assertEqual(stale.mark(rep, self.c.sync, self.state, self.vault)['cards'], 0)
        self.assertEqual(self.payload(card._cid(SID))['status'], 'active')
        card.draft_all(self.c.sync, self.vault, self.state, [])
        self.assertEqual(len(self.calls), n)


class Merges(Stale):
    """A reflect merge rests on the records it replaced."""

    def setUp(self):
        super().setUp()
        self.msg('deploy secretproject on fridays only')
        self.a = self.rec('deploy secretproject on fridays only')
        self.b = self.rec('secretproject deploys happen only on fridays')
        # a merge made before B1 (reflect no longer merges): the stale machinery still has to handle the ones that exist
        self.m = self.old_merge(self.a, self.b, 'secretproject deploys only on fridays')

    def served(self, text='deploys only on fridays'):
        return any(self.m in json.dumps(h) or text in json.dumps(h) for h in self.c.recall('secretproject deploys fridays', k=5))

    def test_a_merge_whose_predecessor_text_changed_is_stale_hidden_and_reflect_does_not_rebuild_it(self):
        self.assertTrue(self.served())
        self.assertEqual(self.ids(self.scan(), 'merges'), [], 'the predecessors closed by the merge itself are not a reason')
        self.c._patch(self.b, 'test', text='secretproject deploys on fridays and tuesdays')
        self.assertEqual(self.ids(self.scan(), 'merges'), [self.m])
        self.assertEqual(self.payload(self.m)['status'], 'stale')
        self.assertFalse(self.served())
        out = self.reflect({'duplicates': [{'ids': [self.a, self.b], 'text': 'secretproject deploys on fridays and tuesdays'}]})
        self.assertEqual((out['regenerated']['regenerated'], out['regenerated']['kept']), ([], [self.m]))   # B1: a rebuild would close the predecessors again
        self.assertEqual(self.payload(self.m)['status'], 'stale')
        self.assertTrue(self.served('fridays and tuesdays'))   # the predecessor is served again instead

    def test_a_predecessor_retired_afterwards_makes_the_merge_stale(self):
        self.c._patch(self.a, 'test', status='retired')
        rep = self.scan()
        self.assertEqual(self.ids(rep, 'merges'), [self.m])
        self.assertIn(f'closed:rec:{self.a}', rep['merges']['why'][self.m])

    def test_a_merge_the_model_will_not_repeat_stays_stale(self):
        self.c._patch(self.b, 'test', text='secretproject never deploys')
        self.scan()
        out = self.reflect({'duplicates': []})
        self.assertEqual(out['regenerated']['kept'], [self.m])
        self.assertEqual(self.payload(self.m)['status'], 'stale')

    def test_a_predecessor_retired_afterwards_leaves_the_other_one_served_and_the_reason_on_the_merge(self):
        self.c._patch(self.a, 'test', status='retired')
        self.scan()
        self.assertEqual(self.reflect({'duplicates': []})['regenerated']['kept'], [self.m])
        self.assertIsNone(self.payload(self.b).get('valid_to'))
        self.assertEqual(self.payload(self.b)['status'], 'active')
        self.assertTrue(any('fridays' in json.dumps(h) for h in self.c.recall('secretproject deploys fridays', k=10) if h.get('arm') != 'chat'))
        self.assertEqual(self.payload(self.m)['stale_why'], [f'closed:rec:{self.a}'])
        self.assertTrue(self.payload(self.a).get('valid_to'))  # the retired one stays closed
        self.assertNotIn('valid_to', (self.vault / self.payload(self.b)['source']).read_text())  # the file's close lines went with the store's
        self.c.sync.sync()
        self.assertIsNone(self.payload(self.b).get('valid_to'))

    def test_a_stale_merge_gives_its_predecessors_back_and_reflect_never_closes_them_again(self):
        self.c._patch(self.b, 'test', text='secretproject deploys on fridays and tuesdays')
        self.scan()
        self.assertFalse(self.served())
        self.assertEqual([self.payload(i).get('valid_to') for i in (self.a, self.b)], [None, None])
        self.c.sync.sync()  # a sync does not close them again under a stale merge
        self.assertEqual([self.payload(i).get('valid_to') for i in (self.a, self.b)], [None, None])
        out = self.reflect({'duplicates': [{'ids': [self.a, self.b], 'text': 'secretproject deploys on fridays and tuesdays'}]})
        self.assertEqual(out['regenerated']['regenerated'], [])
        self.assertEqual([self.payload(i).get('valid_to') for i in (self.a, self.b)], [None, None])
        self.assertEqual(self.payload(self.m)['status'], 'stale')

    def _give_back_interrupted(self, after_file_write):
        """give_back with `after_file_write` run right after the predecessor's file is written (a crash, or another process's sync): B must end open."""
        eng, orig = self.c.sync, self.c.sync.fields_to_file

        def hooked(rec, keys, drop=()):
            orig(rec, keys, drop)
            if drop and rec.get('id') == self.b:
                after_file_write()
        eng.fields_to_file = hooked
        self.c._patch(self.b, 'test', text='secretproject deploys on fridays and tuesdays')
        try:
            self.scan()
        except KeyboardInterrupt:
            pass
        eng.fields_to_file = orig
        self.c.sync.sync()
        self.scan()
        self.reflect({'duplicates': []})  # the model refuses: M stays stale, give_back runs again
        self.assertEqual(self.payload(self.m)['status'], 'stale')
        self.assertIsNone(self.payload(self.b).get('valid_to'))
        self.assertEqual(self.payload(self.b)['status'], 'active')
        self.assertNotIn('valid_to', (self.vault / self.payload(self.b)['source']).read_text())

    def test_a_crash_after_give_backs_file_write_does_not_leave_the_predecessor_closed(self):
        def die():
            raise KeyboardInterrupt('killed after the file write')
        self._give_back_interrupted(die)

    def test_a_sync_after_give_backs_file_write_does_not_leave_the_predecessor_closed(self):
        self._give_back_interrupted(self.c.sync.sync)

    def test_a_pair_whose_stale_merge_is_kept_is_not_merged_again(self):
        self.c._patch(self.b, 'test', text='secretproject deploys on fridays and tuesdays')
        self.scan()
        text = 'secretproject deploys on fridays and tuesdays'
        llm.RUNNER = lambda system, payload, vault=None, model=None: (json.dumps({'duplicates': [{'ids': [self.a, self.b], 'text': text}]}), 0.0, None)
        for _ in range(2):   # two nights: the pair is proposed, never merged; nothing closes
            r = self.c.reflect(kind='dream', day=DAY)
            self.assertEqual((r['merged'], r['closed'], r['regenerated']['regenerated']), ([], [], []))
        self.assertEqual([self.payload(i).get('valid_to') for i in (self.a, self.b)], [None, None])
        with self.c.store._connect() as db:
            live = [i for i, p in db.execute('SELECT id, payload FROM records') if (json.loads(p).get('reflect') or {}).get('verdict') == 'merged'
                    and json.loads(p)['status'] == 'active' and not json.loads(p).get('valid_to')]
        self.assertEqual(live, [])


class IdeaCards(Stale):
    def setUp(self):
        super().setUp()
        self.mid = self.msg('we should keep zeta vectors local')
        llm.RUNNER = runner_for(ic=lambda p: [{'i': json.loads(l)['i'], 'card': 'keep zeta vectors local', 'project': '', 'topics': ['zeta']} for l in p.splitlines()])
        self.assertEqual(ic.build(str(self.state), str(self.vault), max_calls=3)['cards'], 1)

    def edit(self, text):
        f = chatlog._files(chatlog.root(self.state))[0]
        rows = [json.loads(l) for l in f.read_text(encoding='utf-8').splitlines()]
        for r in rows:
            if r['i'] == self.mid:
                r['text'] = text
        f.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')

    def test_a_changed_message_marks_the_card_stale_hides_it_and_build_recards_it(self):
        s = str(self.state)
        self.assertEqual(self.ids(self.scan(), 'ideacards'), [])
        self.assertTrue(ic.get_cards(s, [self.mid]) and ic.search_cards(s, 'zeta vectors'))
        self.edit('we should keep omega vectors in the cloud')
        self.assertEqual(self.ids(self.scan(), 'ideacards'), [self.mid])
        self.assertEqual(ic.get_cards(s, [self.mid]), {})
        self.assertEqual(ic.search_cards(s, 'zeta vectors'), [])
        with ic.connect(s) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM cards WHERE id=?', (self.mid,)).fetchone()[0], 1)  # marked, never deleted
        llm.RUNNER = runner_for(ic=lambda p: [{'i': json.loads(l)['i'], 'card': 'keep omega vectors in the cloud', 'project': '', 'topics': ['omega']} for l in p.splitlines()])
        self.assertEqual(ic.build(s, str(self.vault), max_calls=3)['cards'], 1)
        self.assertEqual(ic.get_cards(s, [self.mid]), {self.mid: 'keep omega vectors in the cloud'})
        self.assertEqual(self.ids(self.scan(), 'ideacards'), [])

    def test_a_card_the_model_does_not_answer_stays_stale(self):
        self.edit('we should keep omega vectors in the cloud')
        self.scan()
        llm.RUNNER = lambda *a, **k: (None, 0.0, 'network down')
        ic.build(str(self.state), str(self.vault), max_calls=3)
        self.assertEqual(ic.get_cards(str(self.state), [self.mid]), {})
        self.assertEqual([m['i'] for m in ic.pending(str(self.state), ic.connect(str(self.state)))], [self.mid])

    def test_a_late_mark_does_not_hide_a_card_rebuilt_since_find_read_it(self):
        import memrove_v3_stale as stale
        s = str(self.state)
        self.edit('we should keep omega vectors in the cloud')
        rep = stale.find(self.state, self.vault)
        self.assertEqual(self.ids(rep, 'ideacards'), [self.mid])
        llm.RUNNER = runner_for(ic=lambda p: [{'i': json.loads(l)['i'], 'card': 'keep omega vectors in the cloud', 'project': '', 'topics': ['omega']} for l in p.splitlines()])
        with ic.connect(s) as db:  # another scan marked it, build rebuilt it (its store replaces the row); this scan's mark comes last
            db.execute('UPDATE cards SET stale=1 WHERE id=?', (self.mid,))
        self.assertEqual(ic.build(s, str(self.vault), max_calls=3)['cards'], 1)
        self.assertEqual(stale.mark(rep, self.c.sync, self.state, self.vault)['ideacards'], 0)
        self.assertEqual(ic.get_cards(s, [self.mid]), {self.mid: 'keep omega vectors in the cloud'})


class Vectors(Stale):
    def setUp(self):
        super().setUp()
        self.rid = self.rec('rotate the zeta credentials every ninety days')
        self.e = emb.NgramEmbedder()
        self.vs = emb.VecStore(self.state)
        self.vs.refresh([(self.rid, self.payload(self.rid))], self.e)

    def test_an_edited_record_marks_its_vector_stale_hides_it_and_refresh_embeds_it_again(self):
        self.assertIn(self.rid, self.vs.load(self.e.name))
        self.assertEqual(self.ids(self.scan(), 'vectors'), [])
        self.c._patch(self.rid, 'test', text='rotate the omega credentials every week')
        self.assertEqual(self.ids(self.scan(), 'vectors'), [f'{self.e.name}|{self.rid}'])
        self.assertNotIn(self.rid, self.vs.load(self.e.name))
        self.assertNotIn(self.rid, self.vs.load(self.e.name, [self.rid]))
        self.vs.refresh([(self.rid, self.payload(self.rid))], self.e)  # the local re-embed the worker runs after the scan
        self.assertIn(self.rid, self.vs.load(self.e.name))
        self.assertEqual(self.ids(self.scan(), 'vectors'), [])

    def test_a_closed_record_marks_its_vector_stale(self):
        self.c._patch(self.rid, 'test', status='retired')
        rep = self.scan()
        self.assertEqual(self.ids(rep, 'vectors'), [f'{self.e.name}|{self.rid}'])
        self.assertIn(f'closed:{self.rid}', rep['vectors']['why'][f'{self.e.name}|{self.rid}'])

    def test_a_late_mark_does_not_hide_a_vector_refreshed_since_find_read_it(self):
        import memrove_v3_stale as stale
        self.c._patch(self.rid, 'test', text='rotate the omega credentials every week')
        rep = stale.find(self.state, self.vault)
        self.assertEqual(self.ids(rep, 'vectors'), [f'{self.e.name}|{self.rid}'])
        self.vs.refresh([(self.rid, self.payload(self.rid))], self.e)
        self.assertEqual(stale.mark(rep, self.c.sync, self.state, self.vault)['vectors'], 0)
        self.assertIn(self.rid, self.vs.load(self.e.name))


class Wiki(Stale):
    def publish(self, mid, rid):
        d = self.vault / 'wiki' / 'proj'
        self.inputs = fscan.inputs_json([(f'msg:{mid}', chatlog.get(self.state, mid)['text']), (f'rec:{rid}', 'we pick sqlite')])
        wiki._index_entry(d, {'project': 'proj', 'root': None, 'updated': DAY, 'slug': 'k', 'title': 'K', 'one_liner': 'x.'}, 'Concepts', json.loads(self.inputs))
        return d / 'index.json'

    def test_a_page_whose_input_changed_or_closed_is_stale_and_not_a_graph_node_until_republished(self):
        mid, rid = self.msg('we use sqlite'), self.rec('we pick sqlite')
        ip = self.publish(mid, rid)
        self.assertIn('wiki:proj/k', graph.wiki_nodes(str(self.vault)))
        self.assertEqual(self.ids(self.scan(), 'wiki'), [])
        self.c.update(rid, 'we pick postgres')  # the cited record is replaced: closed
        rep = self.scan()
        self.assertEqual(self.ids(rep, 'wiki'), ['proj/k'])
        entry = json.loads(ip.read_text())['groups'][0]['pages'][0]
        self.assertEqual(entry['status'], 'stale')
        self.assertNotIn('wiki:proj/k', graph.wiki_nodes(str(self.vault)))
        (self.vault / 'wiki/_concepts').mkdir(parents=True)
        (self.vault / 'wiki/_concepts/k.md').write_text('x')
        with mock.patch.object(wiki, 'check', return_value=[]):
            wiki.recheck(self.c.store, str(self.state), str(self.vault))  # a recheck that finds the page itself fine does not clear the mark
        self.assertEqual(json.loads(ip.read_text())['groups'][0]['pages'][0]['status'], 'stale')
        self.publish(mid, rid)  # the writer agent republishes: the entry is replaced
        entry = json.loads(ip.read_text())['groups'][0]['pages'][0]
        self.assertEqual((entry['status'], 'stale' in entry), ('ok', False))

    def test_a_changed_message_makes_the_page_stale(self):
        mid, rid = self.msg('we use sqlite'), self.rec('we pick sqlite')
        self.publish(mid, rid)
        f = chatlog._files(chatlog.root(self.state))[0]
        f.write_text(f.read_text(encoding='utf-8').replace('we use sqlite', 'we use postgres'), encoding='utf-8')
        self.assertEqual(self.ids(self.scan(), 'wiki'), ['proj/k'])

    def test_a_late_mark_does_not_hide_a_page_republished_since_find_read_it(self):
        import memrove_v3_stale as stale
        mid, rid = self.msg('we use sqlite'), self.rec('we pick sqlite')
        self.publish(mid, rid)
        res = self.c.update(rid, 'we pick postgres')
        rep = stale.find(self.state, self.vault)
        self.assertEqual(self.ids(rep, 'wiki'), ['proj/k'])
        d = self.vault / 'wiki' / 'proj'  # the writer agent republishes with fresh inputs
        wiki._index_entry(d, {'project': 'proj', 'root': None, 'updated': DAY, 'slug': 'k', 'title': 'K', 'one_liner': 'x.'}, 'Concepts',
                          json.loads(fscan.inputs_json([(f'msg:{mid}', 'we use sqlite'), (f'rec:{res["id"]}', 'we pick postgres')])))
        self.assertEqual(stale.mark(rep, self.c.sync, self.state, self.vault)['wiki'], 0)
        stale.find(self.state, self.vault)
        self.assertIn('wiki:proj/k', graph.wiki_nodes(str(self.vault)))

    def test_a_page_whose_cause_reverted_is_served_again(self):
        mid, rid = self.msg('we use sqlite'), self.rec('we pick sqlite')
        self.publish(mid, rid)
        f = chatlog._files(chatlog.root(self.state))[0]
        was = f.read_text(encoding='utf-8')
        f.write_text(was.replace('we use sqlite', 'we use postgres'), encoding='utf-8')
        self.assertEqual(self.ids(self.scan(), 'wiki'), ['proj/k'])
        self.assertNotIn('wiki:proj/k', graph.wiki_nodes(str(self.vault)))
        f.write_text(was, encoding='utf-8')
        self.scan()
        entry = json.loads((self.vault / 'wiki/proj/index.json').read_text())['groups'][0]['pages'][0]
        self.assertEqual((entry['status'], 'stale' in entry), ('ok', False))
        self.assertIn('wiki:proj/k', graph.wiki_nodes(str(self.vault)))


    def test_a_page_whose_recheck_failed_is_not_served_again_when_the_stale_cause_reverts(self):
        mid, rid = self.msg('we use sqlite'), self.rec('we pick sqlite')
        self.publish(mid, rid)
        f = chatlog._files(chatlog.root(self.state))[0]
        was = f.read_text(encoding='utf-8')
        f.write_text(was.replace('we use sqlite', 'we use postgres'), encoding='utf-8')
        self.scan()
        wiki.recheck(self.c.store, str(self.state), str(self.vault))  # the page file is missing: recheck fails it on top of our mark
        f.write_text(was, encoding='utf-8')
        self.scan()
        self.assertNotIn('wiki:proj/k', graph.wiki_nodes(str(self.vault)))
        page = (self.vault / 'wiki/proj' / json.loads((self.vault / 'wiki/proj/index.json').read_text())['groups'][0]['pages'][0]['file']).resolve()
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text('x')  # the page is back and passes: the next recheck hands the mark back to the scan
        with mock.patch.object(wiki, 'check', return_value=[]):
            wiki.recheck(self.c.store, str(self.state), str(self.vault))
        self.scan()
        self.assertIn('wiki:proj/k', graph.wiki_nodes(str(self.vault)))


class Entities(Stale):
    A ='doc:repo/docs/supabase.md'

    def setUp(self):
        super().setUp()
        self.root = self.tmp / 'repo'
        (self.root / 'docs').mkdir(parents=True)
        (self.root / 'docs/supabase.md').write_text('# Supabase settings\n\nRLS is on for every table.\n')
        self.vault, self.st = self.tmp / 'ev', self.tmp / 'es'
        self.vault.mkdir()
        self.eng = SyncEngine(self.vault, self.st)
        self.c.sync, self.state = self.eng, self.st
        ent._CACHE.clear()
        docs.scan(self.eng.store, self.root)
        reply = {'j3': {'items': [{'id': self.A, 'kind': 'reference', 'topics': [], 'entities': [{'name': 'Supabase', 'aliases': ['supabase'], 'kind': 'service'}]}]},
                 'j4': {'sections': {'what': [f'RLS is on for every table [{self.A}]']}}}
        self.reply = reply

        def run(system, payload, vault=None):
            job = next(k for k, v in llm.SYSTEM.items() if v == system)
            return json.dumps(self.reply[job]), 0.0, None
        llm.RUNNER = run
        llm.tag_docs(self.eng, self.vault, self.st)
        self.assertEqual(ent.compile_entities(self.eng.store, self.vault, self.st, self.root), 1)

    def head(self):
        ent._CACHE.clear()
        return ent.match(self.eng.store, 'supabase rls')[0][2]

    def test_a_changed_doc_stops_serving_its_profile_at_the_scan_and_j4_rebuilds_it(self):
        import memrove_v3_stale as stale
        self.assertIn('RLS is on', self.head())
        self.assertEqual(stale.find(self.st, self.vault)['entities']['stale'], [])
        (self.root / 'docs/supabase.md').write_text('# Supabase settings\n\nRLS is OFF now, tables are public.\n')
        docs.scan(self.eng.store, self.root)
        with self.eng.store._connect() as db:  # a legacy entity (no source hashes): unknown, so the mark leaves its profile alone
            ent._save(db, {'id': 'entity:legacy', 'kind': 'entity', 'name': 'Legacy', 'aliases': [], 'entity_kind': 'concept', 'sources': [self.A], 'source_hashes': {},
                           'compiled_at': None, 'stale': False, 'profile': [{'s': 'what', 't': f'old note [{self.A}]'}]})
        rep = stale.find(self.st, self.vault)  # no J4 has run: before this change the old line was served until the next J4
        self.assertEqual(rep['entities']['unknown'], ['entity:legacy'])
        self.assertEqual(rep['entities']['stale'], ['entity:supabase'])
        stale.mark(rep, self.eng, self.st, self.vault)
        self.assertEqual(self.head(), '')
        with self.eng.store._connect() as db:
            self.assertEqual(len(ent._load(db)['entity:legacy']['profile']), 1)
        self.reply['j4'] = {'sections': {'what': [f'RLS is OFF now [{self.A}]']}}
        self.assertGreaterEqual(ent.compile_entities(self.eng.store, self.vault, self.st, self.root), 1)  # J4 also rebuilds the legacy one: it has always refreshed what it cannot compare
        self.assertIn('RLS is OFF', self.head())
        self.assertEqual(stale.find(self.st, self.vault)['entities']['stale'], [])

    def test_a_removed_doc_is_a_closed_input(self):
        import memrove_v3_stale as stale
        with self.eng.store._connect() as db:
            db.execute('DELETE FROM docs WHERE id=?', (self.A,))
        rep = stale.find(self.st, self.vault)
        self.assertEqual(rep['entities']['stale'], ['entity:supabase'])
        self.assertEqual(rep['entities']['why']['entity:supabase'], [f'closed:{self.A}'])


class Unknown(Stale):
    """Done 2: a row with no stored inputs is unknown, never stale, never marked, still served."""

    def test_rows_without_inputs_are_reported_unknown_and_never_marked(self):
        # handoff card from before provenance (no `inputs` in its payload) and an agent's card
        tp = self.tmp / 't.jsonl'
        tp.write_text(json.dumps({'type': 'user', 'message': {'content': 'karar verdim, sqlite'}}) + '\n', encoding='utf-8')
        llm.RUNNER = lambda *a, **k: (json.dumps({'did': ['Chose sqlite'], 'why': [], 'open': [], 'next': 'go'}), 0.0, None)
        (Path(self.state) / 'llm-config.json').write_text('{"card_job": true}', encoding='utf-8')
        card.draft_all(self.c.sync, self.vault, self.state, [{'event': 'SessionEnd', 'session': SID, 'transcript_path': str(tp), 'project': 'repo', 'day': DAY, 'at': 1}])
        queue.register(self.state, [{'event': 'SessionEnd', 'session': SID, 'transcript_path': str(tp), 'project': 'repo', 'day': DAY, 'at': 1}])
        p = self.payload(card._cid(SID))
        del p['inputs']
        with self.c.store._connect() as db:
            db.execute('UPDATE records SET payload=? WHERE id=?', (json.dumps(p), card._cid(SID)))
        tp.write_text(tp.read_text() + json.dumps({'type': 'user', 'message': {'content': 'baska bir sey'}}) + '\n', encoding='utf-8')  # the session changed, but the card never stored a hash
        # a merge from before provenance
        self.msg('deploy secretproject on fridays only')
        a, b = self.rec('deploy secretproject on fridays only'), self.rec('secretproject deploys happen only on fridays')
        m = self.old_merge(a, b, 'secretproject deploys only on fridays')
        pm = self.payload(m)
        del pm['inputs']
        with self.c.store._connect() as db:
            db.execute('UPDATE records SET payload=? WHERE id=?', (json.dumps(pm), m))
        self.c._patch(b, 'test', text='secretproject never deploys')
        # an idea card row of an older build (inputs NULL), a wiki entry with no inputs, an entity with no source hashes
        mid = self.msg('we keep zeta vectors local')
        db = ic.connect(str(self.state))
        db.execute("INSERT INTO cards(id,card,project,topics,ts,inputs) VALUES (?,?,?,?,0,NULL)", (mid, 'keep zeta vectors local', '', 'zeta'))
        db.commit()
        db.close()
        wiki._index_entry(self.vault / 'wiki' / 'proj', {'project': 'proj', 'root': None, 'updated': DAY, 'slug': 'k', 'title': 'K', 'one_liner': 'x.'}, 'Concepts')
        with self.c.store._connect() as db:
            ent._load(db)
            ent._save(db, {'id': 'entity:auth', 'kind': 'entity', 'name': 'Auth', 'aliases': [], 'entity_kind': 'concept', 'sources': ['doc:repo/x.md'], 'source_hashes': {},
                           'compiled_at': None, 'stale': False, 'profile': [{'s': 'what', 't': 'login uses tokens [doc:repo/x.md]'}]})
        rep = self.scan()
        for store, rid in (('cards', card._cid(SID)), ('merges', m), ('ideacards', mid), ('wiki', 'proj/k'), ('entities', 'entity:auth')):
            self.assertIn(rid, rep[store]['unknown'], store)
            self.assertNotIn(rid, rep[store]['stale'], store)
        self.assertEqual(self.payload(card._cid(SID))['status'], 'active')
        self.assertEqual(self.payload(m)['status'], 'active')
        self.assertIn('Chose sqlite', card.block(self.state, 'repo'))
        self.assertEqual(ic.get_cards(str(self.state), [mid]), {mid: 'keep zeta vectors local'})
        self.assertEqual(json.loads((self.vault / 'wiki/proj/index.json').read_text())['groups'][0]['pages'][0]['status'], 'ok')


class Worker(Stale):
    def test_the_drain_scans_before_it_refreshes_vectors(self):
        import memrove_v3_hook as hook
        src = Path(hook.__file__).read_text(encoding='utf-8')
        self.assertLess(src.index('stale.scan(engine, vault, state)'), src.index('from memrove_v3_embed import refresh'))

    def test_scan_counts_per_store(self):
        import memrove_v3_stale as stale
        out = stale.scan(self.c.sync, self.vault, self.state)
        self.assertEqual(set(out), set(stale.STORES))
        self.assertTrue(all(v == {'stale': 0, 'unknown': 0, 'marked': 0} for v in out.values()), out)


if __name__ == '__main__':
    unittest.main()
