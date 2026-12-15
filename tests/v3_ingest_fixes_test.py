#!/usr/bin/env python3
"""Ingest state fixes D2-D10 (docs/state/2026-12-12-state-audit-ingest.md): each test is a check of that audit, run on real code in a temp vault.
D2 and D3 use real parallel processes. MEMROVE_TEST_SCRIPTS points the whole file at another copy of the scripts (to run it on a base commit)."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = os.environ.get('MEMROVE_TEST_SCRIPTS') or str(ROOT / 'template/.claude/scripts')
sys.path.insert(0, SCRIPTS)
sys.dont_write_bytecode = True
os.environ['MEMROVE_GRAB_NO_PROCESS'] = '1'
import memrove_v3_grab as G  # noqa: E402
import memrove_v3_research as R  # noqa: E402
import memrove_v3_sources as SRC  # noqa: E402

BARRIER = 2.5  # seconds: every worker process busy-waits until then, so the writes overlap


def tmp():
    return Path(tempfile.mkdtemp(prefix='ingest-fix-')).resolve()


def parallel(code, vault, n=8):
    """Run `code` (sys.argv: vault, index, start time) in n processes at once; returns their (returncode, stderr tail)."""
    start = time.time() + BARRIER
    wait = 'import time\nwhile time.time() < float(sys.argv[3]): pass\n'
    procs = [subprocess.Popen([sys.executable, '-c', 'import sys,os;sys.path.insert(0,%r);os.environ["MEMROVE_GRAB_NO_PROCESS"]="1"\n' % SCRIPTS + code.replace('#WAIT', wait),
                               str(vault), str(i), str(start)], stderr=subprocess.PIPE) for i in range(n)]
    return [(p.returncode, err.decode()[-200:]) for p in procs for err in [p.communicate()[1]]]


def fetch_ok(vault, route, ident, slug):
    d = SRC.snap_dir(vault, slug)
    d.mkdir(parents=True)
    SRC._finish(d, {'kind': 'repo', 'url': ident})


class GrabTest(unittest.TestCase):
    def test_d2_parallel_captures_all_kept(self):  # base: 8 captures left 1-2 cards
        vault = tmp()
        code = "import memrove_v3_grab as G\n#WAIT\nG.capture(sys.argv[1], text='Meeting notes\\nbody ' + sys.argv[2], title='Meeting notes')"
        self.assertEqual({rc for rc, _ in parallel(code, vault)}, {0})
        bodies = sorted(c['body'].split('body ')[1][:1] for c in G.cards(vault))
        self.assertEqual(bodies, [str(i) for i in range(8)])

    def test_d2_parallel_groups_all_kept(self):  # base: 8 group_create kept 1
        vault = tmp()
        code = "import memrove_v3_grab as G\n#WAIT\nG.group_create(sys.argv[1], 'g' + sys.argv[2])"
        self.assertEqual({rc for rc, _ in parallel(code, vault)}, {0})
        self.assertEqual(len(G._group_store(vault)['groups']), 8)

    def test_d2_unreadable_groups_file_is_not_empty(self):  # base: one failed read, then the write replaced every group
        vault = tmp()
        for name in ('Kitap', 'Is'):
            G.group_create(vault, name)
        path = G.inbox(vault) / G.GROUP_FILE
        path.chmod(0)
        try:
            with self.assertRaises(OSError):
                G.group_create(vault, 'Yeni')
        finally:
            path.chmod(0o600)
        self.assertEqual(sorted(json.loads(path.read_text())['groups']), ['Is', 'Kitap'])

    def test_d4_capture_during_processing_is_kept(self):  # base: process wrote the body it read first, the new reason was gone
        vault = tmp()
        G.capture(vault, url='https://github.com/octo/demo', why='first')
        card = G.cards(vault)[0]

        def fetch(v, route, ident, slug):
            G.capture(v, url='https://github.com/octo/demo', why='SECOND REASON', text='second selection')  # lands while process runs
            fetch_ok(v, route, ident, slug)
        G.process_card(vault, card, G.tools(), fetch=fetch, note=lambda t, s: None)
        after = G.find_card(vault, card['id'])
        self.assertIn('SECOND REASON', after['body'])
        self.assertEqual(after['meta']['status'], 'pending')  # new text arrived: the card goes round again

    def test_d4_recapture_after_processed_reopens_card(self):  # base: status stayed processed, snapshot/catalog/note never saw it
        vault = tmp()
        G.capture(vault, url='https://github.com/octo/demo', why='first')
        G.process(vault, fetch=fetch_ok)
        again = G.capture(vault, url='https://github.com/octo/demo', why='NEW EVIDENCE')
        self.assertEqual(G.find_card(vault, again['id'])['meta']['status'], 'pending')
        self.assertEqual(G.pending(vault), 1)
        self.assertEqual(G.process(vault, fetch=fetch_ok)['processed'], 1)
        self.assertEqual(G.find_card(vault, again['id'])['meta']['status'], 'processed')

    def test_d4_second_process_writes_one_note(self):  # base: 2 notes for one card
        vault = tmp()
        G.capture(vault, url='https://github.com/octo/demo', why='r')
        notes = []
        cid = G.cards(vault)[0]['id']
        for _ in range(2):
            G.process(vault, [cid], fetch=fetch_ok, note=lambda t, s: notes.append(t))
        self.assertEqual(len(notes), 1)

    def test_status_pass_keeps_a_capture_that_lands_between_its_read_and_write(self):  # base: intention wrote its own earlier read, the new reason was gone
        vault = tmp()
        G.capture(vault, url='https://github.com/octo/demo', why='first')
        card = G.cards(vault)[0]
        old = (G.now() - G.timedelta(days=30)).isoformat(timespec='seconds')
        G.write_card(card['path'], {**card['meta'], 'status': 'processed', 'captured': old}, card['body'])
        code = ("import memrove_v3_grab as G\n#WAIT\n"
                "if sys.argv[2] == '0':\n"  # status pass, its write made slow so the capture lands between its read and its write
                "    real = G.write_card\n"
                "    G.write_card = lambda *a: (time.sleep(1.5), real(*a))[1]\n"
                "    G.intention(sys.argv[1])\n"
                "else:\n"
                "    time.sleep(0.5)\n"
                "    G.capture(sys.argv[1], url='https://github.com/octo/demo', why='LATE REASON')")
        self.assertEqual({rc for rc, _ in parallel(code, vault, n=2)}, {0})
        after = G.find_card(vault, card['id'])
        self.assertIn('LATE REASON', after['body'])
        self.assertTrue(after['meta'].get('shown'))  # the status pass's own stamp is kept too

    def test_d5_same_title_cards_keep_their_own_snapshot(self):  # base: both cards pointed at one snapshot holding B's text
        vault = tmp()
        a = G.capture(vault, text='alpha text of source A ' * 10, title='Same Title')
        b = G.capture(vault, text='beta text of source B ' * 10, title='Same Title')
        ca, cb = G.find_card(vault, a['id']), G.find_card(vault, b['id'])
        real, state = SRC._finish, {'inner': False}

        def hooked(dest, meta):  # B runs completely while A sits between slug choice and snapshot write
            if not state['inner'] and meta['card'] == ca['id']:
                state['inner'] = True
                G.process_card(vault, cb, G.tools())
            return real(dest, meta)
        with patch.object(SRC, '_finish', hooked):
            G.process_card(vault, ca, G.tools())
        sa, sb = (G.find_card(vault, x['id'])['meta']['snapshot'] for x in (a, b))
        self.assertNotEqual(sa, sb)
        self.assertIn('alpha', (SRC.snap_dir(vault, sa) / 'page.md').read_text())
        self.assertIn('beta', (SRC.snap_dir(vault, sb) / 'page.md').read_text())
        self.assertFalse((SRC.snap_dir(vault, sa) / G.SNAP_CLAIM).exists())

    def test_d5_archived_card_id_is_not_reused(self):  # base: a recapture after archive got the archived card's id
        vault = tmp()
        first = G.capture(vault, text='some text worth keeping', title='Keep me')
        folder = G.inbox(vault)
        (folder / G.ARCHIVE).mkdir()
        os.replace(folder / (first['id'] + '.md'), folder / G.ARCHIVE / (first['id'] + '.md'))
        second = G.capture(vault, text='other text', title='Keep me')
        self.assertNotEqual(first['id'], second['id'])

    def _processed_old_shown(self, vault):
        G.capture(vault, url='https://github.com/octo/demo', why='first')
        cid = G.cards(vault)[0]['id']
        G.process(vault, [cid], fetch=fetch_ok)
        G._amend(G.find_card(vault, cid)['path'], lambda m, b: ({**m, 'shown': '2026-01-01T00:00:00', 'captured': '2026-01-01T00:00:00+00:00'}, b))
        return cid

    def test_n1_archive_keeps_a_card_reopened_since_its_read(self):  # base: the reopened card (status pending, new text) was moved to archive/, `process <id>` said Card not found
        vault = tmp()
        cid = self._processed_old_shown(vault)
        real = G._used_ids

        def used_then_recapture(v, ids):  # the popup's capture lands between archive's read and its move
            out = real(v, ids)
            G.capture(v, url='https://github.com/octo/demo', why='NEW EVIDENCE')
            return out
        with patch.object(G, '_used_ids', used_then_recapture):
            self.assertEqual(G.archive(vault)['archived'], [])
        card = G.find_card(vault, cid)  # still in the inbox
        self.assertEqual(card['meta']['status'], 'pending')
        self.assertIn('NEW EVIDENCE', card['body'])
        self.assertFalse((G.inbox(vault) / G.ARCHIVE / (cid + '.md')).exists())
        self.assertEqual(G.archive(vault)['archived'], [])  # and it is not archived at a later run either, while pending
        self.assertEqual(G.process(vault, [cid], fetch=fetch_ok)['processed'], 1)

    def test_n2_repo_does_not_replace_a_dir_a_text_card_has_claimed(self):  # base: the clone replaced snap/demo, A's page and SNAPSHOT.json landed in the clone
        vault = tmp()
        a = G.capture(vault, text='article text about demo ' * 8, title='Demo')
        b = G.capture(vault, url='https://github.com/octo/demo', why='r')
        ca, cb = G.find_card(vault, a['id']), G.find_card(vault, b['id'])
        G._snapshot_slug(vault, 'demo', ca['id'])  # A is mid-process: snap/demo holds its .claim only
        G.process_card(vault, cb, G.tools(), fetch=fetch_ok, note=lambda t, s: None)
        claimed = SRC.snap_dir(vault, 'demo')
        self.assertEqual([p.name for p in claimed.iterdir()], [G.SNAP_CLAIM])
        self.assertEqual(G.find_card(vault, b['id'])['meta']['snapshot'], 'demo-2')  # the repo took the next free name

    def test_n2_staged_refuses_a_dir_claimed_while_it_fetches(self):  # base: rmtree of the claimed dir
        vault = tmp()
        dest = SRC.snap_dir(vault, 'demo')

        @SRC._staged
        def clone(ident, d):
            (d / 'README.md').write_text('x')
            dest.mkdir(parents=True)  # a text card claims the name during our fetch
            SRC.hold_claim(dest, 'card-a')
            return SRC._finish(d, {'kind': 'repo', 'url': ident})
        with self.assertRaises(ValueError):
            clone('octo/demo', dest)
        SRC.release_claim(dest)
        self.assertEqual([p.name for p in dest.iterdir()], [G.SNAP_CLAIM])
        self.assertEqual([p.name for p in dest.parent.iterdir()], ['demo'])  # no temp dir left

    def test_a_crashed_text_cards_old_claim_does_not_push_repo_cards_to_a_suffixed_slug(self):  # base: demo-2 for ever
        vault = tmp()
        a = G.capture(vault, text='article text about demo ' * 8, title='Demo')
        b = G.capture(vault, url='https://github.com/octo/demo', why='r')
        G._snapshot_slug(vault, 'demo', G.find_card(vault, a['id'])['id'])   # A claims snap/demo and crashes
        SRC.release_claim(SRC.snap_dir(vault, 'demo'))   # the process died: the OS dropped its lock, the .claim file stays

        @SRC._staged
        def clone(ident, d):
            (d / 'README.md').write_text('repo')
            return SRC._finish(d, {'kind': 'repo', 'url': ident})
        G.process_card(vault, G.find_card(vault, b['id']), G.tools(), fetch=lambda v, route, ident, slug: clone(ident, SRC.snap_dir(v, slug)), note=lambda t, s: None)
        self.assertEqual(G.find_card(vault, b['id'])['meta']['snapshot'], 'demo')
        self.assertEqual(sorted(p.name for p in SRC.snap_dir(vault, 'demo').iterdir()), ['README.md', 'SNAPSHOT.json'])  # the stale dir was replaced

    def test_n3_race_loser_adopts_the_winners_snapshot(self):  # base: the loser raised `snapshot dir not empty` and was stored as status error
        import threading
        vault = tmp()
        G.capture(vault, url='https://github.com/octo/demo', why='one')
        G.capture(vault, url='https://github.com/octo/demo/tree/main', why='two')
        ids = [c['id'] for c in G.cards(vault)]

        @SRC._staged
        def clone(ident, d):
            time.sleep(0.6)
            (d / 'README.md').write_text('repo ' + ident)
            return SRC._finish(d, {'kind': 'repo', 'url': ident})
        fetch = lambda v, route, ident, slug: clone(ident, SRC.snap_dir(v, slug))
        out = {}
        threads = [threading.Thread(target=lambda c=c: out.__setitem__(c, G.process(vault, [c], fetch=fetch, note=lambda t, s: None)['cards'][0])) for c in ids]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual({r['status'] for r in out.values()}, {'processed'})
        self.assertEqual({G.find_card(vault, c)['meta']['status'] for c in ids}, {'processed'})
        self.assertEqual(len(list(SRC.snap_dir(vault, 'x').parent.iterdir())), 1)  # one snapshot dir, no temp dir

    def test_n4_overlapping_processes_of_one_card_write_one_note(self):  # base: 2 notes (noted was stored only after note() returned)
        import threading
        vault = tmp()
        g = G.capture(vault, url='https://github.com/octo/demo', why='one')
        notes = []

        def slow_note(t, s):
            time.sleep(1.0)
            notes.append(t)
        run = lambda: G.process_card(vault, G.find_card(vault, g['id']), G.tools(), fetch=fetch_ok, note=slow_note)
        t1 = threading.Thread(target=run)
        t1.start()
        time.sleep(0.5)  # P2 starts while P1 is inside note()
        t2 = threading.Thread(target=run)
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(len(notes), 1)

    def test_c8_recapture_of_an_archived_url_reopens_the_archived_card(self):  # base: a second card `-2` beside the archived one
        vault = tmp()
        cid = self._processed_old_shown(vault)
        self.assertEqual(G.archive(vault)['archived'], [cid])
        again = G.capture(vault, url='https://github.com/octo/demo', why='NEW EVIDENCE')
        self.assertEqual((again['status'], again['id']), ('existing_card_added', cid))
        card = G.find_card(vault, cid)
        self.assertEqual(card['meta']['status'], 'pending')
        self.assertIn('NEW EVIDENCE', card['body'])
        self.assertFalse((G.inbox(vault) / G.ARCHIVE / (cid + '.md')).exists())
        self.assertEqual(len(G.cards(vault)), 1)
        self.assertEqual(G.archive(vault)['archived'], [])  # not shown again yet, and pending

    def test_a_recapture_that_reopens_an_archived_card_resets_its_catalog_card_path(self):  # base: card_path stayed at archive/ in the inbox
        import memrove_v3_research as R
        vault = tmp()
        cid = self._processed_old_shown(vault)
        R.add_capture(vault, {'id': 'grab:' + cid, 'kind': 'repo', 'title': 't', 'url': None, 'card': cid, 'reason': '', 'snapshot': 's'})
        path = lambda: [i for i in R.read_catalog(vault)['items'] if i['card'] == cid][0].get('card_path')
        G.archive(vault)
        self.assertEqual(path(), G.INBOX + '/' + G.ARCHIVE + '/' + cid + '.md')
        G.capture(vault, url='https://github.com/octo/demo', why='again')
        self.assertEqual(path(), G.INBOX + '/' + cid + '.md')
        self.assertTrue((Path(vault) / path()).is_file())

    def test_c9_thought_keeps_its_leading_newlines(self):  # base: the leading blank lines were stripped on read
        vault = tmp()
        text = '\n\n  indented first line\nsecond'
        r = G.capture(vault, text=text, thought=True)
        self.assertEqual(G.find_card(vault, r['id'])['body'].rstrip('\n'), text)


class ResearchTest(unittest.TestCase):
    def test_d3_parallel_add_capture_all_kept(self):  # base: 1 item left, 7 writers crashed on the shared tmp name
        vault = tmp()
        code = ("import memrove_v3_research as R\n#WAIT\n"
                "R.add_capture(sys.argv[1], {'id': 'grab:c' + sys.argv[2], 'kind': 'article', 'title': 't', 'url': None, 'card': 'c' + sys.argv[2],"
                " 'reason': '', 'snapshot': 's', 'visibility': 'private'})")
        results = parallel(code, vault)
        self.assertEqual([r for r in results if r[0]], [])
        self.assertEqual(len(json.loads(R._catalog_path(vault).read_text())['items']), 8)

    def test_d3_unreadable_catalog_is_never_overwritten(self):  # base: an empty catalog replaced all research items
        vault = tmp()
        R._write_catalog(vault, {'generated': 'x', 'reports': 3, 'items': [{'id': 'arxiv:2401.00001', 'kind': 'paper', 'mentions': [1]}]})
        path = R._catalog_path(vault)
        torn = path.read_text()[:40]
        path.write_text(torn)
        with self.assertRaises(ValueError):
            R.add_capture(vault, {'id': 'grab:x', 'kind': 'article', 'title': 't', 'url': None, 'card': 'x', 'snapshot': 's'})
        self.assertEqual(path.read_text(), torn)

    GOOD = ('[{"name":"Qwen3","kind":"repo","url":"https://github.com/QwenLM/Qwen3","one_liner":"x","verdict":"adopted","why":"w",'
            '"quote":"We adopted Qwen3 (https://github.com/QwenLM/Qwen3)","facts":{}}]')

    def _report(self):
        doc = tmp() / 'r.md'
        doc.write_text('We adopted Qwen3 (https://github.com/QwenLM/Qwen3) for retrieval.\n')
        return doc

    def test_d10_torn_cache_file_is_asked_again(self):  # base: JSONDecodeError on every later run, runner never called
        state, vault, doc = tmp(), tmp(), self._report()
        runner = lambda system, payload, usage, model: (self.GOOD, 0, None)
        R.extract(doc, vault, state, runner)
        cache = next((state / 'research-cache').glob('*.json'))
        cache.write_text(cache.read_text()[:30])
        raw, _ = R.extract(doc, vault, state, runner)
        self.assertEqual(len(raw), 1)
        self.assertEqual(len(json.loads(cache.read_text())), 1)

    def test_d10_reply_without_array_is_not_cached(self):  # base: cached as [] forever
        state, vault, doc = tmp(), tmp(), self._report()
        with self.assertRaises(RuntimeError):
            R.extract(doc, vault, state, lambda system, payload, usage, model: ("I'm sorry, I cannot help right now.", 0, None))
        self.assertEqual(list((state / 'research-cache').glob('*.json')), [])
        raw, _ = R.extract(doc, vault, state, lambda system, payload, usage, model: (self.GOOD, 0, None))
        self.assertEqual(len(raw), 1)


class SourcesTest(unittest.TestCase):
    def test_d6_retry_after_outage_works(self):  # base: ValueError snapshot dir not empty on every retry
        vault = tmp()
        dest = SRC.snap_dir(vault, '2401-00001')

        def down(url, binary=False):
            if 'export.arxiv.org' in url:
                return '<feed/>'
            raise OSError('timeout')
        with self.assertRaises(OSError):
            SRC.fetch_paper('2401.00001', dest, get=down)
        self.assertFalse(dest.exists())
        self.assertEqual([p.name for p in dest.parent.iterdir()], [])  # no temp dir left behind
        SRC.fetch_paper('2401.00001', dest, get=lambda u, binary=False: ('x ' * 4000) if 'html' in u else '<feed/>')
        self.assertTrue((dest / SRC.SNAP_META).is_file())

    def test_d6_leftover_dir_without_snapshot_json_is_replaced(self):  # the live solidcv case: a dir holding only .git
        vault = tmp()
        dest = SRC.snap_dir(vault, 'solidcv')
        (dest / '.git').mkdir(parents=True)
        (dest / '.git' / 'HEAD').write_text('x')
        SRC.fetch_paper('2401.00002', dest, get=lambda u, binary=False: ('x ' * 4000) if 'html' in u else '<feed/>')
        self.assertTrue((dest / SRC.SNAP_META).is_file())
        self.assertFalse((dest / '.git').exists())
        with self.assertRaises(ValueError):  # a finished snapshot is still refused
            SRC.fetch_paper('2401.00002', dest, get=lambda u, binary=False: '<feed/>')


class DocsTest(unittest.TestCase):
    def test_d7_same_name_repos_and_underscore_keep_their_docs(self):  # base: a/app docs deleted by b/app; my-app edges deleted by my_app
        import memrove_v3_docs as D
        from memrove_v3_sync import SyncEngine
        base = tmp()
        for owner in ('a', 'b'):
            (base / owner / 'app' / 'docs').mkdir(parents=True)
            (base / owner / 'app' / 'docs' / f'only-{owner}.md').write_text(f'# Only {owner}\n\nunique text for {owner} repo\n')
        vault = base / 'vault'
        vault.mkdir()
        store = SyncEngine(vault, base / 'state').store

        def ids():
            with store._connect() as db:
                return sorted(r[0] for r in D.all_docs(db))
        D.scan(store, base / 'a' / 'app')
        D.scan(store, base / 'b' / 'app')
        self.assertEqual(len(ids()), 2)
        self.assertIn('doc:app/docs/only-a.md', ids())
        D.scan(store, base / 'a' / 'app')  # the owner is stable: a scan again changes nothing
        self.assertEqual(len(ids()), 2)
        for name in ('my-app', 'my_app'):
            (base / name / 'docs').mkdir(parents=True)
            for i in range(3):
                (base / name / 'docs' / f'd{i}-{name}.md').write_text(f'# Doc {i}\n\nshared words about the login session cookie flow {i}\n')
        D.scan(store, base / 'my-app')

        def edges():
            with store._connect() as db:
                return len([e for e in D.all_edges(db) if e[0].startswith('doc:my-app/')])
        before = edges()
        (base / 'my_app' / 'docs' / 'd3.md').write_text('# new\n\nlogin session cookie\n')
        D.scan(store, base / 'my_app')
        self.assertGreater(before, 0)
        self.assertEqual(edges(), before)


class DocsearchTest(unittest.TestCase):
    def _repo(self):
        base = tmp()
        (base / 'r' / 'docs').mkdir(parents=True)
        (base / 'r' / 'docs' / 'big.md').write_text('# Head\n\n' + 'filler words here\n' * 30000 + '\n## Tail section\n\nthe quokkazoid decision lives at the end\n')
        (base / 'r' / 'docs' / 'small.md').write_text('# Small\n\nsmall doc with plumbus token\n')
        return base / 'state', base / 'r'

    def test_c14_the_tail_of_a_long_doc_is_searchable(self):  # base: 540 KB doc cut at 400,000 chars, the tail word not found
        import memrove_v3_docsearch as DS
        state, repo = self._repo()
        with patch.dict(os.environ, {'MEMROVE_DOC_REPOS': str(repo)}):
            self.assertEqual(len(DS.handles(state, 'quokkazoid')), 1)

    def test_c15_a_call_without_the_env_keeps_the_index(self):  # base: 2 indexed files -> 0, the next call re-indexes every doc (32 s for 2,689 files)
        import memrove_v3_docsearch as DS
        state, repo = self._repo()
        count = lambda: (lambda db: (db.execute('select count(*) from f').fetchone()[0], db.close())[0])(DS._db(state))
        with patch.dict(os.environ, {'MEMROVE_DOC_REPOS': str(repo)}):
            DS.handles(state, 'plumbus')
            self.assertEqual(count(), 2)
        with patch.dict(os.environ, {'MEMROVE_DOC_REPOS': ''}):
            self.assertEqual(DS.handles(state, 'plumbus'), [])  # no repo named: nothing to search
            self.assertEqual(count(), 2)
        with patch.dict(os.environ, {'MEMROVE_DOC_REPOS': str(repo)}):
            self.assertEqual(len(DS.handles(state, 'plumbus')), 1)


class BridgeTest(unittest.TestCase):
    def _run(self, events, hook_main):
        import memrove_v3_bridge as B
        proj, vault, state = tmp() / 'proj', tmp(), tmp()
        (proj / 'src').mkdir(parents=True)
        (proj / 'vendor' / 'lib' / '.git').mkdir(parents=True)  # a nested checkout
        (vault / 'memrove.py').write_text('')
        fake = types.ModuleType('memrove_v3_hook')
        fake.main, fake.output_context = hook_main, lambda e, t: {'text': t}
        prefs = types.ModuleType('memrove_v3_preferences')
        prefs.read = lambda v: {'auto_sync': True}
        out = []
        with patch.dict(sys.modules, {'memrove_v3_hook': fake, 'memrove_v3_preferences': prefs}):
            for ev, sub in events:
                buf, old = io.StringIO(), sys.stdout
                sys.stdin = io.StringIO(json.dumps({'hook_event_name': ev, 'session_id': 'abc', 'cwd': str(proj / sub)}))
                sys.stdout = buf
                try:
                    out.append((B.main(['--vault', str(vault), '--state', str(state), '--harness', 'claude', '--project-root', str(proj.parent),
                                        '--context-chars', '0']), buf.getvalue().strip()))
                finally:
                    sys.stdout, sys.stdin = old, sys.__stdin__
        return state, out

    def test_d8_one_session_stays_one_when_cwd_moves(self):  # base: two session ids for one session
        seen = []
        self._run((('SessionStart', ''), ('Stop', 'src')), lambda: seen.append(json.loads(sys.stdin.read())['session_id']))
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0], seen[1])

    def test_n5_one_session_stays_one_in_a_nested_git_dir_and_above_the_project(self):  # base: 3 session ids for one session
        seen = []
        self._run((('SessionStart', ''), ('Stop', 'vendor/lib'), ('Stop', 'src'), ('Stop', '..')), lambda: seen.append(json.loads(sys.stdin.read())['session_id']))
        self.assertEqual(len(seen), 4)
        self.assertEqual(len(set(seen)), 1)

    def test_an_empty_or_cut_pin_file_is_replaced_not_read_back(self):  # base: the empty pin raised on every event of the session
        import memrove_v3_bridge as B
        state, project = tmp(), tmp() / 'proj'
        pin = B.pinned_project(state, 'claude', 'sess', project)
        self.assertEqual(pin, project)
        f = next((state / 'bridge-sessions').iterdir())
        for bad in (b'', b'\xc3', str(project)[:-2].encode()):   # empty; cut inside a multi-byte character; cut at an ASCII boundary (still an absolute path)
            f.write_bytes(bad)
            self.assertEqual(B.pinned_project(state, 'claude', 'sess', project), project)
            self.assertEqual(f.read_text(), str(project) + '\n')
        other = tmp() / 'other'
        self.assertEqual(B.pinned_project(state, 'claude', 'sess', other), project)  # a good pin still wins
        self.assertEqual([p.name for p in (state / 'bridge-sessions').iterdir()], [f.name])  # no temp file left

    def test_d8_a_failed_hook_leaves_a_line(self):  # base: exit 0, {} and nothing on disk
        def boom():
            raise RuntimeError('db locked')
        state, out = self._run((('Stop', ''),), boom)
        self.assertEqual(out, [(0, '{}')])
        rows = [json.loads(line) for line in (state / 'bridge-errors.jsonl').read_text().splitlines()]
        self.assertEqual([(r['error'], r['message']) for r in rows], [('RuntimeError', 'db locked')])


class SubrecallTest(unittest.TestCase):
    def test_d9_brief_skips_a_call_that_never_started(self):  # base: B's agent got A's brief (A's spawn was denied, its row stayed)
        import memrove_v3_subrecall as SR
        state = tmp()
        # Shapes: PreToolUse(Agent) carries tool_use_id + tool_input; SubagentStart carries only the common fields + agent_id/agent_type (hooks reference).
        # Transcript rows: shaped like a real parent transcript (assistant tool_use, then for a denied call a user tool_result with is_error), neutral text.
        for tid, text in (('toolu_A', 'BRIEF A: tune the grab popup'), ('toolu_B', 'BRIEF B: fix the docs index')):
            SR.stash(state, {'session_id': 's1', 'hook_event_name': 'PreToolUse', 'tool_name': 'Agent', 'tool_use_id': tid,
                             'tool_input': {'description': 'd', 'prompt': text, 'subagent_type': 'worker'}})
        use = lambda tid: {'type': 'assistant', 'message': {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': tid, 'name': 'Agent', 'input': {'prompt': 'x', 'subagent_type': 'worker'}}]}}
        denied = {'type': 'user', 'toolDenialKind': 'hook', 'message': {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'toolu_A', 'is_error': True, 'content': '<tool_use_error>denied: reason text</tool_use_error>'}]}}
        transcript = tmp() / 'parent.jsonl'
        transcript.write_text(''.join(json.dumps(r) + '\n' for r in (use('toolu_A'), denied, use('toolu_B'))))
        start = {'session_id': 's1', 'transcript_path': str(transcript), 'cwd': '/x', 'hook_event_name': 'SubagentStart', 'agent_id': 'a1', 'agent_type': 'worker'}
        self.assertTrue(SR.brief_of(state, start).startswith('BRIEF B'))
        self.assertEqual(SR.brief_of(state, start), '')  # A's row was dropped with the failed call, B's consumed

    def test_n6_error_row_on_line_one_of_a_short_transcript_is_seen(self):  # base: splitlines()[1:] dropped line 1 though the read began at byte 0
        import memrove_v3_subrecall as SR
        state = tmp()
        for tid, text in (('toolu_A', 'BRIEF A'), ('toolu_B', 'BRIEF B')):
            SR.stash(state, {'session_id': 's1', 'tool_use_id': tid, 'tool_input': {'prompt': text, 'subagent_type': 'worker'}})
        denied = {'type': 'user', 'message': {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'toolu_A', 'is_error': True, 'content': 'denied'}]}}
        transcript = tmp() / 'parent.jsonl'
        transcript.write_text(json.dumps(denied) + '\n')
        self.assertEqual(SR.brief_of(state, {'session_id': 's1', 'agent_type': 'worker', 'transcript_path': str(transcript)}), 'BRIEF B')

    def _stash(self, state, *briefs, kind='worker'):
        import memrove_v3_subrecall as SR
        for tid, text in briefs:
            SR.stash(state, {'session_id': 's1', 'tool_use_id': tid, 'tool_input': {'prompt': text, 'subagent_type': kind}})

    def _agent(self, root, agent_id, prompt):
        """The agent's own transcript, <dir of the parent transcript>/<session>/subagents/agent-<id>.jsonl; row 1 is the user prompt plus the block the harness appends (real shape, neutral text)."""
        f = root / 's1' / 'subagents' / ('agent-' + agent_id + '.jsonl')
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({'type': 'user', 'isSidechain': True, 'message': {'role': 'user', 'content': prompt + '\n\nextra block added by the harness'}}) + '\n')

    def test_n6b_several_live_briefs_serve_none_at_start_and_defer(self):  # base: the oldest brief was served, whoever the agent was
        import memrove_v3_jit as J
        import memrove_v3_subrecall as SR
        state = tmp()
        self._stash(state, ('toolu_A', 'BRIEF A'), ('toolu_B', 'BRIEF B'))
        start = {'session_id': 's1', 'agent_type': 'worker', 'agent_id': 'a1', 'cwd': str(tmp())}
        info = {}
        self.assertEqual(SR.brief_of(state, start, info), '')
        self.assertEqual(info, {'deferred': 2})
        with patch.object(SR, 'block', lambda *a, **k: 'Memory for this task: a hit'):
            self.assertNotIn('Memory for this task', J._recalled(start, str(state)))
        self.assertTrue(J._marker(str(state), 'a1').exists())
        self.assertEqual(len(SR._rows(Path(state) / 'agent-briefs.jsonl')), 2)  # both rows wait for their own agent

    def test_n6b_one_live_brief_is_served_at_start(self):
        import memrove_v3_subrecall as SR
        state = tmp()
        self._stash(state, ('toolu_A', 'BRIEF A'))
        self.assertEqual(SR.brief_of(state, {'session_id': 's1', 'agent_type': 'worker'}, info := {}), 'BRIEF A')
        self.assertEqual(info, {})

    def test_n6b_each_agent_gets_its_own_brief_once_with_a_denied_sibling_whose_error_is_not_written(self):  # base: C's agent got A's (denied) brief
        import memrove_v3_jit as J
        import memrove_v3_subrecall as SR
        state, root = tmp(), tmp()
        self._stash(state, ('toolu_A', 'BRIEF A denied'), ('toolu_B', 'BRIEF B tune the popup'), ('toolu_C', 'BRIEF C fix the index'))
        parent = root / 's1.jsonl'
        use = lambda tid: {'type': 'assistant', 'message': {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': tid, 'name': 'Agent', 'input': {'prompt': 'x'}}]}}
        parent.write_text(''.join(json.dumps(use(t)) + '\n' for t in ('toolu_A', 'toolu_B', 'toolu_C')))   # no error result for A yet
        prompts = {'ac': 'BRIEF C fix the index', 'ab': 'BRIEF B tune the popup'}   # C starts first
        got = {}
        with patch.object(SR, 'block', lambda state, brief, *a, **k: 'Memory for this task: ' + brief):
            for aid in ('ac', 'ab'):
                start = {'session_id': 's1', 'agent_type': 'worker', 'agent_id': aid, 'transcript_path': str(parent), 'cwd': str(tmp())}
                self.assertNotIn('BRIEF', J._recalled(start, str(state)))
                self._agent(root, aid, prompts[aid])   # the agent's own file appears only after its start hook
                pre = {'hook_event_name': 'PreToolUse', 'tool_name': 'Bash', 'session_id': 's1', 'agent_id': aid, 'transcript_path': str(parent), 'cwd': str(tmp())}
                got[aid] = J.handle(pre, str(state))['hookSpecificOutput']['additionalContext']
                self.assertIsNone(J.handle(pre, str(state)))  # once per agent
        self.assertIn('BRIEF C fix the index', got['ac'])
        self.assertNotIn('BRIEF B', got['ac'])
        self.assertIn('BRIEF B tune the popup', got['ab'])
        self.assertNotIn('BRIEF C', got['ab'])
        self.assertEqual([r['prompt'] for r in SR._rows(Path(state) / 'agent-briefs.jsonl')], ['BRIEF A denied'])  # the denied sibling's row is nobody's

    def test_n6b_a_deferred_agent_whose_prompt_matches_no_row_gets_nothing(self):
        import memrove_v3_jit as J
        import memrove_v3_subrecall as SR
        state, root = tmp(), tmp()
        self._stash(state, ('toolu_A', 'BRIEF A'), ('toolu_B', 'BRIEF B'))
        SR.defer(J._marker(str(state), 'ax'), 'worker')
        self._agent(root, 'ax', 'a prompt nobody stashed')
        pre = {'hook_event_name': 'PreToolUse', 'tool_name': 'Monitor', 'session_id': 's1', 'agent_id': 'ax', 'transcript_path': str(root / 's1.jsonl')}
        with patch.object(SR, 'block', lambda state, brief, *a, **k: 'Memory for this task: ' + brief):
            self.assertIsNone(J.handle(pre, str(state)))
        self.assertFalse(J._marker(str(state), 'ax').exists())  # the answer is final: no second try
        self.assertEqual(len(SR._rows(Path(state) / 'agent-briefs.jsonl')), 2)

    def test_n6b_a_transcript_not_there_yet_is_retried_on_the_next_call(self):
        import memrove_v3_jit as J
        import memrove_v3_subrecall as SR
        state, root = tmp(), tmp()
        self._stash(state, ('toolu_A', 'BRIEF A'), ('toolu_B', 'BRIEF B'))
        SR.defer(J._marker(str(state), 'ay'), 'worker')
        pre = {'hook_event_name': 'PreToolUse', 'tool_name': 'Bash', 'session_id': 's1', 'agent_id': 'ay', 'transcript_path': str(root / 's1.jsonl')}
        with patch.object(SR, 'block', lambda state, brief, *a, **k: 'Memory for this task: ' + brief):
            self.assertIsNone(J.handle(pre, str(state)))
            self.assertTrue(J._marker(str(state), 'ay').exists())
            self._agent(root, 'ay', 'BRIEF B')
            self.assertIn('BRIEF B', J.handle(pre, str(state))['hookSpecificOutput']['additionalContext'])

    def test_n6b_a_short_brief_that_starts_a_longer_one_does_not_take_its_row(self):
        import memrove_v3_subrecall as SR
        state, root = tmp(), tmp()
        self._stash(state, ('toolu_A', 'Fix the index'), ('toolu_B', 'Fix the index\nthen the popup'))
        self._agent(root, 'ab', 'Fix the index\nthen the popup')
        self.assertEqual(SR.deferred_brief(str(state), {'session_id': 's1', 'agent_id': 'ab', 'transcript_path': str(root / 's1.jsonl')}, 'worker'), 'Fix the index\nthen the popup')

    def test_n6b_two_parallel_first_calls_of_one_agent_deliver_the_brief_exactly_once(self):  # base: the row was consumed before the claim, 7 of 8 times nobody got it
        import memrove_v3_jit as J
        state, root = tmp(), tmp()
        self._stash(state, ('toolu_A', 'BRIEF A'), ('toolu_B', 'BRIEF B'))
        self._agent(root, 'ab', 'BRIEF B')
        marker = J._marker(str(state), 'ab')
        marker.parent.mkdir()
        marker.write_text('worker')
        (state / 'pre.json').write_text(json.dumps({'hook_event_name': 'PreToolUse', 'tool_name': 'Bash', 'session_id': 's1', 'agent_id': 'ab',
                                                    'transcript_path': str(root / 's1.jsonl'), 'cwd': str(tmp())}))
        code = ("import json, memrove_v3_jit as J, memrove_v3_subrecall as sr\n"
                "sr.block = lambda s, b, *a, **k: 'Memory for this task: ' + b\n"
                "import time\norig = sr.deferred_brief\n"
                "def slow(*a, **k):  # the call that matched is slow to finish; the others are not (the interleaving the claim must survive)\n"
                "    r = orig(*a, **k)\n    if r:\n        time.sleep(0.5)\n    return r\n"
                "sr.deferred_brief = slow\n#WAIT\n"
                "out = J.handle(json.load(open(sys.argv[1] + '/pre.json')), sys.argv[1])\n"
                "open(sys.argv[1] + '/out-' + sys.argv[2], 'w').write(json.dumps(out))")
        self.assertEqual({rc for rc, _ in parallel(code, state)}, {0})
        outs = [json.loads((state / ('out-%d' % i)).read_text()) for i in range(8)]
        got = [o for o in outs if o]
        self.assertEqual(len(got), 1)
        self.assertIn('BRIEF B', got[0]['hookSpecificOutput']['additionalContext'])
        import memrove_v3_subrecall as SR
        self.assertEqual([r['prompt'] for r in SR._rows(state / 'agent-briefs.jsonl')], ['BRIEF A'])
        self.assertEqual(sorted(p.name for p in marker.parent.iterdir()), [])  # claimed file and marker are gone

    def test_n6b_the_deferred_row_must_be_of_the_agents_type(self):  # base: two rows with one prompt, the first (a worker's) went to the coder
        import memrove_v3_jit as J
        import memrove_v3_subrecall as SR
        state, root = tmp(), tmp()
        self._stash(state, ('toolu_A', 'BRIEF SAME'), kind='worker')
        self._stash(state, ('toolu_B', 'BRIEF SAME'), kind='coder')
        self._agent(root, 'ac', 'BRIEF SAME')
        marker = J._marker(str(state), 'ac')
        marker.parent.mkdir()
        marker.write_text('coder')
        pre = {'hook_event_name': 'PreToolUse', 'tool_name': 'Bash', 'session_id': 's1', 'agent_id': 'ac', 'transcript_path': str(root / 's1.jsonl')}
        with patch.object(SR, 'block', lambda state, brief, *a, **k: 'Memory for this task: ' + brief):
            self.assertIn('BRIEF SAME', J.handle(pre, str(state))['hookSpecificOutput']['additionalContext'])
        self.assertEqual([r['type'] for r in SR._rows(Path(state) / 'agent-briefs.jsonl')], ['worker'])

    def test_n6b_a_marker_dir_that_cannot_be_made_still_sends_the_start_message(self):  # base: FileExistsError out of defer, the start message was ''
        import memrove_v3_jit as J
        import memrove_v3_subrecall as SR
        state = tmp()
        self._stash(state, ('toolu_A', 'BRIEF A'), ('toolu_B', 'BRIEF B'))
        (state / 'subrecall-deferred').write_text('in the way')
        start = {'session_id': 's1', 'agent_type': 'worker', 'agent_id': 'a1', 'cwd': str(tmp())}
        with patch('memrove_v3_rules.short_block', lambda *a, **k: 'STANDING RULE X'):
            self.assertIn('STANDING RULE X', J._recalled(start, str(state)))

    def test_d9_no_transcript_with_two_briefs_serves_none(self):
        import memrove_v3_subrecall as SR
        state = tmp()
        self._stash(state, ('toolu_A', 'BRIEF A'), ('toolu_B', 'BRIEF B'))
        self.assertEqual(SR.brief_of(state, {'session_id': 's1', 'agent_type': 'worker'}), '')


class Maintain2Test(unittest.TestCase):
    """State maintain 2 (docs/state/2026-12-13-state-maintain-ingest-2.md): K1-K6 and M5b. Each test fails on 2cb5ba3."""
    _stash = SubrecallTest._stash
    _agent = SubrecallTest._agent

    def _pre(self, root, aid, tool='Bash', **extra):
        return {'hook_event_name': 'PreToolUse', 'tool_name': tool, 'session_id': 's1', 'agent_id': aid, 'transcript_path': str(root / 's1.jsonl'), 'cwd': str(root), **extra}

    def _pending(self, state, root, aid='ab'):
        """Two live briefs of the agent's type, the agent's transcript written, its marker pending (what SubagentStart leaves)."""
        import memrove_v3_jit as J
        import memrove_v3_subrecall as SR
        self._stash(state, ('toolu_A', 'BRIEF A'), ('toolu_B', 'BRIEF B'))
        self._agent(root, aid, 'BRIEF B')
        SR.defer(J._marker(str(state), aid), 'worker')
        return J._marker(str(state), aid)

    def _rows(self, state):
        import memrove_v3_subrecall as SR
        return [r['prompt'] for r in SR._rows(Path(state) / 'agent-briefs.jsonl')]

    def test_k1_a_claim_left_by_a_killed_hook_goes_back_to_pending(self):  # base: .claimed stayed for ever, the agent never got its recall
        import memrove_v3_jit as J
        import memrove_v3_subrecall as SR
        state, root = tmp(), tmp()
        marker = self._pending(state, root)
        claimed = marker.with_name(marker.name + '.claimed')
        os.rename(marker, claimed)   # the hook claimed it and was killed before the put-back
        with patch.object(SR, 'block', lambda state, brief, *a, **k: 'Memory for this task: ' + brief):
            self.assertIsNone(J.handle(self._pre(root, 'ab'), str(state)))   # a fresh claim belongs to a live call: left alone
            self.assertTrue(claimed.exists())
            with patch.object(J, 'CLAIM_STALE', 0):   # the hook timeout has passed
                self.assertIn('BRIEF B', J.handle(self._pre(root, 'ab'), str(state))['hookSpecificOutput']['additionalContext'])
                self.assertIsNone(J.handle(self._pre(root, 'ab'), str(state)))   # once
        self.assertEqual(sorted(p.name for p in marker.parent.iterdir()), [])
        self.assertEqual(self._rows(state), ['BRIEF A'])

    def test_k1_k5_a_claim_older_than_the_stash_ttl_is_dropped(self):  # base: a 28 h old .claimed was never looked at
        import memrove_v3_jit as J
        state, root = tmp(), tmp()
        marker = self._pending(state, root)
        claimed = marker.with_name(marker.name + '.claimed')
        os.rename(marker, claimed)
        old = time.time() - 100000
        os.utime(claimed, (old, old))
        J.handle(self._pre(root, 'ab'), str(state))
        self.assertEqual(list(marker.parent.iterdir()), [])
        self.assertEqual(len(self._rows(state)), 2)   # nothing delivered, no row touched

    def test_k1_rename_sets_the_claim_time_on_this_filesystem(self):  # the stale-claim rule reads st_ctime of the renamed file
        d = tmp()
        (d / 'm').write_text('x')
        old = time.time() - 1000
        os.utime(d / 'm', (old, old))
        os.rename(d / 'm', d / 'm.claimed')
        self.assertLess(time.time() - (d / 'm.claimed').stat().st_ctime, 5)

    def test_k2_a_resumed_agent_takes_no_stash_row(self):  # base: X got Y's brief, Y got none
        import memrove_v3_subrecall as SR
        state, root = tmp(), tmp()
        self._stash(state, ('toolu_Y', 'BRIEF Y of a second agent waiting to start'), kind='coder')
        self._agent(root, 'agentX', 'original prompt of X')   # X ran before: its own file is there
        start = {'hook_event_name': 'SubagentStart', 'session_id': 's1', 'agent_type': 'coder', 'agent_id': 'agentX', 'transcript_path': str(root / 's1.jsonl')}
        self.assertEqual(SR.brief_of(state, start, info := {}), '')
        self.assertEqual(info, {})   # and no deferred marker either
        self.assertEqual(SR.brief_of(state, {**start, 'agent_id': 'agentY'}), 'BRIEF Y of a second agent waiting to start')   # Y, a fresh agent, still gets its row

    def test_k2_a_resumed_start_leaves_no_marker_and_every_row(self):  # base: X deferred again, its first call took a sibling's identical row
        import memrove_v3_jit as J
        state, root = tmp(), tmp()
        self._stash(state, ('toolu_1', 'REVIEW the diff'), ('toolu_2', 'REVIEW the diff'), kind='coder')
        self._agent(root, 'agentX', 'REVIEW the diff')
        J._recalled({'hook_event_name': 'SubagentStart', 'session_id': 's1', 'agent_type': 'coder', 'agent_id': 'agentX', 'transcript_path': str(root / 's1.jsonl'), 'cwd': str(root)}, str(state))
        self.assertFalse(J._marker(str(state), 'agentX').exists())
        self.assertEqual(len(self._rows(state)), 2)

    def test_k3_another_sessions_fan_out_does_not_evict_a_row(self):  # base: A1's row was cut, A2's start got the one row left
        import memrove_v3_subrecall as SR
        state = tmp()
        for t in ('A1', 'A2'):
            SR.stash(state, {'session_id': 'sA', 'tool_use_id': 'toolu_' + t, 'tool_input': {'prompt': t + ' brief', 'subagent_type': 'coder'}})
        for i in range(25):
            SR.stash(state, {'session_id': 'sB', 'tool_use_id': 'toolu_B%d' % i, 'tool_input': {'prompt': 'B brief %d' % i, 'subagent_type': 'reviewer'}})
        start = lambda aid: SR.brief_of(state, {'hook_event_name': 'SubagentStart', 'session_id': 'sA', 'agent_type': 'coder', 'agent_id': aid}, info := {})
        self.assertEqual(start('a1'), '')   # two live rows of A: deferred, never the wrong one
        self.assertEqual(sum(r.startswith('A') for r in self._rows(state)), 2)

    def test_k6_a_delivered_recall_still_stashes_the_childs_brief(self):  # base: handle returned the recall before the Agent stash
        import memrove_v3_jit as J
        import memrove_v3_subrecall as SR
        state, root = tmp(), tmp()
        self._pending(state, root)
        child = self._pre(root, 'ab', tool='Agent', tool_input={'prompt': 'CHILD brief', 'subagent_type': 'worker'}, tool_use_id='toolu_C')
        with patch.object(SR, 'block', lambda state, brief, *a, **k: 'Memory for this task: ' + brief):
            out = J.handle(child, str(state))
        self.assertIn('BRIEF B', out['hookSpecificOutput']['additionalContext'])
        self.assertEqual(self._rows(state), ['BRIEF A', 'CHILD brief'])

    def _text_and_repo_cards(self, vault):
        a = G.capture(vault, text='article text about demo ' * 8, title='Demo')
        b = G.capture(vault, url='https://github.com/octo/demo', why='r')
        return a, b

    def _repo_fetch(self):
        @SRC._staged
        def clone(ident, d):
            (d / 'README.md').write_text('repo')
            return SRC._finish(d, {'kind': 'repo', 'url': ident})
        return lambda v, route, ident, slug: clone(ident, SRC.snap_dir(v, slug))

    def _writer(self, vault):
        """A separate process that claims snap/demo for card A and then waits (a live but slow writer)."""
        code = ('import sys,os;sys.path.insert(0,%r);os.environ["MEMROVE_GRAB_NO_PROCESS"]="1"\nimport memrove_v3_grab as G\n'
                'G._snapshot_slug(sys.argv[1], "demo", sys.argv[2]);print("ready",flush=True);sys.stdin.read()' % SCRIPTS)
        return code

    @staticmethod
    def _reap(p):
        p.kill()
        p.wait()
        p.stdin.close()
        p.stdout.close()

    def test_k4_a_live_writers_old_claim_is_not_taken_over(self):  # base: the claim was 3601 s old, the repo replaced snap/demo under card A
        vault = tmp()
        a, b = self._text_and_repo_cards(vault)
        p = subprocess.Popen([sys.executable, '-c', self._writer(vault), str(vault), a['id']], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(p.stdout.readline().strip(), 'ready')
            claim = SRC.snap_dir(vault, 'demo') / G.SNAP_CLAIM
            old = time.time() - 3601
            os.utime(claim, (old, old))   # asleep or stopped for an hour, still alive
            G.process_card(vault, G.find_card(vault, b['id']), G.tools(), fetch=self._repo_fetch(), note=lambda t, s: None)
            self.assertEqual([c.name for c in SRC.snap_dir(vault, 'demo').iterdir()], [G.SNAP_CLAIM])   # A's dir is untouched
            self.assertEqual(G.find_card(vault, b['id'])['meta']['snapshot'], 'demo-2')
        finally:
            self._reap(p)

    def test_k4_a_second_run_of_the_same_card_never_empties_a_live_writers_dir(self):  # base 94a8ea2: the rerun emptied the dir and took the lock on a new .claim
        vault = tmp()
        a, _ = self._text_and_repo_cards(vault)
        p = subprocess.Popen([sys.executable, '-c', self._writer(vault), str(vault), a['id']], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(p.stdout.readline().strip(), 'ready')
            dest = SRC.snap_dir(vault, 'demo')
            (dest / 'page.md').write_text('writer so far')
            self.assertEqual(G._snapshot_slug(vault, 'demo', a['id']), 'demo-2')   # the live writer keeps demo
            self.assertEqual((dest / 'page.md').read_text(), 'writer so far')
            self.assertEqual((dest / G.SNAP_CLAIM).read_text(), a['id'])
            self.assertTrue(SRC.claimed(dest))
            SRC.release_claim(SRC.snap_dir(vault, 'demo-2'))
        finally:
            self._reap(p)
        self.assertFalse(SRC.claimed(dest))   # the writer died: its own card's rerun may take the dir again
        self.assertEqual(G._snapshot_slug(vault, 'demo', a['id']), 'demo')
        self.assertEqual([c.name for c in dest.iterdir()], [G.SNAP_CLAIM])
        SRC.release_claim(dest)

    def test_k4_hold_claim_on_a_held_claim_keeps_the_holders_card_id(self):  # base 94a8ea2: open("w") truncated it before the lock failed
        vault = tmp()
        a, _ = self._text_and_repo_cards(vault)
        p = subprocess.Popen([sys.executable, '-c', self._writer(vault), str(vault), a['id']], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(p.stdout.readline().strip(), 'ready')
            dest = SRC.snap_dir(vault, 'demo')
            with self.assertRaises(BlockingIOError):
                SRC.hold_claim(dest, 'other-card')
            self.assertEqual((dest / G.SNAP_CLAIM).read_text(), a['id'])
        finally:
            self._reap(p)

    def test_k4_a_killed_writers_claim_is_free_at_once(self):  # the OS drops the lock with the process: no wait for a TTL
        vault = tmp()
        a, b = self._text_and_repo_cards(vault)
        p = subprocess.Popen([sys.executable, '-c', self._writer(vault), str(vault), a['id']], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.assertEqual(p.stdout.readline().strip(), 'ready')
        self.assertTrue(SRC.claimed(SRC.snap_dir(vault, 'demo')))
        self._reap(p)
        self.assertFalse(SRC.claimed(SRC.snap_dir(vault, 'demo')))
        G.process_card(vault, G.find_card(vault, b['id']), G.tools(), fetch=self._repo_fetch(), note=lambda t, s: None)
        self.assertEqual(G.find_card(vault, b['id'])['meta']['snapshot'], 'demo')

    def test_k4_the_claim_is_held_until_snapshot_json_is_written(self):  # base: .claim was removed before SNAPSHOT.json, a repo could replace the dir in between
        vault = tmp()
        a, b = self._text_and_repo_cards(vault)
        seen = []
        real = SRC._finish

        def finish(dest, meta):
            seen.append(SRC.claimed(dest))
            return real(dest, meta)
        with patch.object(SRC, '_finish', finish):
            G.process_card(vault, G.find_card(vault, a['id']), G.tools())
        dest = SRC.snap_dir(vault, G.find_card(vault, a['id'])['meta']['snapshot'])
        self.assertEqual(seen, [True])
        self.assertFalse(SRC.claimed(dest))
        self.assertEqual(sorted(c.name for c in dest.iterdir()), ['SNAPSHOT.json', 'page.md'])
        self.assertEqual(json.loads((dest / 'SNAPSHOT.json').read_text())['files'], 1)   # the .claim is not counted

    def test_m5b_a_crash_in_the_archived_recapture_leaves_one_card(self):  # base: the card was in inbox and archive both
        vault = tmp()
        cid = GrabTest._processed_old_shown(self, vault)
        G.archive(vault)
        self.assertTrue((G.inbox(vault) / G.ARCHIVE / (cid + '.md')).exists())
        real = G.write_card

        def write_then_die(path, meta, body):   # killed right after the inbox copy is on disk
            real(path, meta, body)
            raise KeyboardInterrupt('killed here')
        with patch.object(G, 'write_card', write_then_die):
            with self.assertRaises(KeyboardInterrupt):
                G.capture(vault, url='https://github.com/octo/demo', why='again')
        copies = [p for p in (G.inbox(vault) / (cid + '.md'), G.inbox(vault) / G.ARCHIVE / (cid + '.md')) if p.exists()]
        self.assertEqual(len(copies), 1)
        self.assertEqual(G.capture(vault, url='https://github.com/octo/demo', why='third')['status'], 'existing_card_added')
        self.assertIn('third', G.find_card(vault, cid)['body'])


if __name__ == '__main__':
    unittest.main()
