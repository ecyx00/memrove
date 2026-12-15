#!/usr/bin/env python3
"""Install open items: a backfill never locks vectors.sqlite3 for its whole run; a broken L2 daemon is named by doctor and the session start.
Temp dirs only; the daemon python is a stub script, the embed call a patched one."""
import array
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'template/.claude/scripts'))
sys.dont_write_bytecode = True
os.environ['MEMROVE_MODELD_SOCK'] = '/nonexistent/modeld.sock'
import memrove_v3_embed as emb  # noqa: E402
import memrove_v3_health as health  # noqa: E402
import memrove_v3_hook as hook  # noqa: E402


class SlowEmbedder:
    """768-d vectors (3 KB each), a little latency per batch like the daemon."""
    name, dim, titled = 'fake-768', 768, False

    def embed(self, texts):
        time.sleep(0.02)
        return [array.array('f', [1.0 + len(t) % 5] * 768) for t in texts]


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='oi-', dir=os.environ.get('TMPDIR')))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.state = self.tmp / 'state'
        self.state.mkdir()


class BackfillLock(Tmp):
    def test_a_reader_is_answered_within_half_a_second_while_a_backfill_runs(self):
        recs = lambda a, b: [(f'r{i}', {'text': f'record number {i} about thing {i * 7}'}) for i in range(a, b)]
        emb.VecStore(self.state).refresh(recs(0, 20), SlowEmbedder())  # what the live reader already has
        worker = threading.Thread(target=lambda: emb.VecStore(self.state).refresh(recs(0, 1500), SlowEmbedder()))  # ~4.5 MB of new vectors: past SQLite's 2 MB page cache
        worker.start()
        seen = []
        while worker.is_alive():
            t0 = time.monotonic()
            got = emb.VecStore(self.state, readonly=True).load(SlowEmbedder.name)  # subrecall._dense does exactly this
            seen.append((time.monotonic() - t0, len(got)))
            time.sleep(0.01)
        worker.join()
        self.assertGreater(len(seen), 5)
        self.assertLess(max(t for t, _ in seen), 0.5, seen)
        self.assertTrue(all(n >= 20 for _, n in seen), seen)  # a locked store answers {} after its timeout
        self.assertEqual(len(emb.VecStore(self.state, readonly=True).load(SlowEmbedder.name)), 1500)


class L2Doctor(Tmp):
    def config(self, **kw):
        (self.state / 'recall-config.json').write_text(json.dumps({'cascade': True, 'embedder': 'ngram', **kw}))

    def stub_python(self, code):
        p = self.tmp / 'python'
        p.write_text(f'#!/bin/sh\nexit {code}\n')
        p.chmod(0o755)
        return str(p)

    def test_off_cascade_is_silent(self):
        (self.state / 'recall-config.json').write_text(json.dumps({'cascade': False, 'daemon_python': '/nonexistent/python'}))
        self.assertEqual(health.report(self.state)['signals'], [])

    def test_missing_daemon_python_is_named_by_doctor_and_session_start(self):
        self.config(daemon_python=str(self.tmp / 'gone' / 'python'))
        self.assertTrue([s for s in health.report(self.state)['signals'] if 'python missing' in s])
        self.assertIn('python missing', hook.health_warning(self.state))

    def test_a_python_without_mlx_is_named(self):
        self.config(daemon_python=self.stub_python(1))
        self.assertTrue([s for s in health.report(self.state)['signals'] if 'cannot import mlx' in s])

    def test_a_failed_embed_call_is_named(self):
        self.config(daemon_python=self.stub_python(0))
        with mock.patch.object(emb, 'ensure_daemon', return_value=True), mock.patch.object(emb.DaemonEmbedder, 'embed', side_effect=OSError('embed daemon unavailable')):
            sigs = health.report(self.state)['signals']
        self.assertTrue([s for s in sigs if 'embed call failed' in s], sigs)

    def test_a_working_daemon_is_silent(self):
        self.config(daemon_python=self.stub_python(0))
        with mock.patch.object(emb, 'ensure_daemon', return_value=True), mock.patch.object(emb.DaemonEmbedder, 'embed', return_value=[[0.0]]):
            self.assertEqual(health.report(self.state)['signals'], [])

    def test_the_embed_job_leaves_a_status_that_session_start_shows_and_a_success_clears(self):
        self.config(daemon_python=self.stub_python(0))
        import memrove_v3_recall as recall
        with mock.patch.object(recall, '_load', return_value=[]), mock.patch.object(recall, 'StateStore'), mock.patch.object(emb, 'ensure_daemon', return_value=False):
            emb.refresh(str(self.state))
        self.assertIn('daemon did not start', hook.health_warning(self.state))
        with mock.patch.object(recall, '_load', return_value=[]), mock.patch.object(recall, 'StateStore'), mock.patch.object(emb, 'ensure_daemon', return_value=True), \
                mock.patch.object(emb, 'owner_messages', return_value=[]), mock.patch.object(emb, '_search_only', return_value=[]), mock.patch.object(emb.DaemonEmbedder, 'embed', return_value=[]):
            emb.refresh(str(self.state))
        self.assertEqual(hook.health_warning(self.state), '')


if __name__ == '__main__':
    unittest.main()
