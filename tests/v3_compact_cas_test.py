#!/usr/bin/env python3
"""Compact's compare-and-swap: an edit of the live file that lands before the live write (not only during the archive write) is kept."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'template/.claude/scripts'))
sys.dont_write_bytecode = True
import memrove_v3_compact as cp  # noqa: E402

NEW = '### 2026-12-12 09:00 concurrent card\n- did: a decision written while compaction ran\n\n'


class CompactCas(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.v = Path(tmp.name).resolve()
        self.state = self.v / '.state'
        self.state.mkdir()
        d = self.v / '🔮 850-Companion'
        d.mkdir()
        self.live = d / 'Last-Session.md'
        self.cards = '# Last session\n\n' + ''.join(f'### 2026-10-{n:02d} 10:00 session {n}\n- did: ' + 'x' * 300 + '\n\n' for n in range(28, 0, -1))
        self.live.write_text(self.cards)
        (d / 'Threads.md').write_text('# Threads\n')
        self.archives = lambda: list((d / 'Archive').glob('Last-Session-*.md'))

    def race(self, when):
        real = cp._write
        live = self.live

        def racing(path, text, *expect):
            if (Path(path) == live) == (when == 'live'):  # 'live': just before the live write; 'archive': during the archive write
                live.write_text(live.read_text() + NEW)
            return real(path, text, *expect)
        return mock.patch.object(cp, '_write', racing)

    def test_edit_before_the_live_write_is_kept_and_nothing_moves(self):
        with self.race('live'):
            r = cp.compact(self.v, self.state)
        self.assertEqual(r['files']['Last-Session.md']['status'], 'conflict')
        self.assertIn('concurrent card', self.live.read_text())
        self.assertFalse(any('concurrent card' in a.read_text() for a in self.archives()))
        self.assertEqual([a for a in self.archives() if 'characters moved' in a.read_text()], [])  # the archive returned to its previous bytes

    def test_edit_during_the_archive_write_is_still_caught(self):
        with self.race('archive'):
            r = cp.compact(self.v, self.state)
        self.assertEqual(r['files']['Last-Session.md']['status'], 'conflict')
        self.assertIn('concurrent card', self.live.read_text())

    def test_raise_after_the_archive_write_rolls_the_archive_back(self):   # F1: the entry stayed in both files and every rerun archived it again
        real = cp._write
        live = self.live

        def failing(path, text, *expect):
            if Path(path) == live:
                raise PermissionError('companion directory refuses a temp file')
            return real(path, text, *expect)
        with mock.patch.object(cp, '_write', failing), self.assertRaises(PermissionError):
            cp.compact(self.v, self.state)
        self.assertEqual([a for a in self.archives() if 'characters moved' in a.read_text()], [])
        self.assertEqual(self.live.read_text(), self.cards)
        self.assertEqual(cp.compact(self.v, self.state)['files']['Last-Session.md']['status'], 'compacted')
        marker = '### 2026-10-01 10:00 session 1'
        self.assertEqual(sum(a.read_text().count(marker) for a in self.archives()) + self.live.read_text().count(marker), 1)

    def test_no_race_compacts(self):
        r = cp.compact(self.v, self.state)
        self.assertEqual(r['files']['Last-Session.md']['status'], 'compacted')
        self.assertLess(len(self.live.read_text()), len(self.cards))


if __name__ == '__main__':
    unittest.main()
