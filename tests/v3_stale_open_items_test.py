"""The two cases the second stale maintain audit showed breaking (docs/state/2026-12-13-state-maintain-stale-2.md): a stale merge whose
predecessor ended under another merge, and a regenerate over a predecessor the owner's edit closed. The audit's sequence check runs on this tree."""
import os, subprocess, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / 'tests/checks/stale_open_items_check.py'   # copy of the audit's check script: docs/evidence is not published


class OpenItems(unittest.TestCase):
    def run_check(self, mode, **env):
        e = dict(os.environ, REPO=str(ROOT), PYTHONDONTWRITEBYTECODE='1', **env)
        p = subprocess.run([sys.executable, str(CHECK), mode], env=e, capture_output=True, text=True, timeout=300)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])

    def test_merge_over_a_predecessor_closed_by_another_merge_is_kept(self):
        self.run_check('endmerge')

    def test_merge_over_a_predecessor_closed_by_another_merge_varied_wording(self):
        self.run_check('endmerge', VARY='1')

    def test_merge_over_a_predecessor_the_owner_closed_is_kept(self):
        self.run_check('ownerclose')


if __name__ == '__main__':
    unittest.main()
