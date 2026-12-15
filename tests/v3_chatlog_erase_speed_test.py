#!/usr/bin/env python3
"""chatlog.erase on a whole source: cost grows with lines + ids, not lines x ids (diff-review-35)."""
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "template/.claude/scripts"))
sys.dont_write_bytecode = True
import memrove_v3_chatlog as chatlog  # noqa: E402


class EraseSpeed(unittest.TestCase):
    def test_erasing_many_ids_is_linear(self):
        with tempfile.TemporaryDirectory() as d:
            state = Path(d)
            n = 20000
            chatlog.append(state, [{"kind": "user", "text": f"message number {i} with some words", "date": "2026-10-07T10:00:00+00:00", "src": "claude", "sid": f"s{i // 50}", "k": f"c:{i}"} for i in range(n)])
            ids = set(range(0, n, 2))
            chatlog.hide(state, chat=ids)
            t = time.monotonic()
            blanked = chatlog.erase(state, ids)
            took = time.monotonic() - t
            self.assertEqual(blanked, len(ids))
            self.assertLess(took, 5.0, f"erase of {len(ids)} ids over {n} lines took {took:.1f} s")


if __name__ == "__main__":
    unittest.main()
