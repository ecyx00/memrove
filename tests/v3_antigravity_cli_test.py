#!/usr/bin/env python3
"""Antigravity CLI reader: owner conversations become chat rows, program runs are left out and counted, a re-read adds 0.
Step layout copied from a real conversation DB (field numbers only; all text here is made up)."""
import gzip
import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'template/.claude/scripts'))
sys.dont_write_bytecode = True
import memrove_v3_imports as imports  # noqa: E402
import memrove_v3_reader_antigravity_cli as agy  # noqa: E402

T0 = 1795372027   # 2026-11-22


def vi(n):
    out = b""
    while True:
        out += bytes([n & 0x7F | (0x80 if n > 0x7F else 0)])
        n >>= 7
        if not n:
            return out


def fld(num, val):
    if isinstance(val, int):
        return vi(num << 3) + vi(val)
    val = val.encode() if isinstance(val, str) else val
    return vi(num << 3 | 2) + vi(len(val)) + val


def user(t, text, folder):
    return fld(1, 14) + fld(5, fld(1, fld(1, t) + fld(2, 361506000))) + fld(
        19, fld(2, "/plan " + text) + fld(3, fld(2, fld(27, b"x"))) + fld(3, fld(1, text)) + fld(12, fld(1, fld(1, 1)) + fld(12, folder)))


def answer(t, text, tool=False):
    return fld(1, 15) + fld(5, fld(1, fld(1, t) + fld(2, 1))) + fld(20, fld(1, text) + (fld(7, fld(1, "call_1")) if tool else b""))


def make_db(home, cid, steps):
    d = home / ".gemini/antigravity-cli/conversations"
    d.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(d / f"{cid}.db")
    db.execute("CREATE TABLE steps(idx integer PRIMARY KEY, step_type integer NOT NULL DEFAULT 0, step_payload blob)")
    db.executemany("INSERT INTO steps VALUES (?,?,?)", [(i, typ, payload) for i, (payload, typ) in enumerate(steps)])
    db.commit()
    db.close()


def two_turns(folder, t=T0):
    return [(user(t, "what is a bloom filter", folder), 14), (answer(t + 1, "checking", tool=True), 15), (answer(t + 2, "A bloom filter is a set sketch."), 15),
            (user(t + 60, "and its false positive rate", folder), 14), (answer(t + 62, "It grows with fill ratio."), 15)]


class AntigravityCli(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home, self.state = Path(tmp.name) / "home", Path(tmp.name) / "state"
        agy._LEDGER.clear()

    def rows(self):
        return sqlite3.connect(self.state / "chatlog/imports.db").execute("SELECT src, date, kind, text FROM x ORDER BY date, kind DESC").fetchall()

    def run_import(self, **kw):
        return imports.run(self.state, self.home, only="antigravity-cli", **kw)["antigravity-cli"]

    def test_interactive_conversation_becomes_chat_rows_and_a_reread_adds_nothing(self):
        make_db(self.home, "c-own", two_turns("file:///Users/ann/notes"))
        first = self.run_import()
        self.assertEqual((first["added"], first["interactive"]), (4, 1))   # 2 user turns + 2 final answers; the tool narration stays out (lean)
        rows = self.rows()
        self.assertEqual([(r[0], r[2], r[3]) for r in rows][0], ("antigravity-cli", "user", "what is a bloom filter"))
        self.assertEqual(rows[0][1], datetime.fromtimestamp(T0).astimezone().isoformat(timespec="seconds"))
        self.assertEqual({r[2] for r in rows}, {"user", "agent"})
        self.assertEqual(self.run_import()["added"], 0)

    def test_program_runs_are_left_out_and_counted(self):
        make_db(self.home, "c-tmp", two_turns("file:///private/var/folders/ab/T/tmp.x"))   # temp workspace, would pass the 2-user rule
        make_db(self.home, "c-ledger", two_turns("file:///Users/ann/proj", T0 + 1000))
        ledger = self.home / ".cache/xrun/ledger.jsonl"
        ledger.parent.mkdir(parents=True)
        end = datetime.fromtimestamp(T0 + 1000 + 40).isoformat(timespec="seconds")
        ledger.write_text(json.dumps({"ts": end, "cli": "agy", "seconds": 40.0, "prompt_bytes": 23}) + "\n")
        make_db(self.home, "c-one", [(user(T0 + 5000, "a single prompt", "file:///Users/ann/proj"), 14), (answer(T0 + 5001, "done"), 15)])
        out = self.run_import()
        self.assertEqual((out["added"], out["program_tmpdir"], out["program_ledger"], out["unclassified"], out.get("interactive", 0)), (0, 1, 1, 1, 0))
        self.assertEqual(self.rows(), [])

    def test_archive_is_read_under_the_same_rule(self):
        d = self.home / ".gemini/antigravity-cli"
        d.mkdir(parents=True)
        step = lambda i, t, *texts: {"idx": i, "type": t, "texts": list(texts)}   # shape of conversations-text-*.jsonl.gz rows
        convs = [{"conversation": "a-own", "mtime": float(T0), "steps": [step(0, 14, "L\n$id", "what is a trie"), step(1, 15, "A prefix tree."), step(2, 14, "and a radix tree"), step(3, 15, "A compressed trie.")]},
                 {"conversation": "a-prog", "mtime": float(T0), "steps": [step(0, 14, "bKfile:///private/var/folders/ab/T/tmp.x", "x"), step(1, 14, "y")]}]
        with gzip.open(d / "conversations-text-20261122.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(c) + "\n" for c in convs)
        out = self.run_import()
        self.assertEqual((out["interactive"], out["program_tmpdir"], out["added"]), (1, 1, 4))
        self.assertEqual(self.run_import()["added"], 0)


    def test_review_fixes_tmp_mention_broken_file_and_archive_narration(self):
        d = self.home / ".gemini/antigravity-cli"
        (d / "conversations").mkdir(parents=True)
        (d / "conversations" / "broken.db").write_bytes(b"not a database")   # a broken file is counted, never stops the import
        step = lambda i, t, *texts: {"idx": i, "type": t, "texts": list(texts)}
        convs = [{"conversation": "a-own", "mtime": float(T0), "steps": [step(0, 14, "bKfile:///Users/ann/proj", "where do temp files go"),
                  step(1, 15, "Let me look."), step(2, 15, "They go to file:///tmp/x."), step(3, 14, "thanks"), step(4, 15, "You are welcome.")]}]
        with gzip.open(d / "conversations-text-20261128.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(c) + "\n" for c in convs)
        out = self.run_import()
        self.assertEqual((out["interactive"], out["unreadable"]), (1, 1))   # a later /tmp mention leaves a chat a chat
        self.assertNotIn("Let me look.", [r[-1] for r in self.rows()])   # narration before the final answer is not final


if __name__ == '__main__':
    unittest.main()
