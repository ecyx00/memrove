#!/usr/bin/env python3
"""Dashboard hide/erase state fixes (state audit 2026-12-15): backup rotation owed, an import running during an erase, an imports erase killed after its DELETE, the audit row's why, `ids: []`."""
import contextlib
import json
import os
import shutil
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.path.insert(0, str(ROOT / "tests"))
sys.dont_write_bytecode = True
import memrove_core  # noqa: E402
import memrove_v3_backup as backup  # noqa: E402
import memrove_v3_chatlog as chatlog  # noqa: E402
import memrove_v3_dashboard as dash  # noqa: E402
import memrove_v3_delete as delete  # noqa: E402
import memrove_v3_imports as imports  # noqa: E402
import v3_dashboard_test as vd  # noqa: E402


class Boom(BaseException):
    """not an Exception: delete._do does not catch it, so the audit row stays pending, like a kill"""


class Erase(vd.Dashboard):
    def setUp(self):
        super().setUp()
        self.home = Path(self.env["HOME"])
        self.core = memrove_core.Core(self.vault, self.state)

    def act(self, **b):
        return dash.act_chat(self.core, self.state, {"confirm": "erase", **b}, self.home)

    def holds(self, rel, needle):
        return any(needle.encode() in p.read_bytes() for p in (self.state / rel).parent.glob(Path(rel).name + "*") if p.is_file())

    def old_backup(self):
        old = self.state / "backups" / "20261201T000000000000000Z"
        shutil.copytree(self.state / "chatlog", old / "chatlog")
        return old

    def owed(self):
        d = self.state / backup.OWED
        return d.is_dir() and any(d.iterdir())

    def test_a_chat_log_erase_owes_a_backup_rotation(self):
        self.old_backup()
        self.assertFalse(self.owed())
        self.act(store="chatlog", src="claude", session="sess-a", mode="erase")
        self.assertTrue(self.owed(), "the older backup still holds the erased text and no rotation is owed")

    def test_an_imports_erase_owes_a_backup_rotation_and_a_hide_does_not(self):
        self.old_backup()
        self.act(store="imports", src="chatgpt", session="gpt-1", mode="hide")
        self.assertFalse(self.owed())   # a hide keeps the rows: nothing to rotate away
        self.act(store="imports", src="chatgpt", session="gpt-2", mode="erase")
        self.assertTrue(self.owed())

    def test_a_rotation_is_owed_even_when_a_step_fails(self):
        with mock.patch.object(chatlog, "erase", side_effect=OSError("busy")):
            with self.assertRaises(OSError):
                self.act(store="chatlog", src="claude", session="sess-a", mode="erase")
        self.assertTrue(self.owed())

    def test_an_import_running_during_an_erase_does_not_bring_the_row_back(self):
        m = {"ts": datetime(2025, 3, 1, tzinfo=timezone.utc), "kind": "user", "text": "a distinctive heron migration note for march", "k": "f:1", "project": "p"}
        during = {"erase": False}

        class Reader:
            NAME = "fake"

            def files(self, home):
                return [Path("/x/sessfake.jsonl")]

            def read(self_, path):
                if during["erase"]:   # the erase lands while the reader is still reading the export
                    self.act(store="imports", src="fake", session="sessfake", mode="erase")
                yield m
        with mock.patch.object(imports, "readers", lambda: {"fake": Reader()}):
            imports.run(self.state, self.home)
            self.assertEqual(len(self.xrows("src='fake'")[0]), 1)
            during["erase"] = True
            imports.run(self.state, self.home)
        rows, fts = self.xrows("src='fake'")
        self.assertEqual(rows, [])
        self.assertFalse(self.holds("chatlog/imports.db", "heron migration"))

    def test_a_hidden_but_kept_import_row_is_not_deleted_by_a_later_run(self):
        self.export()
        self.act(store="imports", src="chatgpt", session="conv-2", mode="hide")   # hide keeps the raw rows
        before = len(self.xrows("session='conv-2'")[0])
        self.export()
        self.assertEqual((before, len(self.xrows("session='conv-2'")[0])), (2, 2))

    def test_an_imports_erase_killed_after_its_commit_is_finished_by_a_rerun(self):
        real = imports._db

        class P:
            def __init__(s, db):
                s.db = db

            def execute(s, sql, *a):
                if "optimize" in sql:
                    raise Boom()
                return s.db.execute(sql, *a)

            def __getattr__(s, n):
                return getattr(s.db, n)
        with mock.patch.object(imports, "_db", lambda st: P(real(st))):
            with self.assertRaises(Boom):
                self.act(store="imports", src="chatgpt", session="gpt-2", mode="erase")
        self.assertEqual(self.xrows("session='gpt-2'")[0], [])   # the DELETE committed
        self.assertEqual([r["state"] for r in delete.rows(self.state)], ["pending"])
        shutil.rmtree(self.state / backup.OWED, ignore_errors=True)
        r = self.act(store="imports", src="chatgpt", session="gpt-2", mode="erase")   # the rerun finishes: no "no such messages"
        self.assertEqual(r["erased"], 0)
        self.assertEqual([x["state"] for x in delete.rows(self.state)], ["done", "done"])   # the old pending row is closed
        self.assertEqual(delete.counts(self.state)["by_state"], {"done": 2})
        self.assertTrue(self.owed())   # the finishing steps owe the rotation again
        with self.assertRaises(ValueError):   # a finished erase rerun again has nothing to do
            self.act(store="imports", src="chatgpt", session="gpt-2", mode="erase")

    def test_a_killed_chat_erase_rerun_closes_its_old_row(self):
        with mock.patch.object(chatlog, "erase", side_effect=OSError("busy")):
            with self.assertRaises(OSError):
                self.act(store="chatlog", src="claude", session="sess-a", mode="erase")
        self.assertEqual([x["state"] for x in delete.rows(self.state)], ["interrupted"])
        self.act(store="chatlog", src="claude", session="sess-a", mode="erase")
        self.assertEqual([x["state"] for x in delete.rows(self.state)], ["done", "done"])

    def test_the_audit_row_does_not_keep_the_erased_text(self):
        why = "erase the message 'call me on 0532 123 45 67 about the zebrafish thing' it is private"
        dash.erase_messages(self.core, self.state, ["0"], "erase", "owner", why, self.home)
        self.assertNotIn("zebrafish", json.dumps(delete.rows(self.state)))
        self.assertIn("withheld", delete.rows(self.state)[-1]["why"])
        self.act(store="imports", src="chatgpt", session="gpt-1", mode="hide", why="keep it away: my card is 4111 1111 1111 1111 and my id")   # imports too
        self.assertNotIn("4111 1111", json.dumps(delete.rows(self.state)))
        self.act(store="imports", src="chatgpt", session="gpt-2", mode="hide", why="noise")   # a why that quotes nothing stays
        self.assertEqual(delete.rows(self.state)[-1]["why"], "noise")

    def test_empty_ids_is_refused_and_never_the_whole_session(self):
        for store, src, ses in (("chatlog", "claude", "sess-a"), ("imports", "chatgpt", "gpt-1")):
            code, r = self.call("POST", "/api/chat/delete", {"store": store, "src": src, "session": ses, "ids": [], "mode": "erase", "confirm": "erase"})
            self.assertEqual(code, 400, r)
        self.assertEqual(len(self.xrows("session='gpt-1'")[0]), 2)
        self.assertIn("zebrafish", "".join(f.read_text() for f in (self.state / "chatlog/main").glob("*.jsonl")))
        self.assertEqual(delete.rows(self.state), [])


if __name__ == "__main__":
    unittest.main()
