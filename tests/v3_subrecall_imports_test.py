#!/usr/bin/env python3
"""Subagent recall reads the imported chats (ChatGPT, Cursor, NotebookLM, ... = imports.db, ids x-...) as well as the chat log, in the bm25 lane, the dense lane,
the selector shortlist and the EG2 vector build; a hard-forgotten import comes back through none of them. (State audit D1, check c5.)"""
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "template/.claude/scripts"
sys.path.insert(0, str(SCRIPTS))
sys.dont_write_bytecode = True
import memrove_v3_chatlog as CL  # noqa: E402
import memrove_v3_chatsearch as cs  # noqa: E402
import memrove_v3_embed as emb  # noqa: E402
import memrove_v3_imports as IM  # noqa: E402
import memrove_v3_selector as sel  # noqa: E402
import memrove_v3_subrecall as SR  # noqa: E402

BRIEF = "zorblax exporter timestamps ordering"
CURSOR = "zorblax exporter: keep timestamps and ordering in utf-8 files, never drop the sequence number"
FORGOTTEN = "zorblax exporter: the timestamps and ordering of the second export must stay stable too"
VEC = {"msg:x-1": [1.0, 0.0], "msg:x-2": [1.0, 0.0], "msg:0": [0.0, 1.0]}


def make_state():
    """A chat log with one claude message and an imports.db written by the importer's own schema (IM._db): x-1 stays, x-2 gets forgotten."""
    st = Path(tempfile.mkdtemp(prefix="subrecall-imports-"))
    CL.append(st, [{"kind": "user", "text": "we decided the zorblax exporter must keep the original timestamps and ordering", "date": "2026-11-01", "src": "claude"}])
    cs.sync(st)
    imp = IM._db(st)
    for n, (xid, text) in enumerate((("x-1", CURSOR), ("x-2", FORGOTTEN)), 1):
        imp.execute("INSERT INTO x(id, src, session, project, date, kind, text) VALUES (?,?,?,?,?,?,?)", (xid, "cursor", "s1", "p", "2026-04-0%d" % n, "user", text))
        imp.execute("INSERT INTO xfts(rowid, folded) VALUES (?, ?)", (n, cs.index_text(text)))
    imp.execute("INSERT INTO x(id, src, session, project, date, kind, text) VALUES ('x-3','cursor','s1','p','2026-04-03','agent',?)", ("zorblax exporter timestamps ordering agent answer",))
    imp.execute("INSERT INTO xfts(rowid, folded) VALUES (3, ?)", (cs.index_text("zorblax exporter timestamps ordering agent answer"),))
    imp.commit()
    imp.close()
    sqlite3.connect(st / "memory.sqlite3").executescript("CREATE TABLE records(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    sqlite3.connect(st / "ideacards.sqlite3").executescript("CREATE TABLE cards(id INTEGER PRIMARY KEY, card TEXT)")
    return st


def dense_ids(st):
    """The ids the dense lane returns, with a fake daemon (query vector [1, 0]) and fake EG2 vectors VEC."""
    with mock.patch.object(emb, "DaemonEmbedder") as D, mock.patch.object(emb.VecStore, "load", return_value=VEC):
        D.name = "eg2"
        D.return_value.embed_query.return_value = [[1.0, 0.0]]
        return [row[0] for _, row in SR._dense(st, BRIEF)]


def lexical_ids(st):
    with mock.patch.object(SR, "_dense", side_effect=OSError("daemon down")):   # the bm25 fallback, whatever daemon runs on this machine
        return [c["id"] for c in SR.candidates(st, BRIEF)]


class ImportsLaneTest(unittest.TestCase):
    def setUp(self):
        self.st = make_state()

    def test_c5_cursor_message_is_in_subagent_recall(self):   # the audit's check: failed on f5ed730 (only msg:0 came back)
        got = lexical_ids(self.st)
        self.assertIn("msg:x-1", got)
        self.assertIn("msg:0", got)
        self.assertNotIn("msg:x-3", got)   # an agent turn is not the owner's words

    def test_a_query_only_an_import_matches_finds_it_lexically(self):
        with mock.patch.object(SR, "_dense", side_effect=OSError("daemon down")):
            got = [c["id"] for c in SR.candidates(self.st, "sequence number utf-8 files")]
        self.assertEqual(got, ["msg:x-1"])

    def test_dense_lane_returns_the_import(self):
        self.assertEqual(sorted(dense_ids(self.st)), ["x-1", "x-2"])
        with mock.patch.object(emb, "DaemonEmbedder") as D, mock.patch.object(emb.VecStore, "load", return_value=VEC):
            D.name = "eg2"
            D.return_value.embed_query.return_value = [[1.0, 0.0]]
            got = [c["id"] for c in SR.candidates(self.st, BRIEF)]
        self.assertIn("msg:x-1", got)

    def test_forgotten_import_does_not_come_back(self):
        CL.hide(self.st, imports=["x-2"])
        self.assertNotIn("msg:x-2", lexical_ids(self.st))
        self.assertEqual(dense_ids(self.st), ["x-1"])   # its vector is still in the store until the next refresh prunes it
        self.assertEqual([i["id"] for i in SR.from_picks(self.st, ["mx-2", "mx-1"])], ["msg:x-1"])
        self.assertNotIn("msg:x-2", [k for k, _ in emb.owner_messages(self.st)])   # the next refresh drops its vector
        with mock.patch.object(emb, "DaemonEmbedder") as D, mock.patch.object(emb.VecStore, "load", return_value=VEC), \
                mock.patch("memrove_v3_ideacards.search_cards", return_value=[]):
            D.name = "eg2"
            D.return_value.embed_query.return_value = [[1.0, 0.0]]
            lines, items = sel.shortlist(self.st, BRIEF)
        self.assertIn("mx-1", items)
        self.assertNotIn("mx-2", items)

    def test_vectors_are_built_for_owner_imports_only(self):
        keys = [k for k, _ in emb.owner_messages(self.st)]
        self.assertIn("msg:x-1", keys)
        self.assertNotIn("msg:x-3", keys)   # agent turn

    def test_selector_pick_of_an_import_is_shown(self):
        out = SR.from_picks(self.st, ["mx-1"])
        self.assertEqual((out[0]["id"], out[0]["user"], out[0]["date"]), ("msg:x-1", True, "2026-04-01"))

    def test_without_imports_db_nothing_changes(self):
        (CL.root(self.st) / "imports.db").unlink()
        self.assertEqual(lexical_ids(self.st), ["msg:0"])


if __name__ == "__main__":
    unittest.main()
