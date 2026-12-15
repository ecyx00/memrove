#!/usr/bin/env python3
"""Lifecycle fixes (docs/state/2026-12-13-state-audit-lifecycle.md, docs/state/2026-12-12-close-supersedes.md): a closed or dropped record is never served as current,
an undone or restored record gets its graph back. One test per audit finding (the J2 revive one is in v3_llm_test.py, the Hypothesis machine in v3_lifecycle_machine_test.py).
Run: python3 tests/v3_lifecycle_test.py"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "template/.claude/scripts"))
sys.dont_write_bytecode = True
os.environ["MEMROVE_NO_LLM"] = "1"
os.environ["MEMROVE_MODELD_SOCK"] = "/nonexistent/modeld.sock"
import memrove_core as core  # noqa: E402
import memrove_v3_card as card  # noqa: E402
import memrove_v3_graph as graph  # noqa: E402
import memrove_v3_suspense as suspense  # noqa: E402
from memrove_v3_projections import update_record  # noqa: E402

AGENT = graph.provenance("agent:test", "agent")


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(prefix="lc-")
        self.addCleanup(t.cleanup)
        self.state, self.vault = Path(t.name) / "s", Path(t.name) / "v"
        self.vault.mkdir()
        self.c = core.Core(self.vault, self.state)

    def rec(self, text, kind="decision", **kw):
        return self.c.ingest({"kind": kind, "text": text, "why": "w", "project": "p", "valid_from": "2026-01-01", **kw})[0]["id"]

    def payload(self, rid):
        with self.c.store._connect() as db:
            return json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])

    def sql(self, q, *a):
        with self.c.store._connect() as db:
            return db.execute(q, a).fetchall()


class F1CardPushServesClosed(Base):
    def test_a_record_closed_by_valid_to_is_not_a_recent_decision(self):
        rid = self.rec("closed decision about the cache")
        with self.c.store._connect() as db:
            self.assertIn(rid, [r["id"] for r in card._recent(db, "p", "other-session", 5, None)])   # control: served while open
        self.c._patch(rid, "close", valid_to="2026-02-01")
        self.assertEqual(self.payload(rid)["status"], "active")   # a close sets valid_to, not the status (the live store has 27 such decision/rejected records)
        with self.c.store._connect() as db:
            got = [r["id"] for r in card._recent(db, "p", "other-session", 5, None)]
        self.assertNotIn(rid, got)


    def test_a_closed_handoff_card_is_not_pushed(self):   # card.block and _card_query read the newest card by the same filter
        self.c.sync.note_create("notes/captured/c1.md", "handoff", dict(id="c1", kind="card", project="p", status="active", valid_from="2026-01-01", did=["the cache work"]))
        self.assertIn("c1", card.block(self.c.sync.state, "p"))
        self.c._patch("c1", "close", valid_to="2026-02-01")
        self.assertEqual(card.block(self.c.sync.state, "p"), "")
        with self.c.store._connect() as db:
            self.assertEqual(card._card_query(db, "p", None), "")


class F2UndoLeavesSupersedesEdge(Base):
    def test_settle_undo_takes_back_the_replaces_edge(self):
        old, new = self.rec("old choice of the queue"), self.rec("new choice of the queue instead")
        suspense.settle(self.c.sync, new, old, "replaces")
        with self.c.store._connect() as db:
            self.c.sync._close_superseded(db)   # what every sync does
        self.assertEqual(self.sql("SELECT valid_to FROM graph_edges WHERE src=? AND dst=? AND type='supersedes' AND valid_to IS NULL", new, old), [(None,)])
        suspense.settle(self.c.sync, new, old, "undo")
        p = self.payload(old)
        self.assertIsNone(p.get("valid_to"))   # the old record is back
        with self.c.store._connect() as db:
            self.c.sync._close_superseded(db)
            graph.close_orphan_edges(db)
        self.assertEqual(self.sql("SELECT count(*) FROM graph_edges WHERE src=? AND dst=? AND type='supersedes' AND valid_to IS NULL", new, old), [(0,)],
                         "graph still says the new record replaced the old one, which the owner took back")


    def test_replace_sync_undo_sync_replace_again(self):   # the Hypothesis I3 counterexample, through the real sync, and the second replace after it
        old, new = self.rec("old choice of the queue"), self.rec("new choice of the queue instead")
        edge = lambda: self.sql("SELECT valid_to FROM graph_edges WHERE src=? AND dst=? AND type='supersedes'", new, old)
        suspense.settle(self.c.sync, new, old, "replaces")
        self.c.sync.sync()
        self.assertEqual(edge(), [(None,)])
        suspense.settle(self.c.sync, new, old, "undo")
        self.assertEqual(edge(), [], "the undo itself takes the edge back, no sync needed")
        self.c.sync.sync()
        self.assertEqual(edge(), [])
        suspense.settle(self.c.sync, new, old, "replaces")
        self.c.sync.sync()
        self.assertEqual(edge(), [(None,)], "a replace after an undo has its edge open again")

    def test_an_undo_beside_another_replacer_keeps_that_replacers_edge(self):
        old, a, b = self.rec("old choice of the queue"), self.rec("first choice of the queue instead"), self.rec("second choice of the queue instead")
        suspense.settle(self.c.sync, a, old, "replaces")
        with self.c.store._connect() as db:   # settle refuses a second live replacer; a hand edit of the note lists it
            db.execute("UPDATE records SET payload=json_set(payload,'$.supersedes',json_array(?)) WHERE id=?", (old, b))
        self.c.sync.sync()
        suspense.settle(self.c.sync, a, old, "undo")
        self.c.sync.sync()
        self.assertEqual(self.sql("SELECT src FROM graph_edges WHERE dst=? AND type='supersedes' AND valid_to IS NULL", old), [(b,)])


class F4LegacyBareStringSpread(Base):
    def test_remember_replaces_keeps_a_bare_string_superseded_by(self):
        import memrove_v3_context as context
        old, mid = self.rec("old a thing"), self.rec("mid a thing b")
        with self.c.store._connect() as db:   # source_missing: sync's own close skips it, so the writer in context.py is the one that stores superseded_by
            db.execute("UPDATE records SET payload=json_set(payload,'$.superseded_by',?,'$.status','source_missing') WHERE id=?", (mid, old))
        new = context.remember(self.c.sync, "decision", "new a thing c entirely", why="w", project="p", supersedes=[old])
        self.assertEqual(self.payload(old)["superseded_by"], [mid, new["id"]])

    def test_a_bare_string_superseded_by_survives_the_context_and_suspense_writers(self):
        old, mid, new = self.rec("old a thing"), self.rec("mid a thing b"), self.rec("new a thing c")
        with self.c.store._connect() as db:   # the shape reflect used to write (6ce40dd fixes _patch; stored rows and the two other writers are not)
            db.execute("UPDATE records SET payload=json_set(payload,'$.superseded_by',?) WHERE id=?", (mid, old))
        suspense.settle(self.c.sync, new, old, "replaces")
        self.assertEqual(self.payload(old)["superseded_by"], [mid, new])


class F5DroppedRecordReturnsWithoutItsEdges(unittest.TestCase):
    def test_a_file_that_goes_missing_and_comes_back_gets_back_the_agent_edge_it_lost(self):
        from memrove_v3_sync import SyncEngine, render
        import memrove_v3_docsearch as docsearch
        t = tempfile.TemporaryDirectory(prefix="lc5-")
        self.addCleanup(t.cleanup)
        vault, state = Path(t.name) / "v", Path(t.name) / "s"
        vault.mkdir()
        eng = SyncEngine(vault, state)
        p = mock.patch.object(docsearch, "repos", return_value=[])
        p.start()
        self.addCleanup(p.stop)

        def put(rid, text):
            path = vault / f"notes/observed/decision/{rid}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render({"id": rid, "kind": "decision", "project": "p", "status": "active", "valid_from": "2026-11-05"}, text + "\n"), encoding="utf-8")
            return path
        a, b = put("d0", "Use the zebrafish queue for ingestion"), put("d1", "Paint the bike shed green")
        eng.sync()
        with eng.store._connect() as db:
            graph.add_edge(db, "d0", "d1", "rests_on", "w", AGENT)
        text = a.read_text()
        a.unlink()   # a branch switch, an editor save that moved the file
        eng.sync()
        a.write_text(text)
        eng.sync()
        with eng.store._connect() as db:
            row = db.execute("SELECT valid_to FROM graph_edges WHERE src='d0' AND dst='d1' AND type='rests_on'").fetchone()
            logged = db.execute("SELECT count(*) FROM record_closes WHERE rid='d0'").fetchone()[0]
        self.assertEqual((row, logged), ((None,), 1), f"edge {row}, record_closes rows {logged}: drop_record(hard=False) closes the edge at now() and logs nothing, so reopen_edges has nothing to reopen")


class F6StatusCloseIsDeferred(Base):
    def test_a_retired_record_has_no_open_edge_in_the_same_write(self):
        a, b = self.rec("decision about alpha queue"), self.rec("decision about bravo cache")
        with self.c.store._connect() as db:
            graph.add_edge(db, a, b, "rests_on", "w", AGENT)
        update_record(self.c.sync, a, {"status": "retired", "weight": 0.0})   # decay and J1 write status this way: no valid_to, so close_record is not called
        self.assertEqual(self.sql("SELECT count(*) FROM graph_edges WHERE (src=? OR dst=?) AND valid_to IS NULL", a, a), [(0,)],
                         "the edge stays open (and no record_closes row) until the next sync's close_dead_edges")


class F7ClosedByDeadReplacer(Base):
    def test_a_record_is_not_closed_for_a_replacer_that_was_never_servable(self):
        for status, closes in (("dropped_llm", False), ("rejected", False), ("superseded", True)):   # a superseded replacer (A<-B<-C) still holds A closed
            with self.subTest(status):
                old, new = self.rec(f"old a thing about the cache {status}"), self.rec(f"new a thing about the cache {status}")
                with self.c.store._connect() as db:
                    db.execute("UPDATE records SET payload=json_set(payload,'$.supersedes',json_array(?),'$.status',?) WHERE id=?", (old, status, new))
                    self.c.sync._close_superseded(db)
                self.assertEqual(self.payload(old).get("valid_to") is not None, closes, "closed for a replacer no reader serves" if not closes else "a chain link stopped closing")


class F8TombstoneHidesReplacement(Base):
    def test_a_replacement_after_unrelated_still_shows_in_the_graph(self):
        old, new = self.rec("old choice of the queue"), self.rec("new choice of the queue instead")
        suspense.settle(self.c.sync, new, old, "unrelated")
        suspense.settle(self.c.sync, new, old, "replaces")
        with self.c.store._connect() as db:
            self.c.sync._close_superseded(db)
        self.assertIsNotNone(self.payload(old).get("valid_to"))   # the old record is closed
        self.assertEqual(self.sql("SELECT count(*) FROM graph_edges WHERE src=? AND dst=? AND type='supersedes' AND valid_to IS NULL", new, old), [(1,)],
                         "closed as replaced, but no edge says by what (declare_supersedes returns 'tombstoned')")



if __name__ == "__main__":
    unittest.main()
