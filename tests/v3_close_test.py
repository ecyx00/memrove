#!/usr/bin/env python3
"""Record lifecycle (docs/state/2026-12-12-close-supersedes.md): one close function, the cause of a close, one non-servable status list, compare-and-set status writes,
the supersedes repair and the demotion of model-typed edges.
Run: PYTHONPATH=template/.claude/scripts python3 tests/v3_close_test.py"""
import json
import os
import re
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "template/.claude/scripts"
sys.path.insert(0, str(SCRIPTS))
sys.dont_write_bytecode = True
os.environ["MEMROVE_NO_LLM"] = "1"
os.environ["MEMROVE_MODELD_SOCK"] = "/nonexistent/modeld.sock"
import memrove_core as core  # noqa: E402
import memrove_v3_card as card  # noqa: E402
import memrove_v3_context as context  # noqa: E402
import memrove_v3_graph as graph  # noqa: E402
import memrove_v3_recall as recall  # noqa: E402
import memrove_v3_rules as rules  # noqa: E402
import memrove_v3_topics as topics  # noqa: E402
from memrove_v3_kinds import NON_SERVABLE  # noqa: E402
from memrove_v3_projections import update_record  # noqa: E402
from memrove_v3_sync import SyncEngine  # noqa: E402

AGENT = graph.provenance("agent:test", "agent")
MODEL = graph.provenance("job:j5", "model", job="j5")


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(prefix="close-")
        self.addCleanup(t.cleanup)
        self.state, self.vault = Path(t.name) / "s", Path(t.name) / "v"
        self.vault.mkdir()
        self.c = core.Core(self.vault, self.state)

    def rec(self, text, kind="decision", **kw):
        return self.c.ingest({"kind": kind, "text": text, "why": "w", "project": "p", "valid_from": "2026-01-01", **kw})[0]["id"]

    def payload(self, rid):
        with self.c.store._connect() as db:
            return json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])

    def assertClosed(self, rid, before, valid_to):
        """valid_to and the full-time invalid_recorded_at are stamped and the revision moved once; the event row carries the new revision."""
        p = self.payload(rid)
        self.assertEqual(p["valid_to"], valid_to)
        self.assertRegex(p["invalid_recorded_at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
        self.assertEqual(p["revision"], before + 1)
        with self.c.store._connect() as db:
            self.assertEqual(db.execute("SELECT max(revision) FROM events WHERE record_id=?", (rid,)).fetchone()[0], before + 1)


class Closers(Base):
    def test_e1_a_supersede_leaves_the_closed_edge_and_its_cause(self):   # state audit B8 (check e1.py): the review walk found 0 open rests_on edges and no trace of what closed
        old, derived = self.rec("old decision about the cache"), self.rec("derived decision resting on the cache")
        with self.c.store._connect() as db:
            graph.add_edge(db, derived, old, "rests_on", "rests on old", AGENT)
        new = self.c.update(old, {"text": "new decision about the cache", "why": "w", "valid_from": "2026-06-01"})["id"]
        with self.c.store._connect() as db:
            self.assertEqual(db.execute("SELECT valid_to FROM graph_edges WHERE src=? AND dst=? AND type='rests_on'", (derived, old)).fetchone()[0], "2026-06-01")
            self.assertEqual(db.execute("SELECT count(*) FROM graph_edges WHERE dst=? AND type='rests_on' AND valid_to IS NULL", (old,)).fetchone()[0], 0)
            found = db.execute("SELECT c.cause, e.value ->> '$[0]' FROM record_closes c, json_each(c.edges) e WHERE c.rid=? AND e.value ->> '$[1]'=? AND e.value ->> '$[2]'='rests_on'", (old, old)).fetchall()
        self.assertEqual(found, [(f"superseded_by:{new}", derived)])

    def test_patch_close(self):
        rid = self.rec("patched decision")
        before = self.payload(rid)["revision"]
        self.c._patch(rid, "close", valid_to="2026-06-01")
        self.assertClosed(rid, before, "2026-06-01")

    def test_reflect_close_goes_through_patch(self):   # memrove_v3_reflect.py closes a stale record with exactly this call
        rid = self.rec("stale decision")
        before = self.payload(rid)["revision"]
        with self.c.store._connect() as db:
            graph.add_edge(db, rid, "concept:x", "relates", "w", AGENT)
        self.c._patch(rid, "close", valid_to="2026-06-02", reflect={"day": "2026-06-02", "verdict": "stale", "by": "t", "quote": "q", "why": "w"})
        self.assertClosed(rid, before, "2026-06-02")
        with self.c.store._connect() as db:
            self.assertEqual(db.execute("SELECT cause FROM record_closes WHERE rid=?", (rid,)).fetchone()[0], "reflect:stale")

    def test_update_record_close(self):
        rid = self.rec("closed by update_record")
        before = self.payload(rid)["revision"]
        self.assertTrue(update_record(self.c.sync, rid, {"valid_to": "2026-06-03"}))
        self.assertClosed(rid, before, "2026-06-03")

    def test_sync_supersede_close(self):
        old, new = self.rec("old one about retries"), self.rec("new one about retries", valid_from="2026-05-05")
        before = self.payload(old)["revision"]
        with self.c.store._connect() as db:
            db.execute("UPDATE records SET payload=json_set(payload,'$.supersedes',json_array(?)) WHERE id=?", (old, new))
            self.assertEqual(self.c.sync._close_superseded(db), 1)
        self.assertClosed(old, before, "2026-05-05")
        self.assertEqual(self.payload(old)["superseded_by"], [new])

    def test_sync_tombstone(self):
        rid = self.rec("note the owner deleted")
        before = self.payload(rid)["revision"]
        with self.c.store._connect() as db:
            SyncEngine._tombstone(db, rid, json.dumps(self.payload(rid)))
        self.assertClosed(rid, before, datetime.now(timezone.utc).date().isoformat())
        self.assertEqual(self.payload(rid)["status"], "deleted_by_user")

    def test_a_close_that_changes_nothing_is_not_restamped(self):   # a legacy closed record has no invented stamp
        rid = self.rec("legacy closed")
        with self.c.store._connect() as db:
            db.execute("UPDATE records SET payload=json_set(payload,'$.valid_to','2026-02-02') WHERE id=?", (rid,))
        update_record(self.c.sync, rid, {"valid_to": "2026-02-02", "weight": 0.5})
        self.assertNotIn("invalid_recorded_at", self.payload(rid))

    def test_the_close_stamp_is_written_into_the_file_so_a_rebuild_keeps_it(self):
        rid = self.rec("front matter close")
        self.c._patch(rid, "close", valid_to="2026-06-01")
        text = (self.vault / self.payload(rid)["source"]).read_text(encoding="utf-8")
        self.assertIn('"invalid_recorded_at":', text)
        self.c.sync.sync(full=True)
        self.assertEqual(self.payload(rid)["invalid_recorded_at"], re.search(r'"invalid_recorded_at": "([^"]+)"', text).group(1))


class CompareAndSet(Base):
    def test_a_stale_review_flag_cannot_bring_back_a_superseded_record(self):   # state audit B10
        old = self.rec("decision that will be superseded")
        seen = {k: self.payload(old).get(k) for k in ("revision", "status", "valid_to")}   # the review walk reads here
        self.c.update(old, {"text": "its replacement", "why": "w", "valid_from": "2026-06-01"})   # a concurrent close lands
        self.assertEqual(self.payload(old)["valid_to"], "2026-06-01")
        with self.c.store._connect() as db:
            self.assertFalse(update_record(self.c.sync, old, {"status": "review_required"}, db, expect=seen))
        self.assertNotEqual(self.payload(old).get("status"), "review_required")

    def test_a_fresh_snapshot_writes(self):
        rid = self.rec("still open")
        seen = {k: self.payload(rid).get(k) for k in ("revision", "status", "valid_to")}
        self.assertTrue(update_record(self.c.sync, rid, {"status": "review_required"}, expect=seen))
        self.assertEqual(self.payload(rid)["status"], "review_required")

    def test_patch_bumps_the_revision_on_a_status_change(self):   # B10: _patch used to write without moving it
        rid = self.rec("marked by reflect")
        before = self.payload(rid)["revision"]
        self.c._patch(rid, "reflect", reflect={"verdict": "x"})
        self.assertEqual(self.payload(rid)["revision"], before)   # a mark changes neither status nor validity
        self.c._patch(rid, "test", status="retired")
        self.assertEqual(self.payload(rid)["revision"], before + 1)


class NonServable(Base):
    def test_one_list_and_no_copy(self):
        copies = [f.name for f in SCRIPTS.glob("*.py") if f.name != "memrove_v3_kinds.py"
                  and any(all(re.search(rf"['\"]{s}['\"]", line) for s in ("retired", "dropped_llm", "source_missing")) for line in f.read_text(encoding="utf-8").splitlines())]
        self.assertEqual(copies, [])
        self.assertTrue({"retired", "rejected", "dropped_llm", "deleted_by_user", "source_missing", "superseded"} <= set(NON_SERVABLE))

    def test_every_reader_drops_every_status(self):
        live = self.rec("a live decision about the harvest plan")
        for status in NON_SERVABLE:
            with self.subTest(status=status):
                rid = self.rec(f"decision with status {status} about the harvest plan", kind="decision")
                update_record(self.c.sync, rid, {"status": status})
                self.assertTrue(context.is_dead({"status": status}, "2999-01-01"))
                self.assertFalse(rules._live({"status": status, "restate": "x"}))
                self.assertFalse(topics._live({"status": status}))
                eligible = [json.loads(p)["id"] for p, _, _ in recall._load(self.c.store)]
                self.assertIn(live, eligible)
                self.assertNotIn(rid, eligible)
                with self.c.store._connect() as db:
                    self.assertNotIn(rid, [r["id"] for r in card._recent(db, "p", "zz", 50, None)])

    def test_review_required_is_still_served_with_its_flag(self):
        rid = self.rec("flagged decision")
        update_record(self.c.sync, rid, {"status": "review_required"})
        self.assertIn(rid, [json.loads(p)["id"] for p, _, _ in recall._load(self.c.store)])
        with self.c.store._connect() as db:
            self.assertIn(rid, [r["id"] for r in card._recent(db, "p", "zz", 50, None)])


class Repairs(Base):
    n = 0

    def pair(self):
        Repairs.n += 1
        return self.rec(f"old about queue {Repairs.n}"), self.rec(f"new about queue {Repairs.n}", valid_from="2026-05-05")

    def edge(self, new, old, type="supersedes"):
        with self.c.store._connect() as db:
            return db.execute("SELECT origin, valid_to, typed_as FROM graph_edges WHERE src=? AND dst=? AND type=?", (new, old, type)).fetchone()

    def test_supersedes_lists_get_their_edge_from_either_side_and_the_repair_is_idempotent(self):
        a_old, a_new = self.pair()
        b_old, b_new = self.pair()
        with self.c.store._connect() as db:   # a_new lists a_old in supersedes; b_old lists b_new in superseded_by only (the reflect merge writes it so)
            db.execute("UPDATE records SET payload=json_set(payload,'$.supersedes',json_array(?)) WHERE id=?", (a_old, a_new))
            db.execute("UPDATE records SET payload=json_set(payload,'$.superseded_by',?, '$.valid_to','2026-05-05') WHERE id=?", (b_new, b_old))   # a bare string, as reflect writes it
            self.assertEqual(self.c.sync._close_superseded(db), 1)   # a_old closed; b_old already was
            first = db.execute("SELECT src,dst,type,origin,why FROM graph_edges WHERE type='supersedes' ORDER BY src").fetchall()
            self.assertEqual(self.c.sync._close_superseded(db), 0)
            self.assertEqual(db.execute("SELECT src,dst,type,origin,why FROM graph_edges WHERE type='supersedes' ORDER BY src").fetchall(), first)
            self.assertEqual(db.execute("SELECT count(*) FROM events WHERE event_type='close' AND record_id IN (?,?)", (a_old, b_old)).fetchone()[0], 1)
        self.assertEqual({(r[0], r[1], r[3]) for r in first}, {(a_new, a_old, "auto"), (b_new, b_old, "auto")})

    def test_a_model_supersedes_edge_the_lists_confirm_becomes_a_code_edge_and_the_others_become_near(self):
        old, new = self.pair()
        other_old, other_new = self.pair()
        with self.c.store._connect() as db:
            db.execute("UPDATE records SET payload=json_set(payload,'$.supersedes',json_array(?)) WHERE id=?", (old, new))
            graph.add_edge(db, new, old, "supersedes", "model said so", MODEL)
            graph.add_edge(db, other_new, other_old, "supersedes", "model said so", MODEL)   # no list names it
            graph.add_edge(db, old, other_old, "contradicts", "model said so", MODEL)
            graph.add_edge(db, new, other_new, "contradicts", "agent said so", AGENT)
            self.c.sync._close_superseded(db)
        self.assertEqual(self.edge(new, old)[0], "auto")
        self.assertIsNone(self.edge(other_new, other_old))
        self.assertEqual(self.edge(other_new, other_old, "near")[2], "supersedes")   # the pair already had a save-time near edge: it carries the type
        with self.c.store._connect() as db:
            graph.add_edge(db, "n1", "n2", "contradicts", "model said so", MODEL)   # no near edge there: the row itself is retyped
            self.assertEqual(graph.demote_model_edges(db), {"demoted": 1, "merged": 0, "closed": 0})
            self.assertEqual(db.execute("SELECT type, typed_as, origin FROM graph_edges WHERE src='n1'").fetchall(), [("near", "contradicts", "model")])
        with self.c.store._connect() as db:
            self.assertEqual(db.execute("SELECT typed_as FROM graph_edges WHERE type='near' AND ((src=? AND dst=?) OR (src=? AND dst=?))", (old, other_old, other_old, old)).fetchall(), [("contradicts",)])
            self.assertEqual(db.execute("SELECT count(*) FROM graph_edges WHERE type='contradicts' AND origin='model'").fetchone()[0], 0)
        self.assertEqual(self.edge(new, other_new, "contradicts")[0], "agent")   # an agent's edge is untouched
        with self.c.store._connect() as db:
            kinds = {r[0]: r[1] for r in db.execute("SELECT kind, count(*) FROM edge_events WHERE kind IN ('promote','demote') GROUP BY 1")}
        self.assertEqual(kinds, {"promote": 1, "demote": 3})

    def test_a_verified_model_edge_is_left_alone(self):
        a, b = self.pair()
        with self.c.store._connect() as db:
            graph.add_edge(db, a, b, "contradicts", "model said so", MODEL)
            db.execute("UPDATE graph_edges SET status='verified'")
            self.assertEqual(graph.demote_model_edges(db), {"demoted": 0, "merged": 0, "closed": 0})

    def test_open_edges_on_dead_records_are_closed_with_their_cause_and_the_supersedes_edge_stays(self):
        a, b = self.pair()
        with self.c.store._connect() as db:
            graph.add_edge(db, a, b, "relates", "w", AGENT)
            graph.add_edge(db, b, a, "supersedes", "w", AGENT)
            graph.add_edge(db, a, "concept:y", "part_of", "w", AGENT)
            db.execute("UPDATE records SET payload=json_set(payload,'$.status','retired') WHERE id=?", (a,))
            open_before = db.execute("SELECT count(*) FROM graph_edges WHERE valid_to IS NULL AND type!='supersedes' AND (src=? OR dst=?)", (a, a)).fetchone()[0]
            self.assertGreaterEqual(open_before, 3)   # relates, part_of and the save-time near edge
            self.assertEqual(graph.close_orphan_edges(db, "2026-12-12"), open_before)
            self.assertEqual(graph.close_orphan_edges(db, "2026-12-12"), 0)
            self.assertEqual(db.execute("SELECT type FROM graph_edges WHERE valid_to IS NULL AND type!='near'").fetchall(), [("supersedes",)])
            self.assertEqual(db.execute("SELECT cause, at FROM record_closes WHERE rid=?", (a,)).fetchall(), [("status:retired", "2026-12-12")])

    def test_i2_a_restored_record_gets_back_exactly_the_edges_its_close_listed(self):
        a, b = self.pair()
        d, _ = self.pair()
        with self.c.store._connect() as db:
            graph.add_edge(db, a, b, "relates", "w", AGENT)
            graph.add_edge(db, a, d, "part_of", "w", AGENT)   # d is dead as well: this edge stays closed
            graph.add_edge(db, a, "concept:y", "rests_on", "w", AGENT)
            db.execute("UPDATE graph_edges SET valid_from='2026-01-01' WHERE src=?", (a,))   # the retire below closes at today's date: an edge made today would have no interval to keep
        update_record(self.c.sync, a, {"status": "rejected"})
        update_record(self.c.sync, d, {"status": "retired"})
        involving = lambda db: {(r[0], r[1], r[2]) for r in db.execute("SELECT src,dst,type FROM graph_edges WHERE (src=? OR dst=?) AND valid_to IS NULL", (a, a))}
        with self.c.store._connect() as db:
            db.execute("INSERT INTO graph_edges(src,dst,type,why,prov,ts,valid_from,valid_to,origin) VALUES (?,?,'relates','w','{}','t','2026-01-01','2026-02-02','agent')", (a, "concept:old"))   # closed before, by nothing the log lists
            graph.close_orphan_edges(db, "2999-12-12")
            self.assertEqual(involving(db), set())
            listed = {tuple(e) for (edges,) in db.execute("SELECT edges FROM record_closes WHERE rid=?", (a,)) for e in json.loads(edges)}
            self.assertIn((a, b, "relates"), listed)
        update_record(self.c.sync, a, {"status": "active", "pinned": True})   # the owner's verdict pin
        with self.c.store._connect() as db:
            graph.close_orphan_edges(db, "2999-12-13")
            self.assertEqual(involving(db), {e for e in listed if d not in e})   # exactly the listed edges, the one to the dead record excepted
            self.assertEqual(db.execute("SELECT valid_to FROM graph_edges WHERE src=? AND dst=? AND type='part_of'", (a, d)).fetchone()[0], datetime.now(timezone.utc).date().isoformat())   # closed by the retire's own write, no longer by the sync after it
            self.assertEqual(db.execute("SELECT valid_to FROM graph_edges WHERE src=? AND dst='concept:old'", (a,)).fetchone()[0], "2026-02-02")
            self.assertEqual(db.execute("SELECT count(*) FROM edge_history WHERE src=? AND dst=?", (a, b)).fetchone()[0], 1)   # the closed interval stays for as-of replay
            before = db.execute("SELECT src,dst,type,valid_from,valid_to FROM graph_edges ORDER BY 1,2,3").fetchall()
            self.assertEqual(graph.close_orphan_edges(db, "2999-12-13"), 0)
            self.assertEqual(db.execute("SELECT src,dst,type,valid_from,valid_to FROM graph_edges ORDER BY 1,2,3").fetchall(), before)   # a second run changes nothing

    def test_b11_a_hand_edit_of_the_file_keeps_the_store_only_status_and_status_before(self):
        rid, other = self.rec("flagged by the review walk"), self.rec("file that names its own status")
        for r in (rid, other):
            update_record(self.c.sync, r, {"status": "review_required", "status_before": "active"})
            path = self.vault / self.payload(r)["source"]
            self.assertFalse(self.payload(r)["source"].startswith("notes/captured/"))   # not an owned note: the status lives in the store only
            path.write_text(path.read_text(encoding="utf-8") + "\nA line the owner added.\n", encoding="utf-8")
        path = self.vault / self.payload(other)["source"]
        path.write_text(path.read_text(encoding="utf-8").replace('"status": "active"', '"status": "retired"'), encoding="utf-8")
        self.c.sync.sync(full=True)
        self.assertEqual([self.payload(rid).get(k) for k in ("status", "status_before")], ["review_required", "active"])
        self.assertEqual(self.payload(other)["status"], "retired")   # a file that says something other than the default wins

    def test_i3_a_demotion_is_undone_from_its_event_and_stays_undone(self):
        with self.c.store._connect() as db:
            graph.add_edge(db, "n1", "n2", "contradicts", "model said so", MODEL)
            graph.add_edge(db, "n3", "n4", "near", "similar text", graph.provenance("code:near", "code"), score=0.5)
            graph.add_edge(db, "n4", "n3", "supersedes", "model said so", MODEL)
            graph.add_edge(db, "n5", "n6", "contradicts", "model said so", MODEL)
            self.assertEqual(graph.demote_model_edges(db), {"demoted": 2, "merged": 1, "closed": 0})
            db.execute("UPDATE edge_events SET after=json_remove(after,'$.merged') WHERE kind='demote' AND src='n1'")   # an event written before the flag existed
            self.assertEqual(graph.undo_last(db, "n2", "n1"), "demote")
            self.assertEqual(db.execute("SELECT src,dst,type,origin FROM graph_edges WHERE src='n1'").fetchall(), [("n1", "n2", "contradicts", "model")])   # the typed row is back, the near row is gone
            self.assertEqual(graph.undo_last(db, "n3", "n4"), "demote")   # merged: the near edge stays, its typed_as loses the type
            self.assertEqual(db.execute("SELECT src,dst,type,typed_as FROM graph_edges WHERE src IN ('n3','n4') ORDER BY 1").fetchall(), [("n3", "n4", "near", None), ("n4", "n3", "supersedes", None)])
            self.assertEqual(graph.demote_model_edges(db), {"demoted": 0, "merged": 0, "closed": 0})   # the pairs that were undone are not demoted again
            db.execute("UPDATE graph_edges SET why='rewritten' WHERE src='n5'")   # another writer took the near row
            with self.assertRaises(ValueError):
                graph.undo_last(db, "n5", "n6")

    def test_i3_a_demoted_duplicate_of_an_auto_near_edge_is_closed_and_owned_by_graph(self):
        with self.c.store._connect() as db:
            graph.add_edge(db, "n1", "n2", "contradicts", "model said so", MODEL)
            graph.demote_model_edges(db)
            graph.add_edge(db, "n2", "n1", "near", "similar text", graph.provenance("code:near", "code"), score=0.5)   # near.py wrote the other direction afterwards
            self.assertEqual(graph.demote_model_edges(db), {"demoted": 0, "merged": 0, "closed": 1})
            self.assertEqual(db.execute("SELECT valid_to IS NOT NULL, typed_as FROM graph_edges WHERE src='n1' AND dst='n2'").fetchall(), [(1, "contradicts")])
            self.assertEqual(db.execute("SELECT valid_to FROM graph_edges WHERE src='n2'").fetchall(), [(None,)])   # the auto edge is untouched
            self.assertEqual(db.execute("SELECT count(*) FROM edge_events WHERE kind='demote_dup'").fetchone()[0], 1)
            self.assertEqual(graph.demote_model_edges(db), {"demoted": 0, "merged": 0, "closed": 0})


if __name__ == "__main__":
    unittest.main()
