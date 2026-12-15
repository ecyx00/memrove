#!/usr/bin/env python3
"""Regression tests of the state-maintain round (docs/state/2026-11-27-fix-maintain.md): each test is one defect of docs/state/2026-11-27-state-maintain-fixes.md.
Run: PYTHONPATH=template/.claude/scripts:tests python3 tests/v3_maintain_fixes_test.py   (from a directory without a queue.py)"""
import json
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.path.insert(0, str(ROOT / "tests"))
sys.dont_write_bytecode = True
os.environ["MEMROVE_NO_LLM"] = "1"
os.environ["MEMROVE_MODELD_SOCK"] = "/nonexistent/modeld.sock"   # no test may reach a live daemon
import v3_knowledge_state_test as K  # noqa: E402  (ForgetDerived fixture)
import memrove_core as core  # noqa: E402
import memrove_v3_capture as cap  # noqa: E402
import memrove_v3_chattree as ct  # noqa: E402
import memrove_v3_graph as g  # noqa: E402
import memrove_v3_llm as llm  # noqa: E402
import memrove_v3_subcard as sc  # noqa: E402

SECRET = "mysecretphrase4242 we always deploy on fridays at noon"


class Tmp(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(prefix="mf-")
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        (self.root / "v").mkdir()
        self.state = self.root / "s"
        self.core = core.Core(self.root / "v", self.state)

    def leaks(self):
        return [p.name for p in self.state.rglob("*") if p.is_file() and b"mysecretphrase4242" in p.read_bytes()]

    def eng(self):
        return SimpleNamespace(state=self.state, store=self.core.store)

    def rows(self):
        return [json.loads(x) for x in (self.state / "capture-conflicts.jsonl").read_text().splitlines()]


class ConflictFile(Tmp):
    """capture-conflicts.jsonl keeps owner text: hard forget reaches it by text, id and scope, and it keeps the newest 200 rows."""
    def test_hard_forget_by_text_removes_the_row(self):
        rid = self.core.ingest({"kind": "decision", "text": SECRET, "why": "w"})[0]["id"]
        cap._give_up(self.eng(), "s1", {"q-other": SECRET})
        cap._give_up(self.eng(), "s1", {"q-keep": "an unrelated sentence that stays in the file"})
        self.core.forget(rid, "hard")
        self.assertEqual(self.leaks(), [])
        self.assertEqual([r["id"] for r in self.rows()], ["q-keep"])

    def test_hard_forget_by_id_of_a_capture_that_never_entered_the_store(self):
        cap._give_up(self.eng(), "s1", {"q-abc123def": SECRET, "q-keep0000": "an unrelated sentence that stays in the file"})
        out = self.core.forget("q-abc123def", "hard")   # no such record: the conflict row is all there is
        self.assertEqual(out["deleted"], {"conflicts": 1})
        self.assertEqual(self.leaks(), [])
        self.assertEqual([r["id"] for r in self.rows()], ["q-keep0000"])
        with self.assertRaises(ValueError):             # nothing matched any more: still an error
            self.core.forget("q-abc123def", "hard")

    def test_hard_forget_by_scope_removes_the_rows_of_that_session_and_project(self):
        cap._give_up(self.eng(), "s1", {"q-a": SECRET}, project="p1")
        cap._give_up(self.eng(), "s2", {"q-b": "other text from another project and session"}, project="p2")
        cap._give_up(self.eng(), "s3", {"q-c": "third text from the first project again"}, project="p1")
        self.core.forget({"session": "s1"}, "hard")
        self.assertEqual([r["id"] for r in self.rows()], ["q-b", "q-c"])
        self.core.forget({"project": "p1"}, "hard")
        self.assertEqual([r["id"] for r in self.rows()], ["q-b"])

    def test_soft_forget_keeps_the_rows(self):
        rid = self.core.ingest({"kind": "decision", "text": SECRET, "why": "w"})[0]["id"]
        cap._give_up(self.eng(), "s1", {"q-other": SECRET})
        self.core.forget(rid)
        self.assertEqual(len(self.rows()), 1)

    def put(self, rid, text="x" * 500):
        with self.core.store._connect() as db:
            db.execute("INSERT INTO records (id, payload) VALUES (?, ?)", (rid, json.dumps({"id": rid, "text": text})))

    def test_a_record_with_the_id_but_other_text_leaves_the_row_unresolved(self):
        for i in range(cap.MAX_CONFLICT_ROWS + 5):
            self.put(f"q-{i}", "the older text that caused the conflict")  # a RevisionConflict means the id exists with other content
            cap._give_up(self.eng(), "s", {f"q-{i}": f"the owner's new text {i}"})
        self.assertEqual(len(self.rows()), cap.MAX_CONFLICT_ROWS + 5)
        self.assertEqual(cap.conflict_status(self.eng())["unresolved"], cap.MAX_CONFLICT_ROWS + 5)

    def test_the_cap_drops_only_rows_whose_text_reached_the_store(self):
        for i in range(450):
            if i % 2:
                self.put(f"q-{i}")  # odd rows are resolved: the capture was written after all
            cap._give_up(self.eng(), f"s{i}", {f"q-{i}": "x" * 500})
        ids = [r["id"] for r in self.rows()]
        self.assertEqual([i for i in range(0, 450, 2) if f"q-{i}" not in ids], [])  # every unresolved row is still there
        self.assertEqual(len(ids), 225)  # the 225 unresolved rows are over the cap and stay; every resolved row went

    def test_unresolved_rows_alone_are_never_dropped_and_doctor_counts_them(self):
        for i in range(cap.MAX_CONFLICT_ROWS + 5):
            cap._give_up(self.eng(), "s", {f"q-{i}": f"text {i}"})
        self.assertEqual(len(self.rows()), cap.MAX_CONFLICT_ROWS + 5)
        self.assertEqual(cap.conflict_status(self.eng()), {"rows": cap.MAX_CONFLICT_ROWS + 5, "unresolved": cap.MAX_CONFLICT_ROWS + 5, "cap": cap.MAX_CONFLICT_ROWS})

    def test_the_file_keeps_the_newest_200_resolved_rows(self):
        for i in range(450):
            self.put(f"q-{i}")
            cap._give_up(self.eng(), f"s{i}", {f"q-{i}": "x" * 500})
        ids = [r["id"] for r in self.rows()]
        self.assertEqual((len(ids), ids[0], ids[-1]), (cap.MAX_CONFLICT_ROWS, "q-250", "q-449"))


class HideRerun(K.ForgetDerived):
    def test_rerun_after_a_failed_scrub_finishes_the_scrub(self):
        (self.state.parent / "v").mkdir(exist_ok=True)
        c = core.Core(self.state.parent / "v", self.state)
        text = f"please remember that {K.TOKEN} is my private phrase for the project"
        with mock.patch.object(ct, "scrub", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                c._hide_text([text])
        self.assertTrue(self.grep(), "precondition: text still in a derived store after the failed scrub")
        c._hide_text([text])   # the rerun: hidden.json already has the id
        self.assertEqual(self.grep(), {})


class WorkerLock(Tmp):
    def test_a_lock_held_by_a_live_process_is_not_broken_whatever_the_file_says(self):
        lock = llm._locked(self.state)
        self.assertTrue(lock)
        self.assertEqual((self.state / "llm.lock").read_text(), str(os.getpid()))   # doctor reads the holder's pid
        os.utime(self.state / "llm.lock", (1, 1))   # an hour or a year old: not stale while its process lives
        self.assertIsNone(llm._locked(self.state))
        lock.release()
        again = llm._locked(self.state)
        self.assertTrue(again)
        again.release()

    def test_a_dead_holders_file_is_taken_over(self):
        (self.state / "llm.lock").write_text("999999")   # left by a killed worker: nothing holds the flock
        lock = llm._locked(self.state)
        self.assertTrue(lock)
        lock.release()

    def test_racing_workers_get_one_winner(self):
        for _ in range(40):
            (self.state / "llm.lock").write_text("999999")
            bar, got = threading.Barrier(8), []

            def go():
                bar.wait()
                got.append(llm._locked(self.state))
            ts = [threading.Thread(target=go) for _ in range(8)]
            [t.start() for t in ts]
            [t.join() for t in ts]
            held = [x for x in got if x]
            self.assertEqual(len(held), 1)
            held[0].release()


class UsageFile(Tmp):
    def setUp(self):
        super().setUp()
        self.state.mkdir(exist_ok=True)
        os.environ.pop("MEMROVE_NO_LLM", None)
        self.addCleanup(os.environ.__setitem__, "MEMROVE_NO_LLM", "1")
        self.calls = []
        llm.RUNNER = lambda s, p, v=None: (self.calls.append(p) or '{"a":1}', 0.0, None)
        self.addCleanup(setattr, llm, "RUNNER", llm._claude)

    def test_valid_json_that_is_not_an_object_is_set_aside_and_counts_as_the_cap(self):
        (self.state / "llm-usage.json").write_text("[]")
        status = {}
        self.assertIsNone(llm.call(self.state, self.state, "j2", "p", system="s", status=status))   # no exception
        self.assertEqual(status["reason"], "cap")
        self.assertEqual((self.state / "llm-usage.json.bad").read_text(), "[]")
        self.assertIsNone(llm.call(self.state, self.state, "j2", "p", system="s"))
        self.assertEqual(self.calls, [])

    def test_a_subject_card_run_counts_its_calls_over_a_non_object_file(self):
        (self.state / "llm-usage.json").write_text("[]")
        sc._record_usage(self.state, 2)
        self.assertEqual(json.loads((self.state / "llm-usage.json").read_text())["calls"], 2)


class GraphTries(Tmp):
    def test_a_node_the_model_keeps_leaving_out_is_judged_with_no_edge_after_three_answers(self):
        self.core.ingest({"kind": "decision", "text": "use sqlite for the store", "why": "w"})
        items = [{"id": "n1", "candidates": [], "concepts": []}]
        with self.core.store._connect() as db:
            g.ensure(db)
            seen = lambda: db.execute("SELECT edges FROM graph_seen WHERE id='n1'").fetchall()
            for want_skipped in (["n1"], ["n1"], []):
                sk = []
                g.apply_answer(db, items, {"nodes": []}, skipped=sk)
                self.assertEqual(sk, want_skipped)
            self.assertEqual(seen(), [(0,)])
            self.assertEqual(db.execute("SELECT count(*) FROM graph_tries").fetchone()[0], 0)
            g.drop_record(db, "n1")
            self.assertEqual(seen(), [])

    def test_an_answered_node_is_judged_at_once(self):
        items = [{"id": "n1", "candidates": [], "concepts": []}]
        with self.core.store._connect() as db:
            g.apply_answer(db, items, {"nodes": []}, skipped=[])   # one omission
            sk = []
            g.apply_answer(db, items, {"nodes": [{"id": "n1", "edges": []}]}, skipped=sk)
            self.assertEqual((sk, db.execute("SELECT count(*) FROM graph_seen").fetchone()[0], db.execute("SELECT count(*) FROM graph_tries").fetchone()[0]), ([], 1, 0))


class OrphanEdges(Tmp):
    def test_sync_closes_open_edges_whose_end_is_gone_or_closed_and_deletes_nothing(self):
        r1, r2, r3 = [self.core.ingest({"kind": "decision", "text": f"decision number {i} about the {w} system", "why": "w"})[0]["id"] for i, w in enumerate(("alpha", "beta", "gamma"))]
        prov = g.provenance("user", "user")
        with self.core.store._connect() as db:
            g.ensure(db)
            for a, b, t in ((r1, r2, "relates"), (r1, "ghost-record", "relates"), (r2, r3, "supersedes"), (r3, "concept:made-up", "part_of"), (r1, r3, "relates")):
                g.add_edge(db, a, b, t, "because", prov)
            p = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (r2,)).fetchone()[0])
            p["valid_to"] = "2026-01-05"   # closed before the fix: no close_edges ran
            db.execute("UPDATE records SET payload=? WHERE id=?", (json.dumps(p), r2))
        self.core.sync.sync()
        with self.core.store._connect() as db:
            edges = {(s, d): v for s, d, v in db.execute("SELECT src,dst,valid_to FROM graph_edges")}
            self.assertEqual(len(edges), 5)
            self.assertEqual(edges[(r1, r2)], "2026-01-05")          # closed endpoint: closed at its valid_to
            self.assertIsNotNone(edges[(r1, "ghost-record")])      # missing endpoint
            self.assertIsNone(edges[(r2, r3)])                     # supersedes stays open
            self.assertIsNone(edges[(r3, "concept:made-up")])      # derived ids are not judged
            self.assertIsNone(edges[(r1, r3)])
            before = db.execute("SELECT group_concat(valid_to) FROM graph_edges").fetchone()
            self.assertEqual(g.close_orphan_edges(db), 0)           # idempotent
            self.assertEqual(db.execute("SELECT group_concat(valid_to) FROM graph_edges").fetchone(), before)


if __name__ == "__main__":
    unittest.main(verbosity=1)
