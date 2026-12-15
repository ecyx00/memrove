#!/usr/bin/env python3
"""Events churn (phase 1 integrity): no no-op events from papercuts or a touched note, j1 does not pay again for a failed item, the tidy pass drops only exact-duplicate updates. Stub RUNNER only."""
import json
from pathlib import Path
import sqlite3
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v3_llm_test import Base, llm, evaluator  # noqa: E402
import memrove_v3_graph as G  # noqa: E402
import memrove_v3_papercuts as pc  # noqa: E402
import memrove_v3_tidy as tidy  # noqa: E402
from memrove_v3_projections import update_record  # noqa: E402
from memrove_v3_sync import render  # noqa: E402


class Churn(Base):
    def events(self, rid):
        with self.engine.store._connect() as db:
            return db.execute("SELECT event_type, revision FROM events WHERE record_id=? ORDER BY sequence", (rid,)).fetchall()

    def test_papercut_repeat_writes_no_event_and_no_revision(self):
        for _ in range(5):
            pc.record(self.engine, "repo", "s1", "2026-12-01", "Bash", "ValueError: bad", "det")
        (rid, rec), = self.records().items()
        self.assertEqual((self.events(rid), rec["revision"]), ([("ingest", 1)], 1))
        pc.record(self.engine, "repo", "s2", "2026-12-02", "Bash", "ValueError: bad", "det")  # a new session is a real change
        self.assertEqual(self.events(rid), [("ingest", 1), ("update", 2)])

    def test_touched_note_keeps_verdicts_and_status(self):
        path = self.vault / "notes/observed/decision/o1.md"
        path.parent.mkdir(parents=True)
        path.write_text(render({"id": "o1", "kind": "decision", "project": "repo", "status": "active", "valid_from": "2026-11-05"}, "Always use sqlite.\n"), encoding="utf-8")
        self.engine.sync(full=True)
        update_record(self.engine, "o1", {"assessments": {"j1": {"state": "assessed"}}, "assessment_state": "assessed", "rule": "sqlite", "reassess_checked": True,
                                          "evidence_state": "supported", "evidence_refs": ["x"], "restate_dup_of": "o0", "status": "dropped_llm"})
        before = self.records()["o1"]
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # an editor touches the note: new bytes, same text
        self.engine.sync(full=True)
        after = self.records()["o1"]
        for k in ("assessments", "assessment_state", "rule", "reassess_checked", "evidence_state", "evidence_refs", "restate_dup_of", "status"):
            self.assertEqual(after.get(k), before[k], k)
        n = len(self.events("o1"))
        self.engine.sync(full=True)
        self.assertEqual(len(self.events("o1")), n)  # and a second sync writes nothing

    def j1_rows(self):
        for rid in ("a", "b"):
            self.quote(rid, "preference", f"Commit mesajları kısa olsun {rid}.")

    def test_j1_failed_item_waits_then_can_still_be_answered(self):
        self.j1_rows()
        self.assertEqual(llm.judge_quotes(self.engine, self.vault, self.state), 0)  # no reply: the call fails
        self.assertEqual(len(self.calls), 1)
        for _ in range(3):
            llm.judge_quotes(self.engine, self.vault, self.state)
        self.assertEqual(len(self.calls), 1)  # backed off: the same text is not paid for again
        with evaluator._db(self.state) as db:  # the wait runs out
            db.execute("UPDATE miss SET ts = ts - 7200")
        self.reply["j1"] = {"items": [{"id": "a", "standing_rule": "yes", "durable": "yes", "scope": "user", "rule_name": "r"}]}  # b still gets no answer
        self.assertEqual(llm.judge_quotes(self.engine, self.vault, self.state), 1)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.records()["a"]["assessment_state"], "assessed")
        with evaluator._db(self.state) as db:
            self.assertEqual(db.execute("SELECT tries FROM miss").fetchall(), [(2,)])  # b: a partial answer without it counts; a's wait row is gone
            db.execute("UPDATE miss SET ts = ts - 10 * 86400")
        self.reply["j1"] = {"items": [{"id": "b", "standing_rule": "yes", "durable": "yes", "scope": "user", "rule_name": "r"}]}
        self.assertEqual(llm.judge_quotes(self.engine, self.vault, self.state), 1)  # an answer after a long wait is still taken

    def test_j1_outage_does_not_escalate_the_wait(self):
        self.j1_rows()
        for _ in range(3):
            llm.judge_quotes(self.engine, self.vault, self.state)
            with evaluator._db(self.state) as db:
                db.execute("UPDATE miss SET ts = ts - 7200")
        with evaluator._db(self.state) as db:
            self.assertEqual(db.execute("SELECT DISTINCT tries FROM miss").fetchall(), [(1,)])


class Tidy(Base):
    def db(self):
        db = sqlite3.connect(self.engine.store.database)
        self.addCleanup(db.close)
        return db

    def add(self, db, rid, kind, rev, text="x", **extra):
        db.execute("INSERT INTO events(event_type,record_id,revision,record) VALUES (?,?,?,?)",
                   (kind, rid, rev, json.dumps({"id": rid, "text": text, "revision": rev, **extra})))

    def test_drops_only_exact_duplicate_updates(self):
        db = self.db()
        for kind, rev, text in (("ingest", 1, "a"), ("update", 2, "a"), ("update", 3, "a"), ("update", 4, "b"), ("update", 5, "b"), ("update", 6, "b")):
            self.add(db, "r1", kind, rev, text)
        for kind, rev in (("ingest", 1), ("update", 2), ("delete", 2), ("update", 3), ("update", 4)):
            self.add(db, "r2", kind, rev)
        self.add(db, "r3", "ingest", 1)
        self.add(db, "r3", "update", 2)  # a duplicate, but the newest event of its record
        self.add(db, "r4", "ingest", 1)
        self.add(db, "r4", "update", 2, "b")
        self.add(db, "r4", "update", 3, "a")  # changes back: not a duplicate of its predecessor
        self.add(db, "r5", "ingest", 1)
        db.execute("INSERT INTO events(event_type,record_id,revision,record) VALUES ('update','r5',2,'{\"_pruned\":true,\"sha256\":\"1\"}')")
        db.execute("INSERT INTO events(event_type,record_id,revision,record) VALUES ('update','r5',3,'{\"_pruned\":true,\"sha256\":\"1\"}')")
        self.add(db, "r5", "update", 4)
        G.ensure(db)
        db.execute("INSERT INTO edge_events(ts,kind,src,dst,type) VALUES ('t','link','a','b','near')")
        db.commit()
        left = lambda: db.execute("SELECT record_id, event_type, revision FROM events ORDER BY sequence").fetchall()
        first_delete = db.execute("SELECT record FROM events WHERE event_type='delete'").fetchall()
        self.assertEqual(tidy.drop_duplicate_updates(self.engine.store.database)["dropped"], 4)
        self.assertEqual([e for e in left() if e[0] == "r1"], [("r1", "ingest", 1), ("r1", "update", 4), ("r1", "update", 6)])  # the first, the change, the newest
        self.assertEqual([e for e in left() if e[0] == "r2"], [("r2", "ingest", 1), ("r2", "delete", 2), ("r2", "update", 3), ("r2", "update", 4)])  # the dup after the create goes; the delete and what follows it stay
        self.assertEqual(len([e for e in left() if e[0] in ("r3", "r4", "r5")]), 2 + 3 + 4)  # newest event, a change back and a pruned stub are never touched
        self.assertEqual(db.execute("SELECT record FROM events WHERE event_type='delete'").fetchall(), first_delete)
        self.assertEqual(db.execute("SELECT count(*) FROM edge_events").fetchone(), (1,))
        self.assertEqual(tidy.drop_duplicate_updates(self.engine.store.database)["dropped"], 0)  # a second run finds nothing

    def test_old_typer_rows_go_new_ones_stay(self):
        db = self.db()
        G.ensure(db)
        db.execute("INSERT INTO typer_queue(src,dst,ts) VALUES ('a','b','2026-11-29T09:36:48+00:00'), ('c','d',?)", (G.now(),))
        db.commit()
        self.assertEqual(tidy.drop_old_typer_rows(self.engine.store.database, 7), 1)
        self.assertEqual(db.execute("SELECT src FROM typer_queue").fetchall(), [("c",)])

    def test_cli_dry_run_changes_nothing_and_reports_both_counts(self):
        import hashlib
        import subprocess
        db = self.db()
        for kind, rev in (("ingest", 1), ("update", 2), ("update", 3)):
            self.add(db, "r1", kind, rev)
        db.commit()
        path = self.engine.store.database
        run = lambda *a: json.loads(subprocess.run([sys.executable, str(Path(tidy.__file__)), "--db", str(path), *a], capture_output=True, text=True, check=True).stdout)
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        out = run("--dry-run")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)  # not a byte changed
        self.assertEqual((out["dry_run"], out["events_before"], out["events_after"]), (True, 3, 2))
        out = run()
        self.assertEqual((out["events_before"], out["events_after"]), (3, 2))
        self.assertEqual(db.execute("SELECT count(*) FROM events").fetchone(), (2,))

    def test_sweep_daily_runs_once_a_day(self):
        db = self.db()
        G.ensure(db)
        old = "2026-11-29T09:36:48+00:00"
        db.execute("INSERT INTO typer_queue(src,dst,ts) VALUES ('a','b',?)", (old,))
        db.commit()
        t0 = time.time()
        self.assertEqual(tidy.sweep_daily(self.state, t0), 1)
        db.execute("INSERT INTO typer_queue(src,dst,ts) VALUES ('c','d',?)", (old,))
        db.commit()
        self.assertIsNone(tidy.sweep_daily(self.state, t0 + 3600))  # not due: the row stays
        self.assertEqual(db.execute("SELECT count(*) FROM typer_queue").fetchone(), (1,))
        self.assertEqual(tidy.sweep_daily(self.state, t0 + 86401), 1)  # a day later
        (self.state / "typer-sweep.json").write_text("{torn", encoding="utf-8")
        self.assertEqual(tidy.sweep_daily(self.state, t0 + 86402), 0)  # a torn marker counts as due

    def test_sweep_keeps_rows_while_the_typer_is_on_and_a_future_marker_is_due(self):
        db = self.db()
        G.ensure(db)
        db.execute("INSERT INTO typer_queue(src,dst,ts) VALUES ('a','b','2026-11-29T09:36:48+00:00')")
        db.commit()
        (self.state / "llm-config.json").write_text('{"graph_typer": true}', encoding="utf-8")
        self.assertIsNone(tidy.sweep_daily(self.state, time.time()))  # an enabled typer reads its queue: nothing dropped
        self.assertEqual(db.execute("SELECT count(*) FROM typer_queue").fetchone(), (1,))
        (self.state / "llm-config.json").write_text('{}', encoding="utf-8")
        (self.state / "typer-sweep.json").write_text('{"at": %f}' % (time.time() + 30 * 86400), encoding="utf-8")
        self.assertEqual(tidy.sweep_daily(self.state, time.time()), 1)  # a marker from a clock that ran ahead does not block

    def test_a_torn_event_is_kept_and_does_not_stop_the_tidy(self):
        db = self.db()
        db.execute("CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, event_type TEXT, record_id TEXT, revision INTEGER, record TEXT)")
        for rev, body in enumerate(['{"id":"x","t":1,"revision":1}', '{torn', '{"id":"x","t":1,"revision":3}', '{"id":"x","t":1,"revision":4}'], 1):
            db.execute("INSERT INTO events(event_type,record_id,revision,record) VALUES (?,?,?,?)", ('create' if rev == 1 else 'update', 'x', rev, body))
        db.commit()
        tidy.drop_duplicate_updates(self.engine.store.database)
        self.assertIn(('{torn',), db.execute("SELECT record FROM events").fetchall())


if __name__ == "__main__":
    unittest.main()
