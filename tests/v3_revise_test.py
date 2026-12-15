#!/usr/bin/env python3
"""Revision (phase 2 core): the capture refusal, the review walk on every root event, the read paths' review line, the scan and the property test of the walk.
CLI tests run the real command on a temporary store; walk tests use the real graph functions on a temporary database. No model."""
import json
import os
import random
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "template/.claude/scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "tests"))
sys.dont_write_bytecode = True
from frame_util import unframe  # noqa: E402
import memrove_v3_graph as G  # noqa: E402
import memrove_v3_revise as revise  # noqa: E402

A_TEXT = "Use zebrafish queue for ingestion pipeline"
B_TEXT = "Cache the zebrafish ingestion results for one hour"
C_TEXT = "Warm the ingestion cache before the nightly run"
PROV = G.provenance("agent:test", "agent")


class Cli(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp = Path(tmp.name).resolve()
        self.vault, self.state, self.proj = tmp / "Vault", tmp / "state", tmp / "work" / "myproj"
        self.vault.mkdir()
        (self.proj / ".git").mkdir(parents=True)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "MEMROVE"))}
        self.env.update(HOME=str(tmp), CLAUDE_CODE_SESSION_ID="s1", MEMROVE_NO_LLM="1")

    def cli(self, cmd, *a, ok=True, session="s1"):
        extra = ["--cwd", str(self.proj)] if cmd in ("remember", "card", "reason") else []
        env = {**self.env, "CLAUDE_CODE_SESSION_ID": session}
        p = subprocess.run([sys.executable, str(ROOT / "scripts/memrove_v3.py"), "--vault", str(self.vault), "--state", str(self.state), cmd, *a, *extra],
                           env=env, capture_output=True, text=True)
        p.stdout = unframe(p.stdout)
        if ok:
            self.assertEqual(p.returncode, 0, p.stderr)
        return p

    def save(self, text, *a, kind="decision", session="s1", ok=True):
        p = self.cli("remember", text, "--kind", kind, *a, session=session, ok=ok)
        return p.stdout.strip(), p

    def sql(self, q, *args):
        with sqlite3.connect(self.state / "memory.sqlite3") as db:
            return db.execute(q, args).fetchall()

    def payload(self, rid):
        return json.loads(self.sql("SELECT payload FROM records WHERE id=?", rid)[0][0])

    def engine(self):
        from memrove_v3_sync import SyncEngine
        return SyncEngine(self.vault, self.state)

    def chain(self):
        """A <- B <- C by explicit rests-on links (B rests on A, C rests on B), written through the CLI."""
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        b, _ = self.save(B_TEXT, "--rests-on", a, "--why-link", "caches the queue results")
        c, _ = self.save(C_TEXT, "--rests-on", b, "--why-link", "warms that cache")
        return a, b, c

    def payload_set(self, rid, **fields):
        self.sql("UPDATE records SET payload=json_patch(payload, ?) WHERE id=?", json.dumps(fields), rid)

    def rows(self, state="open"):
        return {(r[0], r[1]): r[2:] for r in self.sql("SELECT rid, root, kind, depth, via FROM review WHERE state=?", state)}


class Capture(Cli):
    def test_refusal_keeps_the_text_and_lists_candidates(self):
        a, _ = self.save(A_TEXT)                    # nothing opened yet: saves
        self.cli("show", a)                         # the session opens A
        b, p = self.save(B_TEXT, "--why", "cheaper reads", ok=False)
        self.assertEqual(p.returncode, 2)
        self.assertEqual(b, "")
        self.assertIn(a, p.stderr)
        self.assertIn(f"memrove remember '{B_TEXT}' --kind decision --why 'cheaper reads'", p.stderr)   # the full command, text included
        self.assertIn("--rests-on none", p.stderr)
        self.assertIn(f"--replaces {a}", p.stderr)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE json_extract(payload,'$.text') LIKE ?", f"%{B_TEXT}%"), [(0,)])   # refused: nothing saved

    def test_answers_save_and_none_is_marked(self):
        a, _ = self.save(A_TEXT)
        self.cli("show", a)
        b, _ = self.save(B_TEXT, "--rests-on", "none")
        self.assertTrue(self.payload(b)["rests_on_none"])
        self.assertEqual(self.sql("SELECT src, dst, origin FROM graph_edges WHERE type='consulted'"), [(b, a, "auto")])   # code records what the session had open
        c, _ = self.save(C_TEXT, "--rests-on", a, "--why-link", "builds on it")
        self.assertEqual(self.sql("SELECT dst FROM graph_edges WHERE src=? AND type='rests_on'", c), [(a,)])
        self.assertEqual(self.sql("SELECT count(*) FROM graph_edges WHERE src=? AND type='consulted'", c), [(0,)])   # an id the save names is not duplicated
        self.assertNotIn("consulted", self.cli("show", c).stdout)

    def test_no_candidates_and_other_kinds_save(self):
        a, _ = self.save(A_TEXT)
        self.cli("show", a)
        _, p = self.save("A fresh session opened nothing", session="s2")
        self.assertEqual(p.returncode, 0)
        _, p = self.save("A lesson is not refused", kind="lesson")
        self.assertEqual(p.returncode, 0)

    def test_none_stands_alone(self):
        p = self.cli("remember", B_TEXT, "--kind", "decision", "--rests-on", "none", "--rests-on", "x", "--why-link", "w", ok=False)
        self.assertNotEqual(p.returncode, 0)


class Walk(Cli):
    def replace(self, rid, text="Use the plain queue for ingestion"):
        new, _ = self.save(text, "--replaces", rid)
        return new

    def test_close_walks_dependents_and_restore_makes_the_line_vanish(self):
        a, b, c = self.chain()
        d = self.replace(a)
        self.assertEqual(self.rows(), {(b, a): ("close", 1, a), (c, a): ("close", 2, b)})   # depth 2 reached through B
        line = self.cli("show", b).stdout
        self.assertIn(f"review: rests on {a} (closed: superseded by {d})", line)
        self.assertIn(f"settle {b} {a} --keep | --retire", line)
        self.cli("settle", d, a, "--undo")          # A restored: the row stays, the line goes (read predicate)
        self.assertNotIn("review:", self.cli("show", b).stdout)

    def test_keep_needs_a_reason_answers_one_closure_and_clears_downstream(self):
        a, b, c = self.chain()
        self.replace(a)
        self.assertNotEqual(self.cli("settle", b, a, "--keep", ok=False).returncode, 0)   # no reason
        self.cli("settle", b, a, "--keep", "--why-link", "the queue choice is unchanged")
        self.assertEqual(self.rows("kept")[(b, a)][0], "close")
        self.assertEqual(self.rows(), {})                 # C was reached only through B: its row clears
        self.assertEqual(self.rows("void").keys(), {(c, a)})
        self.assertNotIn("review:", self.cli("show", b).stdout)
        self.cli("settle", b, a, "--undo")                # the keep taken back
        self.assertEqual(set(self.rows()), {(b, a), (c, a)})
        self.assertIn("review:", self.cli("show", c).stdout)

    def test_keep_answers_one_closure_only(self):
        a, b, _ = self.chain()
        d = self.replace(a)
        self.cli("settle", b, a, "--keep", "--why-link", "still holds")
        self.cli("settle", d, a, "--undo")                # A back, then closed again for another cause: a new close seq
        e = self.replace(a, "Use the third queue for ingestion")
        self.assertEqual(self.sql("SELECT state FROM review WHERE rid=? AND root=? AND kind='close' ORDER BY ref", b, a), [("kept",), ("open",)])   # the old keep does not answer the new closure
        self.assertIn(f"review: rests on {a} (closed: superseded by {e}", self.cli("show", b).stdout)

    def test_keep_on_a_text_row_opens_nothing_for_a_link_made_after_the_edit(self):   # diff-review-21 I1
        a, b, _ = self.chain()
        from memrove_v3_projections import update_record
        update_record(self.engine(), a, {"text": A_TEXT + " and the dead-letter queue"})
        d, _ = self.save("Alert on dead-letter depth", "--rests-on", a, "--why-link", "reads the new queue")
        self.cli("settle", b, a, "--keep", "--why-link", "the queue choice is unchanged")
        self.assertEqual(self.rows(), {})                 # D linked to the new text: it was never under review

    def test_retire_walks_on_and_cause_filter(self):
        a, b, c = self.chain()
        self.replace(a)
        self.cli("settle", b, a, "--retire")
        self.assertEqual(self.payload(b)["status"], "retired")
        self.assertEqual(self.rows("retired").keys(), {(b, a)})
        self.assertIn((c, b), self.rows())                # C now rests on a retired record
        self.assertEqual(self.sql("SELECT state FROM review WHERE rid=? AND root=?", c, b), [("open",)])
        self.assertNotIn(f"rests on {b}", self.cli("show", c).stdout)                        # a retired close prints on no read path (C still shows A's line) ...
        self.assertIn(f"review: rests on {b} (closed: retired)", self.cli("why", c).stdout)  # ... only `why` lists it

    def test_premise_sha_covers_text_not_the_rule_name(self):   # state-audit B2: 1,686 of 2,397 live decisions carry a J1 `rule`, which record_text preferred over `text`
        a, b, _ = self.chain()
        eng = self.engine()
        from memrove_v3_projections import update_record
        update_record(eng, a, {"rule": "zebrafish queue"})   # a J1 stamp of the short name alone: no premise text changed
        self.assertEqual(self.sql("SELECT count(*) FROM review"), [(0,)])
        update_record(eng, a, {"rule": "zebrafish queue v2", "quote": "a user quote"})
        self.assertEqual(self.sql("SELECT count(*) FROM review"), [(0,)])
        revise.scan(eng, self.state, force=True)   # the scan finds none either
        self.assertEqual(self.sql("SELECT count(*) FROM review"), [(0,)])

    def test_the_sha_upgrade_rehashes_old_bases_and_opens_no_row(self):   # diff-review-23 I1: a store written by the old rule
        import hashlib
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        self.payload_set(a, rule="zebrafish queue")
        b, _ = self.save(B_TEXT, "--rests-on", a, "--why-link", "caches the queue results")
        old = hashlib.sha256("zebrafish queue".encode()).hexdigest()[:16]   # the old rule hashed `rule` before `text`
        with sqlite3.connect(self.state / "memory.sqlite3") as db:   # put the store back to the pre-upgrade shape
            db.execute("UPDATE review_basis SET sha=?", (old,))
            db.execute("ALTER TABLE review_basis DROP COLUMN sha_v")
        eng = self.engine()
        with eng.store._connect() as db:
            G.ensure(db)
        self.assertEqual(self.sql("SELECT sha FROM review_basis WHERE rid=? AND root=?", b, a), [(revise.sha_of(self.payload(a)),)])
        revise.scan(eng, self.state, force=True)
        self.assertEqual(self.sql("SELECT count(*) FROM review"), [(0,)])

    def test_a_text_edit_of_a_premise_with_a_rule_opens_a_row(self):
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        self.payload_set(a, rule="zebrafish queue")      # as the J1 job leaves it, before anything rests on A
        b, _ = self.save(B_TEXT, "--rests-on", a, "--why-link", "caches the queue results")
        from memrove_v3_projections import update_record
        update_record(self.engine(), a, {"text": A_TEXT + " and the dead-letter queue"})
        self.assertEqual(self.sql("SELECT rid, kind, depth FROM review WHERE root=?", a), [(b, "text", 1)])

    def test_other_root_events(self):
        a, b, _ = self.chain()
        eng = self.engine()
        from memrove_v3_projections import update_record
        update_record(eng, a, {"text": A_TEXT + " and the dead-letter queue"})
        self.assertEqual(self.sql("SELECT rid, kind, depth FROM review WHERE root=?", a), [(b, "text", 1)])
        self.assertIn(f"review: rests on {a} (text changed)", self.cli("show", b).stdout)
        update_record(eng, a, {"text": A_TEXT})           # edited back: the row goes void at the next scan/edit
        self.assertEqual(self.sql("SELECT state FROM review WHERE kind='text'"), [("void",)])
        update_record(eng, a, {"reassess": {"by": "other-1", "reason": "weaker evidence", "at": "2026-12-01"}})
        self.assertEqual(self.sql("SELECT rid, kind FROM review WHERE root=? AND state='open'", a), [(b, "reassess")])
        self.assertIn("(model-advised)", self.cli("show", b).stdout)
        self.assertEqual(self.payload(a)["status"], "active")   # advice only: nothing was closed
        with eng.store._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            revise.sync_checks(db, {a: {"ok": False, "since": 7, "at": 9}})
        self.assertEqual(self.sql("SELECT rid FROM review WHERE kind='check' AND state='open'"), [(b,)])
        with eng.store._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            revise.sync_checks(db, {a: {"ok": True, "at": 10}})
        self.assertEqual(self.sql("SELECT state FROM review WHERE kind='check'"), [("void",)])

    def test_walk_failure_never_blocks_the_close_and_the_scan_finds_it(self):
        a, b, c = self.chain()
        with mock.patch.object(revise, "walk_close", side_effect=RuntimeError("table locked")):
            with self.engine().store._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                G.close_edges(db, a, "2026-12-13", "status:rejected")
        self.assertEqual(self.sql("SELECT count(*) FROM review"), [(0,)])
        self.assertEqual(self.sql("SELECT count(*) FROM record_closes WHERE rid=?", a), [(1,)])   # the close itself stands
        self.payload_set(a, status="rejected")
        out = revise.scan(self.engine(), self.state, force=True)
        self.assertEqual({r[0] for r in self.sql("SELECT rid FROM review WHERE state='open'")}, {b, c})   # B directly, C through B
        self.assertGreaterEqual(out["closes"], 1)

    def test_link_to_a_closed_premise_is_flagged_at_once(self):
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        self.replace(a)
        b, _ = self.save(B_TEXT, "--rests-on", a, "--why-link", "late link", session="s2")
        self.assertEqual(self.rows(), {(b, a): ("close", 1, a)})


class Scan(Cli):
    def test_scan_backfills_is_idempotent_and_writes_its_marker_after_success(self):
        a, b, _ = self.chain()
        self.payload_set(a, status="rejected")
        with mock.patch.object(revise, "walk_close"):   # a close that bypassed the walk: its log row only
            with self.engine().store._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                G.close_edges(db, a, "2026-12-13", "status:rejected")
        self.assertEqual(self.sql("SELECT count(*) FROM review"), [(0,)])
        self.assertFalse((self.state / "revise-scan.json").exists())
        first = revise.scan(self.engine(), self.state)
        self.assertGreaterEqual(first["closes"], 1)
        marker = json.loads((self.state / "revise-scan.json").read_text())
        self.assertEqual(marker["rows"], first["rows"])
        before = self.sql("SELECT * FROM review ORDER BY rid, root")
        self.assertIsNone(revise.scan(self.engine(), self.state))            # not due again today
        revise.scan(self.engine(), self.state, force=True)                   # forced: the same rows
        self.assertEqual(self.sql("SELECT * FROM review ORDER BY rid, root"), before)
        (self.state / "revise-scan.json").write_text(json.dumps({"at": time.time() + 99999}))   # a marker from the future is due
        self.assertIsNotNone(revise.scan(self.engine(), self.state))

    def test_scan_marker_stays_unwritten_when_a_step_fails(self):
        self.chain()
        with mock.patch.object(revise, "text_step", side_effect=sqlite3.OperationalError("database is locked")):
            with self.assertRaises(RuntimeError):
                revise.scan(self.engine(), self.state)
        self.assertFalse((self.state / "revise-scan.json").exists())

    def test_worker_drain_runs_the_scan(self):
        self.chain()
        from memrove_v3_hook import drain_queue
        self.assertEqual(drain_queue(self.vault, self.state)["failed"], 0)
        self.assertTrue((self.state / "revise-scan.json").exists())

    def test_nightly_reflect_runs_the_scan(self):
        self.chain()
        p = self.cli("reflect", "--apply")
        self.assertIn("revise", json.loads(p.stdout))
        self.assertTrue((self.state / "revise-scan.json").exists())


class ReadPaths(Cli):
    """One test per read path: show, search, recall, subrecall, card, why print the review line; the reader filter and the cause filter hold."""

    def world(self):
        a, b, _ = self.chain()
        d, _ = self.save("Use the plain queue for ingestion", "--replaces", a)
        return a, b, d

    def test_show(self):
        a, b, d = self.world()
        self.assertEqual(json.loads(self.cli("show", b).stdout)["review"].split(" - ")[0], f"review: rests on {a} (closed: superseded by {d})")

    def test_search(self):
        a, b, d = self.world()
        out = self.cli("search", "cache zebrafish ingestion results").stdout
        self.assertRegex(out, rf"rec:{b}\|[^\n]*\n  review: rests on {a} \(closed: superseded by {d}\)")

    def test_why(self):
        a, b, d = self.world()
        self.assertIn(f"review: rests on {a} (closed: superseded by {d})", self.cli("why", b).stdout)

    def test_card(self):
        a, b, d = self.world()
        out = self.cli("card", "--did", "x", "--next", "y").stdout
        self.assertIn("basis changed", out)
        self.assertIn(b, out)

    def test_recall(self):
        import memrove_v3 as v3
        import memrove_v3_recall as recall
        self.world()
        _ = v3
        store = recall.StateStore(self.state)
        # the recall card of a record under review carries its line; a record with none does not (cards are matched by words, so ask with the record's own words)
        elsewhere = self.proj.parent / "elsewhere"   # recall serves other projects' records
        (elsewhere / ".git").mkdir(parents=True)
        with mock.patch.dict(os.environ, {"MEMROVE_RECALL_MODE": "gate", "MEMROVE_NO_RECALL": "0"}):
            out = recall.recall(store, "cache the zebrafish ingestion results for one hour please", str(elsewhere), "sx")
        self.assertIn("review: rests on", out)

    def test_subrecall(self):
        import memrove_v3_subrecall as sr
        a, b, d = self.world()
        items = [{"id": f"rec:{b}", "date": "2026-12-13", "kind": "decision", "text": B_TEXT, "user": False, "score": 0}]
        with mock.patch.object(sr, "recall", return_value=items), mock.patch("memrove_v3_neighbours.newer", return_value={}):
            text = sr.block(str(self.state), "cache zebrafish ingestion results", "myproj")
        self.assertIn(f"[review: rests on {a} (closed: superseded by {d})", text)

    def test_session_start_line(self):
        import memrove_v3_hook as hook
        payload = {"source": "startup", "cwd": str(self.proj)}
        self.assertEqual(hook.session_start(self.state, payload, self.vault)[1]["review"], "")   # nothing under review: no line
        a, b, d = self.world()
        text, slots = hook.session_start(self.state, payload, self.vault)
        self.assertRegex(slots["review"], rf"^2 under review in myproj: obs-\S+ obs-\S+ \(memrove why <id>\)\n$")   # B directly, C through B
        self.assertIn(b, slots["review"])
        self.assertIn(slots["review"], text)
        self.assertEqual(hook.session_start(self.state, {**payload, "cwd": str(self.proj.parent / "elsewhere")}, self.vault)[1]["review"], "")   # another project: none

    def test_reader_filter_and_cause_filter(self):
        a, b, d = self.world()
        with sqlite3.connect(self.state / "memory.sqlite3") as db:
            self.assertIn(a, revise.line(db, b))
            self.assertEqual(revise.line(db, b, ok=lambda i: i != a), "")                      # a reader that may not see the root gets no line
            self.assertIn("superseded", revise.line(db, b, ok=lambda i: i != d))                 # ... and no replacer id it may not see
            self.assertNotIn(d, revise.line(db, b, ok=lambda i: i != d))
            db.execute("UPDATE records SET payload=json_patch(payload,'{\"status\":\"deleted_by_user\"}') WHERE id=?", (a,))
            self.assertEqual(revise.line(db, b), f"review: its basis was removed - see memrove why {b}")   # no id, no cause
            db.execute("UPDATE record_closes SET cause='status:dropped_llm' WHERE rid=?", (a,))
            db.execute("UPDATE records SET payload=json_patch(payload,'{\"status\":\"dropped_llm\"}') WHERE id=?", (a,))
            self.assertEqual(revise.line(db, b), "")                                             # dropped_llm: `why` only
            self.assertIn("closed: dropped_llm", "".join(revise.all_lines(db, b)))                 # ... and `why` lists it


class AuditFixes(Cli):
    """The seven breaks of the phase 2 state audit (docs/state/2026-12-13-state-maintain-phase2-merge.md, D1-D7)."""

    def closed_root_with_two(self):
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        b, _ = self.save(B_TEXT, "--rests-on", a, "--why-link", "x1")
        c, _ = self.save(C_TEXT, "--rests-on", a, "--why-link", "x2")
        r, _ = self.save("Use the plain queue for ingestion", "--replaces", a)
        return a, b, c, r

    def test_d1_a_late_link_to_a_closed_root_keeps_the_other_open_rows(self):
        a, b, c, _ = self.closed_root_with_two()
        d, _ = self.save("Batch the zebrafish nightly warm-up in one pass", "--rests-on", a, "--why-link", "late link", session="s2")
        self.assertEqual(set(self.rows()), {(b, a), (c, a), (d, a)})   # was: (b, a) and (c, a) went void

    def test_d1_a_keep_keeps_the_row_raised_at_link_time(self):
        a, b, c, _ = self.closed_root_with_two()
        d, _ = self.save("Batch the zebrafish nightly warm-up in one pass", "--rests-on", a, "--why-link", "late link", session="s2")
        self.cli("settle", b, a, "--keep", "--why-link", "still holds")
        self.assertEqual(set(self.rows()), {(c, a), (d, a)})
        self.cli("settle", b, a, "--undo")
        self.assertEqual(set(self.rows()), {(b, a), (c, a), (d, a)})

    def test_d2_graph_link_rests_on_to_a_closed_root_raises_a_row_and_a_basis(self):
        a, b, c, _ = self.closed_root_with_two()
        d, _ = self.save("Batch the zebrafish nightly warm-up in one pass", "--rests-on", "none", session="s2")
        self.cli("graph", "link", d, a, "--type", "rests_on", "--why", "late")
        self.assertEqual(set(self.rows()), {(b, a), (c, a), (d, a)})
        self.assertEqual(self.sql("SELECT count(*) FROM review_basis WHERE rid=? AND root=?", d, a), [(1,)])

    def test_d3_undo_after_a_retire_is_refused_and_changes_nothing(self):
        a, b, c, _ = self.closed_root_with_two()
        self.cli("settle", b, a, "--retire")
        p = self.cli("settle", b, a, "--undo", ok=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("retired", p.stderr)
        self.assertEqual(self.sql("SELECT count(*) FROM graph_edges WHERE src=? AND dst=? AND type='rests_on'", b, a), [(1,)])   # the premise link stays
        self.assertEqual(self.sql("SELECT state FROM review WHERE rid=? AND root=?", b, a), [("retired",)])
        self.assertEqual(self.payload(b)["status"], "retired")

    def test_d4_a_scan_that_shares_the_marker_temp_with_another_does_not_raise(self):
        a, b, c, _ = self.closed_root_with_two()
        eng, real, inner = self.engine(), Path.write_text, {"on": False}

        def write(path, *args, **kw):
            res = real(path, *args, **kw)
            if path.name.startswith(revise.MARKER) and path.name.endswith(".tmp") and not inner["on"]:
                inner["on"] = True
                revise.scan(eng, self.state, force=True)   # the other process finishes first
            return res
        with mock.patch.object(Path, "write_text", write):
            revise.scan(eng, self.state, force=True)
        self.assertEqual(sorted(p.name for p in self.state.glob("revise-scan.json*")), ["revise-scan.json"])   # no temp file is left

    def test_d5_a_timed_out_check_is_not_a_failure(self):
        import memrove_v3_checks as ch
        a, b, _ = self.chain()
        self.assertIsNone(ch.run("python3 -c \"import time; time.sleep(5)\"", timeout=1)[0])
        self.payload_set(a, check="ls /")
        eng = self.engine()
        with mock.patch.object(ch, "run", return_value=(None, "timed out after 5s")):
            cache = ch.run_all(eng.store, self.state)
        self.assertIsNone(cache[a]["ok"])
        self.assertEqual(self.rows(), {})
        self.assertEqual(ch.failing(self.state), {})
        with mock.patch.object(ch, "run", return_value=(False, "exit 1")):
            cache = ch.run_all(eng.store, self.state)
        since = cache[a]["since"]
        self.assertEqual(set(self.rows()), {(b, a)})
        with mock.patch.object(ch, "run", return_value=(None, "timed out after 5s")):   # a timeout after a real failure keeps that verdict and its row
            cache = ch.run_all(eng.store, self.state)
        self.assertEqual((cache[a]["ok"], cache[a]["since"]), (False, since))
        self.assertEqual(set(self.rows()), {(b, a)})

    def test_d6_hard_forget_of_a_root_flags_its_dependents(self):
        import memrove_core as core
        a, b, c = self.chain()
        core.Core(self.vault, self.state).forget(a, "hard")
        self.assertEqual(set(self.rows()), {(b, a), (c, a)})   # C rests on the deleted premise through B
        revise.scan(self.engine(), self.state, force=True)
        self.assertEqual(set(self.rows()), {(b, a), (c, a)})   # the scan keeps them
        shown = self.cli("show", b).stdout
        self.assertIn("review: its basis was removed", shown)
        self.assertNotIn(a, shown.split("review:")[1])          # no id of the forgotten record

    def test_d6_hard_forget_clears_a_keep_reason_that_quotes_the_record(self):
        import memrove_core as core
        a, b, _ = self.chain()
        self.replace_root(a)
        self.cli("settle", b, a, "--keep", "--why-link", "zebrafish queue still holds")
        core.Core(self.vault, self.state).forget(a, "hard")
        self.assertEqual(self.sql("SELECT why FROM review WHERE rid=? AND root=?", b, a), [(None,)])

    def test_d6_a_forgotten_dependent_leaves_no_open_row(self):   # diff-review-22 I1
        import memrove_core as core
        a, b, c = self.chain()
        core.Core(self.vault, self.state).forget(a, "hard")
        core.Core(self.vault, self.state).forget(b, "hard")
        revise.scan(self.engine(), self.state, force=True)
        self.assertEqual(set(self.rows()), {(c, a), (c, b)})   # B's own row is gone; C lost both premises

    def test_a_text_row_of_a_root_that_left_the_store_goes_void(self):   # diff-review-22 I2: not a hard forget, the record may come back
        a, b, _ = self.chain()
        from memrove_v3_projections import update_record
        update_record(self.engine(), a, {"text": A_TEXT + " and the dead-letter queue"})
        self.assertEqual(set(self.rows()), {(b, a)})
        self.sql("DELETE FROM records WHERE id=?", a)
        revise.scan(self.engine(), self.state, force=True)
        self.assertEqual(self.rows(), {})

    def replace_root(self, rid):
        return self.save("Use the plain queue for ingestion", "--replaces", rid)[0]

    def test_d7_a_failing_check_whose_stamp_changes_keeps_one_open_row(self):
        a, b, _ = self.chain()
        with self.engine().store._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            revise.sync_checks(db, {a: {"ok": False, "at": 100}})
            revise.sync_checks(db, {a: {"ok": False, "since": 200, "at": 100}})   # the cache gained its `since` stamp
        self.assertEqual(self.sql("SELECT ref, state FROM review WHERE kind='check' ORDER BY ref"), [("100", "void"), ("200", "open")])
        self.assertEqual(self.cli("show", b).stdout.count("(check failing)"), 1)


class Property(unittest.TestCase):
    """The walk on random graphs: flagged set = reverse reachability over allowed edges (agent, owner, save-time code rests_on, open) within the depth cap, minus what a keep verdict
    bars; near, model-typed, consulted, refines and closed edges never flag."""

    def run_case(self, rnd):
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE records(id TEXT PRIMARY KEY, payload TEXT)")
        G.ensure(db)
        n = rnd.randint(2, 9)
        nodes = [f"n{i}" for i in range(n)]
        for _ in range(rnd.randint(0, 3 * n)):
            s, d = rnd.sample(nodes, 2)
            typ = rnd.choice(["rests_on"] * 4 + ["near", "consulted", "refines", "relates"])
            origin = rnd.choice(["agent", "owner", "auto", "model", "typed"])
            closed = rnd.random() < 0.15
            db.execute("INSERT OR IGNORE INTO graph_edges(src,dst,type,why,prov,ts,valid_from,origin,valid_to) VALUES (?,?,?,?,?,?,?,?,?)",
                       (s, d, typ, "w", "{}", "t", "t", origin, "2026-01-01" if closed else None))
        allowed = {(s, d) for s, d in db.execute("SELECT src,dst FROM graph_edges WHERE type='rests_on' AND valid_to IS NULL AND origin IN ('agent','owner','auto')")}
        root = nodes[0]
        barriers = {x for x in nodes[1:] if rnd.random() < 0.25}
        for b in barriers:
            db.execute("INSERT INTO review(rid,root,kind,ref,state,ts) VALUES (?,?,'close','1','kept','t')", (b, root))
        first = [s for s, d in allowed if d == root]
        revise.reconcile(db, root, "close", "1", first)
        got = {r for (r,) in db.execute("SELECT rid FROM review WHERE state='open'")}
        # oracle: breadth-first over `allowed`, barriers reached but not passed, depth <= MAX_DEPTH
        seen, layer, expect = {root}, [root], set()
        for _ in range(revise.MAX_DEPTH):
            nxt = []
            for node in layer:
                for s, d in allowed:
                    if d == node and s not in seen:
                        seen.add(s)
                        expect.add(s)
                        if s not in barriers:
                            nxt.append(s)
            layer = nxt
        self.assertEqual(got, expect - barriers, (sorted(allowed), sorted(barriers)))
        rows = db.execute("SELECT count(*), count(DISTINCT rid) FROM review WHERE state='open'").fetchone()
        self.assertEqual(rows[0], rows[1])   # one row per record: cycles end
        # a second run changes nothing
        revise.reconcile(db, root, "close", "1", first)
        self.assertEqual({r for (r,) in db.execute("SELECT rid FROM review WHERE state='open'")}, got)

    def test_walk_matches_reverse_reachability(self):
        try:
            from hypothesis import given, settings, strategies as st
        except ImportError:
            for seed in range(300):   # no hypothesis installed: a seeded random sweep of the same property
                self.run_case(random.Random(seed))
            return

        @settings(max_examples=int(os.environ.get("MAX_EXAMPLES", 300)), deadline=None)
        @given(st.integers(min_value=0, max_value=10 ** 9))
        def prop(seed):
            self.run_case(random.Random(seed))
        prop()

    def test_depth_cap_marks_truncated_and_cycles_end(self):
        db = sqlite3.connect(":memory:")
        G.ensure(db)
        chain = [f"n{i}" for i in range(9)]   # n8 rests on n7 ... n1 rests on n0 (the root); n0 rests on n8: a cycle
        for lo, hi in zip(chain, chain[1:]):
            db.execute("INSERT INTO graph_edges(src,dst,type,why,prov,ts,valid_from,origin) VALUES (?,?,'rests_on','w','{}','t','t','agent')", (hi, lo))
        db.execute("INSERT INTO graph_edges(src,dst,type,why,prov,ts,valid_from,origin) VALUES ('n0','n8','rests_on','w','{}','t','t','agent')")
        revise.reconcile(db, "n0", "close", "1", ["n1"])
        self.assertEqual(db.execute("SELECT rid, depth, truncated FROM review ORDER BY depth").fetchall(),
                         [("n1", 1, 0), ("n2", 2, 0), ("n3", 3, 0), ("n4", 4, 0), ("n5", 5, 1)])


if __name__ == "__main__":
    unittest.main()
