#!/usr/bin/env python3
"""`memrove delete`: the real CLI as a subprocess on a temporary store (no model): tombstone, the owner gate, --hard, --dry, --undo, review flags, audit row, doctor line."""
import json
import sqlite3
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.path.insert(0, str(ROOT / "tests"))
sys.dont_write_bytecode = True
import memrove_core  # noqa: E402
import memrove_v3_chatlog as chatlog  # noqa: E402
import memrove_v3_delete as delete  # noqa: E402
from v3_revise_test import A_TEXT, B_TEXT, Cli  # noqa: E402

SAID = "Never keep the zebrafish queue anywhere near production"   # the owner's words, in the chat log
OWN = "The zebrafish queue stays out of production"


class Delete(Cli):
    def setUp(self):
        super().setUp()
        chatlog.append(self.state, [{"kind": "user", "text": f"ok. {SAID}, thanks", "date": "2026-10-07T10:00:00+00:00", "src": "claude", "k": "c:msg-1"}])

    def audit(self):
        return delete.rows(self.state)   # one dict per op, its pending and done rows folded

    def run_in_process(self, rid, *, owner_ok=False, **kw):
        a = dict(id=rid, why="crash test", hard=False, dry=False, undo=False, project=None, session=None) | kw
        return delete.run(memrove_core.Core(self.vault, self.state), self.state, SimpleNamespace(**a), "claude-code", owner_ok)

    def delete(self, *a, ok=True):
        return self.cli("delete", *a, ok=ok)

    def own(self):
        rid, _ = self.save(OWN, "--user", "--quote", SAID, "--rests-on", "none")
        self.assertEqual(self.payload(rid)["verified_by"], "user_quote")
        return rid

    def test_tombstone_needs_why_keeps_the_row_and_hides_it_from_search_and_show(self):
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        self.assertIn(a, self.cli("search", "zebrafish").stdout)   # control: it is served before
        self.assertNotEqual(self.delete(a, ok=False).returncode, 0)   # no --why
        self.assertEqual(self.payload(a).get("status"), "active")
        self.delete(a, "--why", "a wrong decision")
        p = self.payload(a)
        self.assertEqual((p["status"], bool(p["valid_to"])), ("deleted_by_user", True))
        self.assertNotIn(a, self.cli("search", "zebrafish").stdout)
        shown = self.cli("show", a).stdout
        self.assertIn("DELETED:", shown)
        self.assertIn("deleted_by_user", shown)
        (row,) = self.audit()
        self.assertEqual((row["mode"], row["actor"], row["why"], row["ids"], row["owner"]), ("tombstone", "claude-code", "a wrong decision", [a], False))
        self.assertEqual(row["state"], "done")
        self.assertIn("ts", row)
        self.assertIn("already", self.delete(a, "--why", "again").stdout)   # a second run changes nothing
        self.assertEqual(len(self.audit()), 1)

    def test_an_owner_record_needs_a_quote_found_in_the_chat_log(self):
        r = self.own()
        for extra in ((), ("--user",), ("--user", "--quote", "something the owner never wrote in chat")):
            self.assertNotEqual(self.delete(r, "--why", "x", *extra, ok=False).returncode, 0)
        self.assertEqual(self.payload(r)["status"], "active")
        self.assertEqual(self.audit(), [])
        self.delete(r, "--why", "the owner retracted it", "--user", "--quote", SAID)
        self.assertEqual(self.payload(r)["status"], "deleted_by_user")
        self.assertTrue(self.audit()[0]["owner"])

    def test_hard_needs_the_owner_quote_dry_lists_and_deletes_nothing(self):
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        for extra in ((), ("--user",), ("--user", "--quote", "something the owner never wrote in chat")):
            self.assertNotEqual(self.delete(a, "--hard", "--why", "x", *extra, ok=False).returncode, 0)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE id=?", a), [(1,)])
        dry = json.loads(self.delete(a, "--hard", "--dry").stdout)
        self.assertEqual((dry["dry"], dry["ids"], dry["would_delete"]["records"]), (True, [a], 1))
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE id=?", a), [(1,)])
        self.assertEqual(self.audit(), [])
        self.assertNotEqual(self.delete("--project", "myproj", "--why", "x", ok=False).returncode, 0)   # a scope without --hard
        self.assertNotEqual(self.delete("--project", "myproj", "--hard", "--why", "x", ok=False).returncode, 0)   # a scope without the quote
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE id=?", a), [(1,)])

    def test_hard_erases_the_row_the_text_and_keeps_an_audit_row_without_the_text(self):
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        self.delete(a, "--hard", "--why", f"it said: {A_TEXT}", "--user", "--quote", SAID)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE id=?", a), [(0,)])
        self.assertNotIn(a, self.cli("search", "zebrafish").stdout)
        self.assertGreaterEqual(self.sql("SELECT count(*) FROM forgotten WHERE id=?", a)[0][0], 1)
        (row,) = self.audit()
        self.assertEqual((row["mode"], row["ids"]), ("hard", [a]))
        self.assertNotIn("zebrafish", json.dumps(row))
        self.assertNotEqual(self.delete("--undo", a, ok=False).returncode, 0)   # a hard delete is not restorable

    def test_undo_restores_a_tombstone_made_by_delete_only(self):
        a, b, _ = self.chain()
        self.delete(a, "--why", "wrong")
        self.assertNotIn(a, self.cli("search", "zebrafish queue").stdout)
        self.delete("--undo", a)
        p = self.payload(a)
        self.assertEqual((p["status"], p.get("valid_to") or None), ("active", None))
        self.assertIn(a, self.cli("search", "zebrafish queue").stdout)
        self.assertEqual(self.sql("SELECT count(*) FROM graph_edges WHERE dst=? AND type='rests_on' AND valid_to IS NULL", a), [(1,)])   # B's edge is back
        self.assertNotIn("review:", self.cli("show", b).stdout)
        self.assertEqual([r["mode"] for r in self.audit()], ["tombstone", "undo"])
        self.assertNotEqual(self.delete("--undo", a, ok=False).returncode, 0)   # nothing left to restore
        self.sql("UPDATE records SET payload=json_patch(payload,'{\"status\":\"deleted_by_user\"}') WHERE id=?", a)   # a tombstone the owner's file delete made: no audit row
        self.assertNotEqual(self.delete("--undo", a, ok=False).returncode, 0)

    def test_undo_of_an_owner_tombstone_needs_the_quote_too(self):
        r = self.own()
        self.delete(r, "--why", "retracted", "--user", "--quote", SAID)
        self.assertNotEqual(self.delete("--undo", r, ok=False).returncode, 0)
        self.delete("--undo", r, "--user", "--quote", SAID)
        self.assertEqual(self.payload(r)["status"], "active")

    def test_a_record_resting_on_the_deleted_one_is_flagged_for_review(self):
        a, b, c = self.chain()
        self.assertNotIn("review:", self.cli("show", b).stdout)
        self.delete(a, "--why", "wrong basis")
        self.assertIn("review: its basis was removed", self.cli("show", b).stdout)   # the line a deleted root gets (a retired or superseded one says `rests on <id> (closed: ...)`)
        self.assertEqual({k for k in self.rows()}, {(b, a), (c, a)})   # depth 1 and 2, as a retire does

    def test_doctor_counts_the_audit_rows_by_mode_and_actor(self):
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        b, _ = self.save(B_TEXT, "--rests-on", "none")
        self.delete(a, "--why", "wrong")
        self.delete("--undo", a)
        self.delete(b, "--hard", "--why", "gone", "--user", "--quote", SAID)
        d = json.loads(self.cli("doctor").stdout)["deletes"]
        self.assertEqual((d["total"], d["by_mode"], d["by_actor"]), (3, {"hard": 1, "tombstone": 1, "undo": 1}, {"claude-code": 3}))
        self.assertEqual(d["by_state"], {"done": 3})
        self.assertIn("delete: 3 audit rows", d["line"])

    def test_a_hard_erase_that_stopped_after_its_commit_is_finished_by_rerunning_the_command(self):
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        with mock.patch.object(memrove_core.Core, "_scan_derived", side_effect=RuntimeError("derived scan died")):
            with self.assertRaises(RuntimeError):
                self.run_in_process(a, owner_ok=True, hard=True)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE id=?", a), [(0,)])   # committed
        res = json.loads(self.delete(a, "--hard", "--why", "finish it", "--user", "--quote", SAID).stdout)   # the real command: not "no unique record"
        self.assertTrue(res["resumed"])
        self.assertEqual(sorted(r["state"] for r in self.audit()), ["done", "done"])   # the rerun closes the interrupted row
        self.assertNotEqual(self.delete("nosuchrecord", "--hard", "--why", "typo", "--user", "--quote", SAID, ok=False).returncode, 0)
        self.assertEqual(len(self.audit()), 2)   # a typo is refused before any audit row

    def test_a_kill_between_the_audit_row_and_its_done_marker_leaves_a_tombstone_that_undo_accepts(self):
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        real = delete._end
        with mock.patch.object(delete, "_end", side_effect=lambda *x, **k: (_ for _ in ()).throw(SystemExit("killed")) if x[2] == "done" else real(*x, **k)):
            with self.assertRaises(SystemExit):
                self.run_in_process(a)
        self.assertEqual(self.payload(a)["status"], "deleted_by_user")
        self.assertEqual([r["state"] for r in self.audit()], ["pending"])
        self.delete("--undo", a)
        self.assertEqual(self.payload(a)["status"], "active")

    def test_the_hard_audit_row_withholds_a_why_that_shares_16_characters_with_the_erased_text(self):
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        b, _ = self.save(B_TEXT, "--rests-on", "none")
        c, _ = self.save("Warm the ingestion cache before the nightly run", "--rests-on", "none")
        self.delete(a, "--hard", "--why", "it said: use zebrafish queue for in, which is wrong", "--user", "--quote", SAID)   # part of the text, not all
        self.delete(b, "--hard", "--why", "an old basis", "--user", "--quote", SAID)
        self.assertIn("withheld", self.audit()[0]["why"])
        self.assertEqual(self.audit()[1]["why"], "an old basis")
        self.assertNotIn("zebrafish", json.dumps(self.audit()[0]))

    def test_an_owned_note_needs_no_rewrite_by_delete_or_undo(self):
        # shows why _undo needs no project_record: a tombstone never writes the note file, so the file always says what the restored payload says, and sync keeps both states
        rel, a = "notes/captured/q-zeb1.md", "q-zeb1"   # a memrove-owned note, written the way capture writes one
        self.engine().note_create(rel, "Use zebrafish queue for the owned note", {"project": "myproj", "session": "s1", "status": "active", "origin_type": "agent_inference",
                                                                                  "valid_from": "2026-12-14", "agent": "claude-code", "id": a, "kind": "decision", "key": "zeb"})
        path = self.vault / rel
        before = path.read_bytes()
        self.delete(a, "--why", "wrong")
        self.cli("sync")
        self.assertEqual((self.payload(a)["status"], path.read_bytes() == before), ("deleted_by_user", True))   # a sync does not resurrect it
        self.delete("--undo", a)
        self.cli("sync")
        self.assertEqual((self.payload(a)["status"], path.read_bytes() == before), ("active", True))
    def own_note(self, rid="q-zeb1"):
        self.engine().note_create(f"notes/captured/{rid}.md", "Use zebrafish queue for the owned note", {"project": "myproj", "session": "s1", "status": "active", "origin_type": "agent_inference",
                                                                                                         "valid_from": "2026-12-14", "agent": "claude-code", "id": rid, "kind": "decision", "key": "zeb"})
        return self.vault / f"notes/captured/{rid}.md"

    def test_undo_refuses_an_owner_file_delete_after_a_failed_delete(self):   # audit defect 1, S1
        path = self.own_note()
        with mock.patch.object(memrove_core.Core, "forget", side_effect=sqlite3.OperationalError("database is locked")):
            with self.assertRaises(sqlite3.OperationalError):
                self.run_in_process("q-zeb1")
        path.unlink()
        self.cli("sync")   # the owner deleted the note file: sync tombstones it, no audit row
        self.assertEqual(self.payload("q-zeb1")["status"], "deleted_by_user")
        self.assertNotEqual(self.delete("--undo", "q-zeb1", ok=False).returncode, 0)
        self.assertEqual(self.payload("q-zeb1")["status"], "deleted_by_user")

    def test_undo_refuses_when_the_record_moved_on_since_the_tombstone(self):   # audit defect 1, S4: an undo killed after its commit, then an owner file delete
        path = self.own_note()
        self.delete("q-zeb1", "--why", "w")
        real = delete._end
        with mock.patch.object(delete, "_end", side_effect=lambda *x, **k: (_ for _ in ()).throw(SystemExit("killed")) if x[2] == "done" else real(*x, **k)):
            with self.assertRaises(SystemExit):
                self.run_in_process("q-zeb1", undo=True)
        self.assertEqual(self.payload("q-zeb1")["status"], "active")   # the undo committed; its row stays pending
        path.unlink()
        self.cli("sync")
        self.assertEqual(self.payload("q-zeb1")["status"], "deleted_by_user")
        self.assertNotEqual(self.delete("--undo", "q-zeb1", ok=False).returncode, 0)   # the old tombstone row is not this tombstone

    def test_prior_is_the_record_as_the_tombstone_read_it(self):   # audit defect 2, S2: a retire lands between the audit row and forget
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        real = delete._begin

        def begin(state, row):
            op = real(state, row)
            self.payload_set(a, status="retired", valid_to="2026-12-01")
            return op
        with mock.patch.object(delete, "_begin", begin):
            self.run_in_process(a)
        self.delete("--undo", a)
        p = self.payload(a)
        self.assertEqual((p["status"], p["valid_to"]), ("retired", "2026-12-01"))

    def test_a_rerun_closes_interrupted_hard_rows_and_resumes_a_scope_erase(self):   # audit defect 3, S3
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        with mock.patch.object(memrove_core.Core, "_scan_derived", side_effect=RuntimeError("x")):
            with self.assertRaises(RuntimeError):
                self.run_in_process(a, owner_ok=True, hard=True)
        self.delete(a, "--hard", "--why", "finish", "--user", "--quote", SAID)
        self.assertEqual(sorted(r["state"] for r in self.audit()), ["done", "done"])
        self.assertNotIn("interrupted", json.loads(self.cli("doctor").stdout)["deletes"]["line"])
        self.save(B_TEXT, "--rests-on", "none")
        with mock.patch.object(memrove_core.Core, "_scan_derived", side_effect=RuntimeError("x")):
            with self.assertRaises(RuntimeError):
                self.run_in_process(None, owner_ok=True, hard=True, project="myproj")
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE json_extract(payload,'$.project')='myproj'"), [(0,)])
        self.delete("--hard", "--project", "myproj", "--why", "finish", "--user", "--quote", SAID)   # records are gone: resumes through the `forgotten` marks
        self.assertEqual({r["state"] for r in self.audit()}, {"done"})
        self.assertNotEqual(self.delete("--hard", "--project", "nosuchproject", "--why", "typo", "--user", "--quote", SAID, ok=False).returncode, 0)   # no earlier stopped erase: refused
        self.assertNotEqual(self.delete("rec", "--hard", "--why", "typo", "--user", "--quote", SAID, ok=False).returncode, 0)   # a short prefix of the forgotten ids is no resume
        self.assertEqual(len(self.audit()), 4)

    def test_doctor_shows_the_age_of_the_oldest_pending_row(self):   # audit defect 5
        a, _ = self.save(A_TEXT, "--rests-on", "none")
        real = delete._end
        with mock.patch.object(delete, "_end", side_effect=lambda *x, **k: (_ for _ in ()).throw(SystemExit("killed")) if x[2] == "done" else real(*x, **k)):
            with self.assertRaises(SystemExit):
                self.run_in_process(a)
        d = json.loads(self.cli("doctor").stdout)["deletes"]
        self.assertIsInstance(d["oldest_pending_age_s"], int)
        self.assertIn("oldest pending", d["line"])
        self.assertIn("1 pending", d["line"])


if __name__ == "__main__":
    unittest.main()
