#!/usr/bin/env python3
"""Provenance integrity: census, pointer backfill (dry, apply, undo), first_seen, the on-read quote check, `why --raw`. No model, no network.
Fixtures are made here: records through remember(), a chat log appended in its on-disk shape, neutral made-up texts."""
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.dont_write_bytecode = True
os.environ.setdefault("MEMROVE_NO_LLM", "1")
import memrove_v3_census as C  # noqa: E402
import memrove_v3_chatlog as chatlog  # noqa: E402
import memrove_v3_evidence as evidence  # noqa: E402
import memrove_v3_projections as projections  # noqa: E402
import memrove_v3_recall as recall  # noqa: E402
import memrove_v3_topics as T  # noqa: E402
from memrove_core import Core  # noqa: E402
from memrove_v3 import MemoryStore, RevisionConflict  # noqa: E402
from memrove_v3_context import remember  # noqa: E402
from memrove_v3_sync import SyncEngine  # noqa: E402

LEDGER = "we keep the harbour ledger in plain files from now on"
CRANE = "the crane schedule moves to the early shift every friday"


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="v3-census-")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.vault, self.state, self.home = root / "vault", root / "state", root / "home"
        self.vault.mkdir()
        self.home.mkdir()
        self.engine = SyncEngine(self.vault, self.state)
        patch = mock.patch.dict(os.environ, {"MEMROVE_MODELD_SOCK": str(root / "no.sock")})  # no embedder daemon: search is bm25 only
        patch.start()
        self.addCleanup(patch.stop)
        rows = [("user", LEDGER, "S1"), ("agent", "Understood: " + LEDGER + ", and I will move the notes tomorrow", "S1"),
                ("user", CRANE, "S2"), ("user", "unrelated chatter about lunch", "S1"), ("user", LEDGER, "S3")]
        chatlog.append(self.state, [{"kind": k, "text": t, "date": f"2026-10-0{n + 1}T10:00:00+00:00", "src": "claude", "k": f"x:{s}:{n}"} for n, (k, t, s) in enumerate(rows)])

    def rec(self, text, kind="decision", session="S1", **kw):
        return remember(self.engine, kind, text, why="because", project="p", session=session, **kw)["id"]

    def payload(self, rid):
        with self.engine.store._connect() as db:
            return json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])

    def ro(self):
        return sqlite3.connect(f"file:{self.state / 'memory.sqlite3'}?mode=ro", uri=True)


class QuoteCheck(Base):
    def test_check_quote_marks_a_wrong_span_a_changed_message_and_a_missing_quote(self):
        msg = {"text": LEDGER}
        sp = [0, 20]
        good = {"content_span": sp, "content_sha": evidence.span_sha(LEDGER, sp)}
        self.assertEqual(evidence.check_quote(good, msg), "ok")
        self.assertIsNone(evidence.check_quote({}, msg))  # nothing to compare is not a pass
        self.assertIn("span outside", evidence.check_quote({"content_span": [0, 999]}, msg))
        self.assertIn("span text changed", evidence.check_quote(good, {"text": "a different message of the same length..........."}))
        self.assertIn("quote not in the message", evidence.check_quote({"quote": "the crane schedule moves to the early shift"}, msg))

    def test_a_quote_the_owner_said_in_the_authority_message_is_not_a_mismatch(self):
        agent, owner = {"text": "Understood: " + LEDGER}, {"text": CRANE}
        rec = {"quote": CRANE}
        self.assertIn("quote not in the message", evidence.check_quote(rec, agent))
        self.assertEqual(evidence.check_quote(rec, agent, owner), "ok")
        self.assertIn("quote not in the message", evidence.check_quote(rec, agent, {"text": "unrelated"}))
        rid = self.rec("Move the crane schedule to the early shift", provenance={"content_msg": 1})  # msg 1 = agent echo of the ledger line
        with self.engine.store._connect() as db:  # the owner's words sit in msg 2 (user)
            p = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])
            p.update(quote=CRANE, authority_msg=2, authority_verdict="said")
            db.execute("UPDATE records SET payload=? WHERE id=?", (json.dumps(p), rid))
        self.assertTrue(recall.show(self.engine.store, rid)["source_check"].startswith("ok"))
        self.assertNotIn("[QUOTE", T.why(self.engine.store, str(self.state), rid))
        self.assertEqual(C.census(str(self.state), self.ro(), reach=False)["counts"]["quote_or_span_ok (of resolved pointers with anything to check)"], [1, 1])

    def test_show_and_why_mark_a_mismatch_instead_of_hiding_it(self):
        rid = self.rec("Keep the harbour ledger in plain files", provenance={"content_msg": 0, "content_span": [0, 999]})
        self.assertIn("mismatch", recall.show(self.engine.store, rid)["source_check"])
        self.assertIn("[QUOTE MISMATCH", T.why(self.engine.store, str(self.state), rid))
        ok = self.rec("Keep the ledger in plain files, said so", provenance={"content_msg": 0, "content_span": [3, 20]})
        self.assertTrue(recall.show(self.engine.store, ok)["source_check"].startswith("ok"))
        self.assertNotIn("[QUOTE", T.why(self.engine.store, str(self.state), ok))


class WhyRaw(Base):
    def test_raw_prints_the_message_verbatim_with_id_speaker_date_and_a_cap(self):
        rid = self.rec("Keep the harbour ledger in plain files", provenance={"content_msg": 1, "content_span": [0, 12]})
        out = T.why(self.engine.store, str(self.state), rid, raw=4000)
        self.assertIn("--- msg 1 | agent | 2026-10-02T10:00:00+00:00", out)
        self.assertIn("Understood: " + LEDGER + ", and I will move the notes tomorrow", out)
        self.assertLess(out.index("rec:" + rid), out.index("=== raw"))  # after the normal answer
        cut = T.why(self.engine.store, str(self.state), rid, raw=20)
        self.assertIn("more characters", cut)
        self.assertNotIn("and I will move", cut.split("=== raw")[1])
        self.assertNotIn("=== raw", T.why(self.engine.store, str(self.state), rid))

    def test_an_import_pointer_resolves_as_chat_log(self):
        db = sqlite3.connect(self.state / "chatlog" / "imports.db")
        db.execute("CREATE TABLE x(id TEXT PRIMARY KEY, src, session, project, date, kind, text, j2 INTEGER DEFAULT 0)")
        db.execute("INSERT INTO x VALUES ('x-1','chatgpt','ses_1','', '2026-05-01T00:00:00+00:00','user','made up export text',0)")
        db.commit()
        db.close()
        got = T.resolve_msgs(self.state, ["imports:ses_1#x-1"])
        self.assertEqual(got["imports:ses_1#x-1"]["text"], "made up export text")


class Census(Base):
    def test_counts_are_n_of_N_with_failing_ids(self):
        good = self.rec("Keep the ledger in plain files, said so", provenance={"content_msg": 0, "content_span": [3, 20]})
        dangling = self.rec("The dangling pointer points at nothing", provenance={"content_msg": 999})
        badspan = self.rec("Wrong span on a real message", provenance={"content_msg": 0, "content_span": [0, 999]})
        bare = self.rec("No pointer on this one at all")
        c = C.census(str(self.state), self.ro(), reach=False)
        n = c["counts"]
        self.assertEqual(n["pointer_present (of live records)"], [3, 4])
        self.assertEqual(c["failing"]["pointer_present (of live records)"], [bare])
        self.assertEqual(n["pointer_resolves (of records with a pointer)"], [2, 3])
        self.assertEqual(c["failing"]["pointer_resolves (of records with a pointer)"], [dangling])
        self.assertEqual(n["span_found (of resolved pointers with a content_span)"], [1, 2])
        self.assertEqual(c["failing"]["span_found (of resolved pointers with a content_span)"], [badspan])
        self.assertEqual(n["first_seen_present (of all rows)"], [4, 4])
        self.assertIn(good, [i for i, _ in C.live(self.ro())])

    def test_reachability_is_a_search_on_the_records_own_rare_words(self):
        a = self.rec("The harbour dredger needs a new gasket before winter")
        self.rec("Another decision about winter schedules for the dredger fleet")
        (self.vault / "notes").mkdir(exist_ok=True)
        (self.vault / "notes" / "hand.md").write_text('---\n{"id": "hand1", "kind": "decision", "project": "p"}\n---\nThe lighthouse keeper rota alternates fortnightly.\n', encoding="utf-8")
        self.engine.sync()
        c = C.census(str(self.state), self.ro())
        self.assertEqual(c["counts"]["reachable (of live records)"], [2, 3])
        self.assertEqual(c["failing"]["reachable (of live records)"], ["hand1"])  # a note outside notes/observed|captured|inferred is not in the search lane
        self.assertEqual(c["notes"]["unreachable"]["outside the search lane (source/status filter)"], 1)
        self.assertNotIn(a, c["failing"]["reachable (of live records)"])


class Backfill(Base):
    def test_only_an_unambiguous_match_inside_the_records_own_session_gets_a_pointer(self):
        verbatim = self.rec(CRANE, session="S2")
        again = self.rec(LEDGER, session="S1")  # the owner's message wins over the agent echo that holds the same words
        elsewhere = self.rec(CRANE + " indeed", session="S1")  # the words exist, but only in another session
        near = self.rec("we keep the harbour ledger in plain files from now on please ok", session="S3")  # two extra words: no verbatim hit, 11 of 13 words in one run
        twice = self.rec("unrelated chatter about lunch", session="S1")
        self.assertEqual(self.payload(verbatim).get("content_msg"), None)
        p = C.plan(str(self.state), self.ro(), home=self.home)
        self.assertEqual(p["proposals"][verbatim], (2, "verbatim"))
        self.assertEqual(p["proposals"][again], (0, "verbatim"))
        self.assertEqual(p["proposals"][near], (4, "near"))
        self.assertIn(elsewhere, p["unmatched"])
        self.assertEqual(p["set"][verbatim]["content_span"], [0, len(CRANE)])
        self.assertEqual(p["set"][verbatim]["content_sha"], evidence.span_sha(CRANE, [0, len(CRANE)]))
        s = C.summary(p, 3)
        self.assertEqual((s["would_get_pointer"], s["by_how"], s["unmatched"]), (len(p["proposals"]), {"verbatim": 3, "near": 1}, 1))
        self.assertIn(twice, p["proposals"])
        self.assertEqual(self.payload(verbatim).get("content_msg"), None)  # a dry run writes nothing

    def test_two_user_messages_with_the_text_are_ambiguous(self):
        chatlog.append(self.state, [{"kind": "user", "text": CRANE, "date": "2026-10-09T10:00:00+00:00", "src": "claude", "k": "x:S2:9"}])
        rid = self.rec(CRANE, session="S2")
        p = C.plan(str(self.state), self.ro(), home=self.home)
        self.assertIn(rid, p["ambiguous"])
        self.assertNotIn(rid, p["proposals"])

    def test_apply_never_overwrites_a_pointer_and_undo_gives_the_old_payload_back(self):
        a = self.rec(CRANE, session="S2")
        sealed = self.rec(LEDGER, session="S1", provenance={"content_msg": 0, "content_span": [0, 12], "prov_stage": "W"})  # a pointer from before content_sha existed
        moved = self.rec("Keep the crane rota on fridays", session="S2", provenance={"content_msg": 2, "content_span": [0, 9]})
        before = {i: self.payload(i) for i in (a, sealed, moved)}
        p = C.plan(str(self.state), self.ro(), home=self.home)
        p["set"][moved] = {"content_msg": 0, "content_span": [0, 5], "prov_stage": "census-verbatim"}  # a stale plan that would move an existing pointer
        db = sqlite3.connect(self.state / "memory.sqlite3")
        jr = self.state / "j.jsonl"
        self.assertEqual(C.apply(db, p, jr), 2)
        self.assertEqual(self.payload(moved), before[moved])  # first pointer wins
        self.assertEqual((self.payload(a)["content_msg"], self.payload(a)["prov_stage"], self.payload(a)["prov_source"]), (2, "census-verbatim", "census"))
        self.assertEqual(self.payload(sealed)["content_sha"], evidence.span_sha(LEDGER, [0, 12]))
        again = C.plan(str(self.state), self.ro(), home=self.home)
        self.assertFalse(again["proposals"])  # the record that got a pointer is not proposed again
        self.assertEqual(C.apply(db, {"set": {k: v for k, v in again["set"].items() if k != moved}}, self.state / "j2.jsonl"), 0)
        self.assertEqual(C.undo(db, jr), 2)
        db.close()
        for i in (a, sealed, moved):
            self.assertEqual(self.payload(i), before[i])


class AllOrNothing(Base):
    def test_a_failure_mid_apply_leaves_the_store_unchanged(self):
        a, b = self.rec(CRANE, session="S2"), self.rec("we keep the harbour ledger in plain files from now on", session="S3")
        p = C.plan(str(self.state), self.ro(), home=self.home)
        self.assertGreaterEqual(len(p["set"]), 2)
        before = {i: self.payload(i) for i in (a, b)}
        events = len(list(self.ro().execute("SELECT 1 FROM events")))
        calls, real = [], C._write

        def flaky(*args):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("crash mid-apply")
            return real(*args)
        db = sqlite3.connect(self.state / "memory.sqlite3")
        with mock.patch.object(C, "_write", flaky), self.assertRaises(RuntimeError):
            C.apply(db, p, self.state / "j.jsonl")
        db.close()
        self.assertEqual({i: self.payload(i) for i in (a, b)}, before)
        self.assertEqual(len(list(self.ro().execute("SELECT 1 FROM events"))), events)
        db = sqlite3.connect(self.state / "memory.sqlite3")
        self.assertGreaterEqual(C.apply(db, p, self.state / "j2.jsonl"), 2)  # the lock is released: a rerun applies
        db.close()


class AuditFixes(Base):
    def apply(self, p, name, report=None):
        db = sqlite3.connect(self.state / "memory.sqlite3")
        try:
            return C.apply(db, p, self.state / name, *([report] if report is not None else []))
        finally:
            db.close()

    def undo(self, name, report=None):
        db = sqlite3.connect(self.state / "memory.sqlite3")
        try:
            return C.undo(db, self.state / name, *([report] if report is not None else []))
        finally:
            db.close()

    def test_a_plan_does_not_write_a_pointer_onto_text_edited_after_it(self):
        rid = self.rec(CRANE, session="S2")
        p = C.plan(str(self.state), self.ro(), home=self.home)
        self.assertIn("content_msg", p["set"][rid])
        src = self.vault / self.payload(rid)["source"]
        src.write_text(src.read_text(encoding="utf-8").replace("crane schedule", "tug rota"), encoding="utf-8")
        self.engine.sync()
        rep = {}
        self.apply(p, "j.jsonl", rep)
        self.assertIn("tug rota", self.payload(rid)["text"])
        self.assertIsNone(self.payload(rid).get("content_msg"))
        self.assertIsNone(self.payload(rid).get("prov_source"))
        self.assertEqual(rep["stale"], [rid])
        self.assertFalse((self.state / "j.jsonl").exists())

    def test_a_rolled_back_apply_leaves_no_journal_and_a_journal_is_undone_once(self):
        a, b = self.rec(CRANE, session="S2"), self.rec(LEDGER, session="S1")
        real, calls = C._write, []

        def flaky(*args):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("crash mid-apply")
            return real(*args)
        with mock.patch.object(C, "_write", flaky), self.assertRaises(RuntimeError):
            self.apply(C.plan(str(self.state), self.ro(), home=self.home), "j1.jsonl")
        self.assertFalse((self.state / "j1.jsonl").exists())  # no journal for a change never made
        self.assertEqual(self.undo_missing("j1.jsonl"), "missing")
        self.apply(C.plan(str(self.state), self.ro(), home=self.home), "j2.jsonl")
        self.assertEqual(self.undo("j2.jsonl"), 2)
        self.apply(C.plan(str(self.state), self.ro(), home=self.home), "j3.jsonl")
        self.assertEqual(self.undo("j2.jsonl"), 0)  # spent: it cannot take back the later write
        self.assertEqual((self.payload(a)["content_msg"], self.payload(b)["content_msg"]), (2, 0))

    def undo_missing(self, name):
        try:
            self.undo(name)
        except FileNotFoundError:
            return "missing"

    def test_an_old_journal_never_takes_back_a_later_identical_run(self):
        a = self.rec(CRANE, session="S2")
        self.apply(C.plan(str(self.state), self.ro(), home=self.home), "j1.jsonl")
        (self.state / "j1.jsonl").rename(self.state / "j1.jsonl.keep")  # a crash between the undo commit and its rename: the journal is still there
        import shutil
        shutil.copy(self.state / "j1.jsonl.keep", self.state / "j1.jsonl")
        self.assertEqual(self.undo("j1.jsonl"), 1)
        shutil.copy(self.state / "j1.jsonl.keep", self.state / "j1.jsonl")
        self.apply(C.plan(str(self.state), self.ro(), home=self.home), "j2.jsonl")  # the same pointer again, by a later run
        rep = {}
        self.assertEqual(self.undo("j1.jsonl", rep), 0)
        self.assertEqual(self.undo("j1.jsonl.undone", rep), 0)
        self.assertEqual(rep["torn"], 0)
        self.assertEqual(self.payload(a)["content_msg"], 2)

    def test_a_failed_journal_write_rolls_the_run_back_and_a_journal_is_used_once(self):
        a = self.rec(CRANE, session="S2")
        real = os.fsync
        with mock.patch.object(C.os, "fsync", side_effect=OSError(28, "No space left on device")), self.assertRaises(OSError):
            self.apply(C.plan(str(self.state), self.ro(), home=self.home), "j.jsonl")
        self.assertIsNone(self.payload(a).get("content_msg"))
        self.assertFalse((self.state / "j.jsonl").exists())
        self.assertIs(C.os.fsync, real)
        with self.assertRaises(FileExistsError):  # the failed run left j.jsonl.pending: the name is spent
            self.apply(C.plan(str(self.state), self.ro(), home=self.home), "j.jsonl")
        self.apply(C.plan(str(self.state), self.ro(), home=self.home), "k.jsonl")
        with self.assertRaises(FileExistsError):
            self.apply(C.plan(str(self.state), self.ro(), home=self.home), "k.jsonl")
        self.assertEqual(self.undo("j.jsonl"), 0)  # the pending journal of a rolled-back run changes nothing
        self.assertEqual(self.payload(a)["content_msg"], 2)

    def test_a_torn_last_journal_line_is_skipped_and_counted_and_a_changed_field_is_kept(self):
        a, b = self.rec(CRANE, session="S2"), self.rec(LEDGER, session="S1")
        self.apply(C.plan(str(self.state), self.ro(), home=self.home), "j.jsonl")
        with open(self.state / "j.jsonl", "a", encoding="utf-8") as f:
            f.write('{"id": "' + a + '", "se')
        with self.engine.store._connect() as db:  # the owner re-pointed b meanwhile
            p = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (b,)).fetchone()[0])
            p["content_msg"] = 4
            db.execute("UPDATE records SET payload=? WHERE id=?", (json.dumps(p), b))
        rep = {}
        self.assertEqual(self.undo("j.jsonl", rep), 2)  # b: its other fields go back, content_msg stays
        self.assertEqual(rep["torn"], 1)
        self.assertIsNone(self.payload(a).get("content_msg"))
        self.assertEqual(self.payload(b)["content_msg"], 4)

    def test_a_repeat_ingest_after_the_census_wrote_a_pointer_is_not_a_conflict(self):
        (self.vault / "n.md").write_text("x", encoding="utf-8")
        rec = {"id": "direct1", "kind": "decision", "text": LEDGER, "source": "n.md", "project": "p", "session": "S1"}
        self.engine.store.ingest(rec)
        self.apply(C.plan(str(self.state), self.ro(), home=self.home), "j.jsonl")
        self.assertIn("content_msg", self.payload("direct1"))
        self.engine.store.ingest(dict(rec))
        with self.assertRaises(RevisionConflict):
            self.engine.store.ingest(dict(rec, text=LEDGER + " and more"))

    def test_a_restored_note_keeps_its_first_seen_and_its_pointer(self):
        note = self.vault / "keep.md"
        note.write_text("---\nid: nx1\nkind: decision\nproject: p\nsession: S2\n---\n" + CRANE + "\n", encoding="utf-8")
        self.engine.sync()
        self.apply(C.plan(str(self.state), self.ro(), home=self.home), "j.jsonl")
        was = self.payload("nx1")
        self.assertEqual(was["content_msg"], 2)
        note.rename(self.vault / "keep.off")
        self.engine.sync()
        self.assertIsNone(self.ro().execute("SELECT 1 FROM records WHERE id='nx1'").fetchone())
        (self.vault / "keep.off").rename(note)
        self.engine.sync()
        now = self.payload("nx1")
        self.assertEqual((now["first_seen"], now["content_msg"], now["content_sha"]), (was["first_seen"], 2, was["content_sha"]))


class FirstSeen(Base):
    def test_set_on_insert_and_no_update_moves_it(self):
        rid = self.rec("Keep the dredger gasket stock at four")
        seen = self.payload(rid)["first_seen"]
        self.assertRegex(seen, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00$")
        Core(self.vault, self.state)._patch(rid, "x", first_seen="1999-01-01T00:00:00+00:00", note="n")
        self.assertEqual(self.payload(rid)["first_seen"], seen)
        projections.update_record(self.engine, rid, {"first_seen": "1999-01-01T00:00:00+00:00", "status": "active", "rule": "r"})
        self.assertEqual(self.payload(rid)["first_seen"], seen)
        Core(self.vault, self.state).update(rid, "Keep the dredger gasket stock at six")  # the old record is closed, the new one is another row
        self.assertEqual(self.payload(rid)["first_seen"], seen)
        src = self.vault / self.payload(rid)["source"]  # a hand edit of the note: the file is re-read, the row rewritten
        src.write_text(src.read_text(encoding="utf-8").replace("four", "five"), encoding="utf-8")
        self.engine.sync()
        self.assertIn("five", self.payload(rid)["text"])
        self.assertEqual(self.payload(rid)["first_seen"], seen)

    def test_a_census_pointer_survives_a_resync_but_not_an_edit_of_the_text(self):
        rid = self.rec("Keep the harbour ledger in plain files")
        with self.engine.store._connect() as db:  # what `memrove provenance --apply` writes: store-only fields
            p = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])
            p.update(content_msg=0, prov_stage="census")
            db.execute("UPDATE records SET payload=? WHERE id=?", (json.dumps(p), rid))
        src = self.vault / self.payload(rid)["source"]
        src.write_text(src.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # touched, text unchanged
        self.engine.sync()
        self.assertEqual(self.payload(rid).get("content_msg"), 0)
        src.write_text(src.read_text(encoding="utf-8").replace("plain files", "a database"), encoding="utf-8")
        self.engine.sync()
        self.assertIn("a database", self.payload(rid)["text"])
        self.assertIsNone(self.payload(rid).get("content_msg"))  # matched to the old text: the edit voids it

    def test_store_ingest_sets_it_and_a_repeat_is_not_a_conflict(self):
        (self.vault / "n.md").write_text("x", encoding="utf-8")
        rec = {"id": "direct1", "kind": "decision", "text": "Direct ingest", "source": "n.md", "project": "p"}
        first = self.engine.store.ingest(rec)
        self.assertIn("first_seen", first)
        self.assertEqual(self.engine.store.ingest(rec)["first_seen"], first["first_seen"])  # same record again: a no-op, not a RevisionConflict, and the stored stamp comes back

    def test_legacy_rows_get_their_own_recorded_time_never_the_chat_date(self):
        late = self.rec("Late record about the crane schedule", session="S2", provenance={"content_msg": 2, "content_span": [0, 9]})  # message dated 2026-10-03
        undated = self.rec("A legacy row with no time and no message")
        for rid in (late, undated):
            with self.engine.store._connect() as db:
                p = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])
                p.pop("first_seen")
                if rid == late:
                    p["recorded_at"] = "2026-11-20T08:00:00+00:00"
                else:
                    p.pop("recorded_at", None), p.pop("created_at", None)
                    p["valid_from"] = "2026-01-01"  # a validity date is not an insert time: ignored
                db.execute("UPDATE records SET payload=? WHERE id=?", (json.dumps(p), rid))
        p = C.plan(str(self.state), self.ro(), home=self.home)
        self.assertEqual((p["set"][late]["first_seen"], p["basis"][late]), ("2026-11-20T08:00:00+00:00", "own"))  # the message is dated 2026-10-03: the store did not hold the record then
        self.assertEqual(p["basis"][undated], "migration")
        db = sqlite3.connect(self.state / "memory.sqlite3")
        C.apply(db, p, self.state / "j.jsonl")
        db.close()
        self.assertEqual(C.census(str(self.state), self.ro(), reach=False)["counts"]["first_seen_present (of all rows)"][0], len(list(self.ro().execute("SELECT 1 FROM records"))))


class Cli(Base):
    def test_census_and_provenance_commands_run_on_a_state(self):
        import subprocess
        self.rec(CRANE, session="S2")
        base = [sys.executable, str(ROOT / "scripts/memrove_v3.py"), "--vault", str(self.vault), "--state", str(self.state)]
        env = {**os.environ, "HOME": str(self.home)}
        out = subprocess.run(base + ["census", "--no-reach"], capture_output=True, text=True, env=env)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("pointer_present (of live records): 0 of 1 (0.0%); failing 1:", out.stdout)
        dry = json.loads(subprocess.run(base + ["provenance"], capture_output=True, text=True, env=env).stdout)
        self.assertEqual((dry["would_get_pointer"], dry["sample"][0]["message"]), (1, CRANE))
        self.assertEqual(MemoryStore(self.state, self.vault, read_only=True) is not None, True)


if __name__ == "__main__":
    unittest.main()
