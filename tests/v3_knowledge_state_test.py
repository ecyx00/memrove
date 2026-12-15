#!/usr/bin/env python3
"""Regression tests of the knowledge-layer state audit (docs/state/2026-11-27-state-audit-knowledge.md): each test is one defect's interleaving.
Run: PYTHONPATH=template/.claude/scripts python3 tests/v3_knowledge_state_test.py   (from a directory without a queue.py)"""
import array
import json
import multiprocessing as mp
import os
import re
import sqlite3
import sys
import tempfile
import threading
import unittest
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.dont_write_bytecode = True
os.environ["MEMROVE_NO_LLM"] = "1"
os.environ["MEMROVE_MODELD_SOCK"] = "/nonexistent/modeld.sock"   # no test may reach a live daemon
import memrove_core as core  # noqa: E402
import memrove_v3_chatlog as chatlog  # noqa: E402
import memrove_v3_chattree as ct  # noqa: E402
import memrove_v3_graph as graph  # noqa: E402
import memrove_v3_imports as imports  # noqa: E402
import memrove_v3_llm as llm  # noqa: E402
import memrove_v3_chatsearch as cs  # noqa: E402
import memrove_v3_subcard as sc  # noqa: E402
import memrove_v3_subject as sj  # noqa: E402
from memrove_v3_projections import update_record  # noqa: E402

TOKEN = "zebrafishsecret77"


class Fake:
    name = "fake"

    def embed(self, texts):
        return [array.array("f", [1.0, 0.0]) for _ in texts]
    embed_query = embed


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(prefix="k-")
        self.addCleanup(t.cleanup)
        self.t = Path(t.name).resolve()
        (self.t / "v").mkdir()
        self.state, self.vault = self.t / "s", self.t / "v"
        self.c = core.Core(self.vault, self.state)

    def payload(self, rid):
        with self.c.store._connect() as db:
            return json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])


class RecordWrites(Base):
    def test_close_does_not_lose_a_concurrent_mark_or_move_revision_back(self):   # D2
        rid = self.c.ingest({"kind": "decision", "text": "use sqlite for the store", "why": "w", "valid_from": "2026-01-01"})[0]["id"]
        before = self.payload(rid)["revision"]
        real, other = core.Core._fields_to_file, []

        def other_writer_lands_here(me, rec, keys):   # _patch has read the payload and not yet written it
            def go():
                with me.store._connect() as db:
                    update_record(me.sync, rid, {"unverified": True}, db)
            th = threading.Thread(target=go)
            th.start()
            th.join(1)   # without the write lock held by _patch the other writer finishes here; with it, it waits
            other.append(th)
            return real(me, rec, keys)
        with mock.patch.object(core.Core, "_fields_to_file", other_writer_lands_here):
            self.c._patch(rid, "close", valid_to="2026-06-01")
        other[0].join(30)
        p = self.payload(rid)
        self.assertEqual((p.get("valid_to"), p.get("unverified")), ("2026-06-01", True))
        self.assertEqual(p["revision"], before + 2)   # the other writer's bump survives and the close bumps too (state audit B10: a compare-and-set that read the old revision must fail)


class ForgetDerived(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(prefix="k1-")
        self.addCleanup(t.cleanup)
        self.state = Path(t.name) / "state"
        self.state.mkdir()
        chatlog.append(self.state, [{"kind": "user", "text": f"please remember that {TOKEN} is my private phrase for the project", "date": "2026-11-01T10:00:00", "src": "claude", "k": "c:u1", "sid": "S1"},
                                    {"kind": "user", "text": "another ordinary message about the weather and the garden today", "date": "2026-11-01T10:01:00", "src": "claude", "k": "c:u2", "sid": "S1"},
                                    {"kind": "user", "text": "a different session talks about boats and the harbour this morning", "date": "2026-11-01T10:02:00", "src": "claude", "k": "c:u3", "sid": "S2"}])
        mem = ct.Memory(self.state)
        mem.sync()
        mem.save()
        sj.build(self.state, Fake(), tree=False, log=lambda *_: None)

    def grep(self):
        hits = {}
        for f in (self.state / "chatlog" / "tree").glob("*.jsonl"):
            if TOKEN in f.read_text():
                hits["tree/" + f.name] = 1
        db = sqlite3.connect(self.state / "chatlog" / "subjects.db")
        for name, q in (("w.text", "SELECT count(*) FROM w WHERE text LIKE ?"), ("s.first", "SELECT count(*) FROM s WHERE first LIKE ?")):
            n = db.execute(q, (f"%{TOKEN}%",)).fetchone()[0]
            if n:
                hits["subjects.db " + name] = n
        db.close()
        return hits

    def test_hidden_message_text_is_gone_from_derived_stores(self):   # D1
        self.assertTrue(self.grep(), "precondition: derived stores hold the text before the forget")
        chatlog.hide(self.state, [0], [])
        self.assertEqual(self.grep(), {})
        t = ct.Tree(self.state, reg=3)   # the tree still loads: the leaf is a marker, the nodes above it come back through the merge queue
        self.assertEqual(t.nodes[(0, 0)], "user: (forgotten)")
        self.assertNotIn((1, 0), t.nodes)
        self.assertIn((1, 0), t.merges)
        db = sqlite3.connect(self.state / "chatlog" / "subjects.db")
        self.assertEqual([r[0] for r in db.execute("SELECT session FROM s")], ["claude:S2"])   # S1 left subjects.db; the next sync re-adds it without the message
        self.assertEqual(db.execute("SELECT count(*) FROM v WHERE h NOT IN (SELECT h FROM w)").fetchone()[0], 0)
        db.close()

    def test_a_hidden_import_leaves_subjects_db_too(self):   # D1, imports.db ids
        db = imports._db(self.state)
        for j, text in enumerate([f"trading notes include {TOKEN} in the first line of this one", "trading second message with enough words to count here"]):
            db.execute("INSERT INTO x(id, src, session, project, date, kind, text) VALUES (?,?,?,?,?,?,?)", (f"x-g{j}", "chatgpt", "g", "", f"2026-01-0{j + 1}T10:00:00", "user", text))
        db.commit()
        db.close()
        sj.build(self.state, Fake(), tree=False, log=lambda *_: None)
        self.assertIn("chatgpt:g", [r[0] for r in sqlite3.connect(self.state / "chatlog" / "subjects.db").execute("SELECT session FROM s")])
        chatlog.hide(self.state, [], ["x-g0"])
        self.assertNotIn("chatgpt:g", [r[0] for r in sqlite3.connect(self.state / "chatlog" / "subjects.db").execute("SELECT session FROM s")])


class EvidenceLag(Base):
    def test_a_quote_only_the_live_transcript_holds_is_verified_at_write_time(self):   # D6
        home = self.t / "home"
        (home / ".claude/projects/-x").mkdir(parents=True)
        live = "bu turu henuz kayda gecmedi, yine de sahibin kendi mesaji"
        row = {"type": "user", "uuid": "u1", "timestamp": "2026-11-23T10:00:00Z", "message": {"content": live}}   # shape of a Claude transcript user line
        (home / ".claude/projects/-x/sess1.jsonl").write_text(json.dumps(row) + "\n")
        with mock.patch.object(Path, "home", return_value=home):
            rid = self.c.ingest({"kind": "decision", "text": f'The owner said "{live}"', "why": "w"}, scope={"session": "sess1"})[0]["id"]
            other = self.c.ingest({"kind": "decision", "text": 'The owner said "a sentence nobody wrote anywhere at all"', "why": "w"}, scope={"session": "sess1"})[0]["id"]
        self.assertEqual(self.payload(rid)["evidence_state"], "verified")
        self.assertEqual(self.payload(other)["evidence_state"], "unverified")   # still honest when neither the log nor the transcript has it


class Cards(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(prefix="kc-")
        self.addCleanup(t.cleanup)
        self.state, self.vault = Path(t.name) / "state", Path(t.name) / "vault"
        self.vault.mkdir()
        for k in ("MEMROVE_NO_LLM", "MEMROVE_INVOKED_BY"):
            if k in os.environ:
                self.addCleanup(os.environ.__setitem__, k, os.environ.pop(k))
        self.hook = None
        llm.RUNNER = self.runner
        self.addCleanup(setattr, llm, "RUNNER", llm._claude)

    def runner(self, system, payload, vault=None):
        if self.hook:
            self.hook()   # the owner forgets while Haiku is still thinking
            self.hook = None
        out = []
        for n, text in re.findall(r"\[W(\d+)\]\n(.*?)(?=\n\n\[W|\Z)", payload, re.S):
            first = text.split("\n")[1][2:]
            out.append({"w": int(n), "core": [{"name": "trading", "area": "life", "aliases": ["tradings"], "evidence": first}], "mentions": []})
        return json.dumps({"windows": out}), 0.001, None

    def put(self, session, texts, at=0):
        db = imports._db(self.state)
        for j, text in enumerate(texts):
            db.execute("INSERT INTO x(id, src, session, project, date, kind, text) VALUES (?,?,?,?,?,?,?)", (f"x-{session}{j + at}", "chatgpt", session, "", f"2026-01-{j + at + 1:02d}T10:00:00", "user", text))
            db.execute("INSERT INTO xfts(rowid, folded) VALUES (last_insert_rowid(), ?)", (cs.index_text(text),))
        db.commit()
        db.close()

    def rows(self, q):
        db = sc._db(self.state)
        try:
            return db.execute(q).fetchall()
        finally:
            db.close()

    def carded(self):
        return sc.build(self.state, self.vault, {"left": 50, "calls": 0, "cost": 0.0}, 1, log=lambda m: None)

    def test_a_forget_during_the_haiku_call_leaves_no_card(self):   # D3
        self.put("f1", [f"trading notes include {TOKEN} in the first line"] + ["trading " + "x" * 500 for _ in range(3)])
        self.hook = lambda: chatlog.hide(self.state, imports=["x-f10"])
        stats = self.carded()
        self.assertEqual(self.rows(f"SELECT count(*) FROM subj WHERE evidence LIKE '%{TOKEN}%'"), [(0,)])
        self.assertEqual(stats["stale"], 1)
        self.assertEqual(self.carded()["carded"], 1)   # the next build cards the window as it is now


    def test_a_carded_session_newer_than_subjects_db_is_listed(self):   # D5, the job adds it
        self.put("old", ["trading plan for the week with some more words here"])
        sj.build(self.state, Fake(), tree=False, log=lambda *_: None)   # the manual build; nothing used to schedule it again
        self.put("new", ["trading plan for the month with some more words here"])
        self.carded()   # the daily `subcard` job
        lines, named = sc.full(self.state, "trading", Fake())
        self.assertEqual(sorted(named), ["chatgpt:new", "chatgpt:old"])
        self.assertEqual(sj.unseen(self.state), 0)

    def test_sessions_subjects_db_cannot_see_are_reported_not_dropped(self):   # D5, the report
        self.put("old", ["trading plan for the week with some more words here"])
        sj.build(self.state, Fake(), tree=False, log=lambda *_: None)
        self.put("new", ["trading plan for the month with some more words here"])
        lines, _ = sj.full(self.state, "trading", Fake())
        self.assertTrue(any("1 sessions are not in subjects.db" in x for x in lines), lines)
        self.assertEqual(sj.sync(self.state, Fake())["synced"], True)   # the vectors come with an embedder
        self.assertEqual(sj.sync(self.state, Fake()), {"synced": False})
        self.assertEqual(sj.unseen(self.state), 0)


def spend_many(args):
    state, n = args
    import memrove_v3_graph as g
    for _ in range(n):
        g._spend(state, 1)


class RecordGraph(Base):
    def two(self):
        a = self.c.ingest({"kind": "lesson", "text": "alpha lesson about tokens", "why": "w", "valid_from": "2026-01-01"})[0]["id"]
        b = self.c.ingest({"kind": "lesson", "text": "beta lesson about vectors", "why": "w", "valid_from": "2026-01-01"})[0]["id"]
        with self.c.store._connect() as db:
            graph.add_edge(db, a, b, "relates", "w", graph.provenance("job:j5", "model", job="j5"))
            db.execute("INSERT INTO graph_seen VALUES (?,?,?)", (a, "2026-11-27", 1))
        return a, b

    def counts(self, rid):
        with self.c.store._connect() as db:
            return (db.execute("SELECT count(*) FROM records WHERE id=?", (rid,)).fetchone()[0],
                    db.execute("SELECT count(*) FROM graph_edges WHERE src=? OR dst=?", (rid, rid)).fetchone()[0],
                    db.execute("SELECT count(*) FROM graph_seen WHERE id=?", (rid,)).fetchone()[0])

    def test_sync_delete_of_a_record_file_leaves_no_graph_rows(self):   # D7
        a, _ = self.two()
        with self.c.store._connect() as db:
            src = db.execute("SELECT source FROM markdown_sources WHERE id=?", (a,)).fetchone()[0]
        (self.vault / src).unlink()
        self.c.sync.sync(full=True)
        self.assertEqual(self.counts(a), (0, 0, 0))

    def test_supersede_closes_the_old_records_edges_and_keeps_them(self):   # lead: graph_edges.valid_to had no writer
        a, b = self.two()
        self.assertEqual(len(self.c.expand(b)["edges"]), 1)
        self.c.update(a, {"text": "alpha lesson about tokens, revised", "why": "w", "valid_from": "2099-01-01"})
        with self.c.store._connect() as db:
            self.assertEqual(db.execute("SELECT valid_to FROM graph_edges WHERE src=? AND dst=?", (a, b)).fetchone()[0], "2099-01-01")   # closed, not deleted
        self.assertEqual(self.c.expand(b)["edges"], [])

    def test_a_supersede_killed_between_its_two_writes_is_finished(self):   # D9
        a, b = self.two()
        with mock.patch.object(core.Core, "_patch", side_effect=RuntimeError("killed")):   # before: Core.update died here, after remember wrote the new record, old still open
            self.c.update(a, {"text": "alpha lesson about tokens, revised", "why": "w", "valid_from": "2026-06-01"})
        p = self.payload(a)   # the new record's own sync closed the old one in the same transaction
        self.assertEqual((p["valid_to"], len(p["superseded_by"])), ("2026-06-01", 1))
        with self.c.store._connect() as db:   # a store left open by an older build is finished by the next sync
            db.execute("UPDATE records SET payload=json_remove(payload,'$.valid_to','$.superseded_by') WHERE id=?", (a,))
        self.c.sync.sync(full=False)
        self.assertEqual(self.payload(a)["valid_to"], "2026-06-01")

    def test_the_supersede_sweep_looks_old_records_up_by_id(self):   # a join of records with records scanned 120 s live; now one scan, then point lookups by id
        with self.c.store._connect() as db:
            db.executemany("INSERT INTO records VALUES (?,?)", [(f"r{i}", json.dumps({"id": f"r{i}", "kind": "note", "revision": 1})) for i in range(4000)])
            db.executemany("INSERT INTO records VALUES (?,?)", [(f"n{i}", json.dumps({"id": f"n{i}", "kind": "note", "revision": 1, "supersedes": ["nope"]})) for i in range(400)])
            seen = []
            db.set_trace_callback(seen.append)
            t = time.perf_counter()
            self.c.sync._close_superseded(db)
            took = time.perf_counter() - t
            db.set_trace_callback(None)
        self.assertEqual(sum(q.count("FROM records") for q in seen if "'$.supersedes'" in q), 1)   # one scan, no join
        self.assertLess(took, 2.0)

    def test_a_hard_forget_that_stops_after_its_commit_is_finished_by_the_next_one(self):   # D4
        rid = self.c.ingest({"kind": "lesson", "text": "private lesson about the harvest plan", "why": "w"})[0]["id"]
        with mock.patch.object(core.Core, "_drop_vectors", side_effect=sqlite3.OperationalError("database is locked")):   # vectors.sqlite3 busy, or the process dies here
            with self.assertRaises(sqlite3.OperationalError):
                self.c.forget(rid, "hard")
        self.assertEqual(self.counts(rid)[0], 0)
        with mock.patch.object(core.Core, "_drop_vectors", return_value=0) as dv:
            out = self.c.forget(rid, "hard")   # used to say: no unique record
        self.assertTrue(out["resumed"])
        self.assertIn(rid, dv.call_args[0][0])

    def test_a_hard_forget_that_fails_before_its_commit_keeps_the_record_and_can_be_rerun(self):   # D4
        rid = self.c.ingest({"kind": "lesson", "text": "private lesson about the harvest plan", "why": "w"})[0]["id"]
        with mock.patch.object(core.Core, "_hide_text", side_effect=sqlite3.OperationalError("database is locked")):
            with self.assertRaises(sqlite3.OperationalError):
                self.c.forget(rid, "hard")
        self.assertEqual(self.counts(rid)[0], 1)
        self.assertEqual(self.c.forget(rid, "hard")["ids"], [rid])
        self.assertEqual(self.counts(rid)[0], 0)
        with self.assertRaises(ValueError):   # an id that never existed stays an error
            self.c.forget("rec-nope", "hard")


class LinkerBookkeeping(Base):
    def test_daily_token_ledger_loses_no_update_between_two_linkers(self):   # D8
        with mp.Pool(2) as pool:
            pool.map(spend_many, [(str(self.state), 300)] * 2)
        self.assertEqual(json.loads((self.state / "graph-usage.json").read_text())["tokens"], 600)

    def test_enqueue_during_the_pending_rewrite_is_kept(self):   # D8
        graph.enqueue(self.state, "rec-old")
        real, late = graph.pending, []

        def pending_then_remember_lands(state):
            out = real(state)
            if out == ["rec-old"] and not late:   # `memrove remember` in another process, after the read, before the write
                th = threading.Thread(target=graph.enqueue, args=(state, "rec-late"))
                th.start()
                th.join(1)
                late.append(th)
            return out
        with mock.patch.object(graph, "pending", pending_then_remember_lands):
            graph.dequeue_judged(str(self.state), {"rec-old"})
        late[0].join(30)
        self.assertEqual((self.state / "graph-pending.txt").read_text().split(), ["rec-late"])

    def test_a_node_the_answer_leaves_out_is_skipped_not_judged(self):   # D8
        with self.c.store._connect() as db:
            items = [{"id": "rec-a", "candidates": [], "concepts": []}, {"id": "rec-b", "candidates": [], "concepts": []}, {"id": "rec-c", "candidates": [], "concepts": []}]
            skipped = []
            graph.apply_answer(db, items, {"nodes": [{"id": "rec-a", "edges": []}, {"id": "rec-c"}]}, skipped=skipped)   # rec-a: judged, no link; rec-b: left out
            seen = {r[0]: r[1] for r in db.execute("SELECT id, edges FROM graph_seen")}
        self.assertEqual((seen, skipped), ({"rec-a": 0, "rec-c": 0}, ["rec-b"]))


if __name__ == "__main__":
    unittest.main()
