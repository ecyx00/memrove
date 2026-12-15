#!/usr/bin/env python3
"""Topic spine: invariants I1-I7 of the state audit, the write paths (remember, J2, daily queue, backfill), the walk (`topic`, `why`) and the query plans.
Fixtures are made here: records through the same remember() the CLI calls, a chat log in the on-disk shape (state/chatlog/main/<day>.jsonl: i, kind, text, date, k),
a fake model runner. No model call, no network."""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.dont_write_bytecode = True
import memrove_v3_alias as alias  # noqa: E402
import memrove_v3_graph as graph  # noqa: E402
import memrove_v3_llm as llm  # noqa: E402
import memrove_v3_topics as T  # noqa: E402
from memrove_core import Core  # noqa: E402
from memrove_v3 import MemoryStore  # noqa: E402
from memrove_v3_context import remember  # noqa: E402
from memrove_v3_sync import SyncEngine  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="v3-topics-")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.vault, self.state = root / "vault", root / "state"
        self.vault.mkdir()
        self.engine = SyncEngine(self.vault, self.state)
        self.n = 0
        env = {k: v for k, v in os.environ.items() if not k.startswith("MEMROVE")}
        env["MEMROVE_MODELD_SOCK"] = str(root / "no-daemon.sock")  # a topic query that matches no name must not reach the owner's real model daemon
        patch = mock.patch.dict(os.environ, env, clear=True)
        patch.start()
        self.addCleanup(patch.stop)
        self.calls, self.reply = [], None
        llm.RUNNER = self.runner
        self.addCleanup(setattr, llm, "RUNNER", llm._claude)

    # a fake model: self.reply(payload) -> dict (JSON), a str (raw text) or an Exception-like tuple ("err", text)
    def runner(self, system, payload, vault=None):
        self.calls.append(payload)
        out = self.reply(payload)
        if isinstance(out, tuple):
            return None, 0.0, out[1]
        return (out if isinstance(out, str) else json.dumps(out)), 0.0, None

    def by_text(self, spec):
        """A fake model reply: spec {text fragment: answer dict}; the record numbers are read from the payload the worker sent."""
        def reply(payload):
            items = []
            for line in payload.split("RECORDS:\n")[1].splitlines():
                n = int(line[1:line.index("]")])
                for frag, ans in spec.items():
                    if frag in line:
                        items.append({"n": n, **ans})
            return {"items": items}
        return reply

    def rec(self, text=None, kind="decision", project="p", **kw):
        self.n += 1
        kw.setdefault("session", f"S{self.n % 3}")  # backfill leaves out a project whose records come from fewer than 2 sessions
        return remember(self.engine, kind, text or f"Decision number {self.n} about the widget pipeline", why="because", project=project, **kw)["id"]

    def pad(self, project="p"):
        """A second session's record, attached by its author: the project has 2 sessions and a topic list, so the attach path runs."""
        t, r = self.topic("pad-topic", project), self.rec("Padding decision from another session", project=project, session="PAD")
        with self.db() as db:
            T.attach(db, r, t, "cli", "verified")
        return t

    def db(self):
        return self.engine.store._connect()

    def topic(self, name, project="p", origin="list", status="active"):
        with self.db() as db:
            return T.get_or_create(db, project, name, origin, status=status)[0]

    def row(self, sql, *a):
        with self.db() as db:
            return db.execute(sql, a).fetchall()

    def attach_row(self, rid):
        r = self.row("SELECT topic_id, via, status FROM topic_attach WHERE record_id=?", rid)
        return r[0] if r else None

    def chatlog(self, msgs, day="2026-11-01"):
        d = self.state / "chatlog" / "main"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{day}.jsonl").write_text("".join(json.dumps({"i": i, "kind": k, "text": t, "date": day, "k": key, "size": len(t)}) + "\n" for i, k, t, key in msgs), encoding="utf-8")


class Invariants(Base):
    def test_i1_forget_and_sync_delete_reach_every_row(self):
        a, b = self.rec(topic="alpha"), self.rec()
        other = self.topic("beta")
        with self.db() as db:
            T.attach(db, a, other, "cli")  # a re-attach writes the log row
        self.assertTrue(self.row("SELECT 1 FROM topic_attach_log WHERE record_id=?", a))
        out = Core(self.vault, self.state).forget(a, "hard")
        for t in ("topic_attach", "topic_attach_log", "topic_ledger"):
            self.assertEqual(self.row(f"SELECT count(*) FROM {t} WHERE record_id=?", a), [(0,)], t)
        self.assertGreaterEqual(out["deleted"].get("topic_attach", 0), 1)
        self.assertEqual(self.row("SELECT count(*) FROM topic_ledger WHERE record_id=?", b), [(1,)])  # the other record keeps its rows
        # a stale batch that still holds the forgotten record writes nothing
        with self.db() as db:
            self.assertEqual(T.attach(db, a, other, "j2"), "gone")
        # sync delete: a hand-written note with a topic, then its file is removed
        (self.vault / "notes").mkdir(exist_ok=True)
        f = self.vault / "notes" / "hand.md"
        f.write_text('---\n{"id": "hand1", "kind": "decision", "project": "p", "topic": "gamma"}\n---\nUse the gamma queue for ingestion.\n', encoding="utf-8")
        self.engine.sync()
        self.assertEqual(self.attach_row("hand1")[1], "sync")
        f.unlink()
        self.engine.sync()
        self.assertEqual(self.row("SELECT count(*) FROM topic_attach WHERE record_id='hand1'"), [(0,)])
        self.assertEqual(self.row("SELECT count(*) FROM topic_ledger WHERE record_id='hand1'"), [(0,)])

    def test_i1_sweep_removes_rows_of_a_record_that_vanished_any_other_way(self):
        a = self.rec(topic="alpha")
        t = self.attach_row(a)[0]
        with self.db() as db:  # rows left behind by a record that vanished without drop_record (a crash, an older build)
            for table, vals in (("topic_attach", "('ghost',?,'j2','candidate',0,0,NULL,'now')"), ("topic_attach_log", "(NULL,'ghost',?,'j2','now')"), ("topic_ledger", "('ghost','queued',?,'now')")):
                db.execute(f"INSERT INTO {table} VALUES " + vals, (t,))
        self.engine.sync()
        for table in ("topic_attach", "topic_attach_log", "topic_ledger"):
            self.assertEqual(self.row(f"SELECT count(*) FROM {table} WHERE record_id='ghost'"), [(0,)], table)
        self.assertIsNotNone(self.attach_row(a))

    def test_i2_one_current_attach_and_rank_never_goes_down(self):
        a = self.rec()
        t1, t2 = self.topic("one", origin="model", status="candidate"), self.topic("two", origin="model", status="candidate")
        with self.db() as db:
            self.assertEqual(T.attach(db, a, t1, "j2"), "attached")
            self.assertEqual(T.attach(db, a, t2, "backfill"), "kept")  # backfill writes only where no row exists
            self.assertEqual(T.attach(db, a, t2, "j2"), "attached")  # the same rank may re-attach; the old topic is logged
            self.assertEqual(T.attach(db, a, t1, "cli"), "attached")
            self.assertEqual(T.attach(db, a, t2, "j2"), "kept")  # a lower rank never replaces a higher one
            self.assertEqual(T.attach(db, a, t2, "sync"), "attached")
            self.assertEqual(T.attach(db, a, t1, "cli"), "kept")
        self.assertEqual(self.row("SELECT count(*) FROM topic_attach WHERE record_id=?", a), [(1,)])
        self.assertEqual(self.attach_row(a), (t2, "sync", "candidate"))
        order = [T.RANK[v] for (v,) in self.row("SELECT via FROM topic_attach_log WHERE record_id=? ORDER BY seq", a)]
        self.assertEqual(order, sorted(order))  # the log of replaced rows climbs in rank

    def test_i3_merge_then_revert_restores_every_row_even_one_written_during_the_merge(self):
        t, u, v = (self.topic(n) for n in ("tee", "you", "vee"))
        r1, r2, r3, r4 = (self.rec() for _ in range(4))
        with self.db() as db:
            T.attach(db, r1, t, "cli")
            T.attach(db, r2, u, "cli")
            m1 = T.merge(db, t, u)
            self.assertEqual(T.attach(db, r3, t, "cli"), "attached")  # a writer still names the merged topic: it lands on U
            self.assertEqual(T.attach(db, r4, t, "j2", rev_seen=0), "stale")  # its list is older than the merge
        self.assertEqual({self.attach_row(r)[0] for r in (r1, r2, r3)}, {u})
        with self.db() as db:
            m2 = T.merge(db, u, v)  # chain: T into U into V
            T.revert(db, m2)
            T.revert(db, m1)
        self.assertEqual([self.attach_row(r)[0] for r in (r1, r2, r3)], [t, u, t])
        self.assertEqual([r[0] for r in self.row("SELECT status FROM topics WHERE id IN (?,?,?) ORDER BY id", t, u, v)], ["active"] * 3)
        with self.db() as db, self.assertRaises(ValueError):
            T.revert(db, m1)  # already reverted

    def test_i4_walk_reads_one_snapshot(self):
        t, u = self.topic("tee"), self.topic("you")
        for _ in range(2):
            with self.db() as db:
                T.attach(db, self.rec(), t, "cli")
        ro = MemoryStore(self.state, self.vault, read_only=True)

        def merge_now():
            with self.db() as db:
                T.merge(db, t, u)
        out = T.walk(ro, self.state, "tee", "p", between=merge_now)
        self.assertIn("2 positions", out)  # the merge committed between the topic read and the positions read; the walk still sees the topic as it was
        self.assertEqual(self.row("SELECT status FROM topics WHERE id=?", t), [("merged",)])
        self.assertIn("2 positions", T.walk(ro, self.state, "tee", "p"))  # and the merged topic answers as the topic it went into

    def test_i5_front_matter_wins_for_a_file_backed_record(self):
        a = self.rec(topic="alpha")
        with self.db() as db:
            self.assertEqual(T.attach(db, a, self.topic("beta"), "j2"), "kept")
        path = self.vault / json.loads(self.row("SELECT payload FROM records WHERE id=?", a)[0][0])["source"]
        path.write_text(path.read_text(encoding="utf-8").replace('"topic": "alpha"', '"topic": "gamma"'), encoding="utf-8")
        self.engine.sync()
        want = self.row("SELECT id FROM topics WHERE name='gamma'")[0][0]
        self.assertEqual(self.attach_row(a)[0], want)
        self.assertEqual(json.loads(self.row("SELECT payload FROM records WHERE id=?", a)[0][0])["topic"], "gamma")

    def test_i6_unknown_is_not_final_and_a_try_bound_ends_it(self):
        t = self.topic("gizmo parts")
        ids = [self.rec(f"Queued decision {i} about the gizmo") for i in range(3)]
        self.reply = lambda p: ("err", "claude-timeout")  # an outage
        res = T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(res["stopped"], "outage")
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", ids[0]), [("unknown", 0)])
        self.reply = lambda p: {"items": [{"n": 1, "topic": 0, "new": ""}, {"n": 2, "topic": 0, "new": ""}, {"n": 3, "topic": t, "quote": "about the gizmo"}]}
        T.run_queue(self.engine, self.vault, self.state)  # the outage rows come back; an answer naming no topic is a try, not a final verdict
        self.assertEqual(sorted(s for (s,) in self.row("SELECT state FROM topic_ledger")), ["attached", "unknown", "unknown"])
        for _ in range(T.MAX_TRIES - 1):
            T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(sorted(s for (s,) in self.row("SELECT state FROM topic_ledger")), ["attached", "failed", "failed"])
        n = len(self.calls)
        T.run_queue(self.engine, self.vault, self.state)  # failed is listed, not asked again: no call
        self.assertEqual(len(self.calls), n)
        ro = MemoryStore(self.state, self.vault, read_only=True)
        self.assertEqual(T.backfill(type("E", (), {"store": ro})(), str(self.vault), self.state, dry_run=True)["to_attach"], 0)  # failed and attached are not offered again
        # an answer with no entry for a record counts a try each time and ends as failed
        inv = self.rec("A decision the model keeps skipping")
        self.reply = lambda p: {"items": []}
        for _ in range(T.MAX_TRIES + 2):
            T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", inv), [("failed", T.MAX_TRIES)])
        n = len(self.calls)
        T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(len(self.calls), n)  # failed is listed, not requeued forever
        # an answer that never parses counts tries and ends as failed, listed, not requeued forever
        bad = self.rec("Another decision about the gizmo")
        self.reply = lambda p: "not json"
        for _ in range(T.MAX_TRIES + 1):
            T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", bad), [("failed", T.MAX_TRIES)])
        self.assertLessEqual(len(self.calls), n + T.MAX_TRIES)

    def test_i7_alias_table_is_a_function(self):
        with self.db() as db:
            self.assertTrue(alias.add(db, "aaaa", "S1"))
            self.assertTrue(alias.add(db, "aaaa", "S1"))  # the same pair again is fine
            self.assertFalse(alias.add(db, "aaaa", "S2"))  # another session for the key is refused and logged
            self.assertEqual(db.execute("SELECT session FROM session_alias WHERE key='aaaa'").fetchall(), [("S1",)])
            self.assertEqual(db.execute("SELECT kept, offered FROM session_alias_conflict").fetchall(), [("S1", "S2")])
            alias.add_session(db, "11111111-2222-3333-4444-555555555555", "test")
            h = alias.short("11111111-2222-3333-4444-555555555555")
            self.assertEqual(alias.canon(db, h), "11111111-2222-3333-4444-555555555555")
            self.assertEqual(alias.canon(db, "src:" + h), "11111111-2222-3333-4444-555555555555")
            self.assertEqual(alias.canon(db, "src:unknown-id"), "unknown-id")
        a = self.rec(session="11111111-2222-3333-4444-555555555555")
        with self.db() as db:
            before = alias.rebuild(db, self.state)
            self.assertEqual(alias.rebuild(db, self.state), 0)  # idempotent, never truncates
            self.assertEqual(db.execute("SELECT count(*) FROM session_alias WHERE session='S1'").fetchone()[0], 1)
        self.assertGreaterEqual(before, 0)
        self.assertIsNotNone(a)


    def test_hard_forget_of_a_session_deletes_its_alias_rows(self):
        sid = "22222222-2222-3333-4444-555555555555"
        self.rec(session=sid)
        keep = self.rec(session="33333333-2222-3333-4444-555555555555")
        with self.db() as db:
            alias.add_session(db, sid)
            alias.add(db, "xyz", "other")
            alias.add(db, "xyz", sid)  # a conflict row that names the session
            alias.add_session(db, "33333333-2222-3333-4444-555555555555")
        out = Core(self.vault, self.state).forget({"session": sid}, "hard")
        self.assertEqual(self.row("SELECT count(*) FROM session_alias WHERE session=?", sid), [(0,)])
        self.assertEqual(self.row("SELECT count(*) FROM session_alias_conflict"), [(0,)])
        self.assertEqual(self.row("SELECT count(*) FROM session_alias WHERE session=?", "33333333-2222-3333-4444-555555555555"), [(2,)])
        self.assertGreaterEqual(out["deleted"]["session_alias"], 3)
        self.assertIsNotNone(keep)


class WritePaths(Base):
    def test_remember_matches_by_id_name_alias_fold_and_stem(self):
        t = self.topic("search-accuracy")
        with self.db() as db:
            db.execute("UPDATE topics SET aliases=? WHERE id=?", (json.dumps(["Arama Doğruluğu", "t-abc123"]), t))
        wants = []
        for flag in (f"t{t}", str(t), "search-accuracy", "Search Accuracy", "arama dogrulugu", "t-abc123", "searching accuracy"):
            a = self.rec(topic=flag)
            wants.append(self.attach_row(a))
        self.assertEqual({w[0] for w in wants}, {t})
        self.assertEqual({w[1] for w in wants}, {"cli"})
        self.assertEqual(self.row("SELECT count(*) FROM topics"), [(1,)])
        new = self.rec(topic="a brand new subject")
        self.assertEqual(self.row("SELECT name, status, origin FROM topics WHERE id=?", self.attach_row(new)[0]), [("a-brand-new-subject", "active", "cli")])

    def test_no_topic_queues_and_the_worker_attaches_candidates_that_code_may_verify(self):
        self.chatlog([(0, "user", "we should keep the cache small", "c:u1")])
        t = self.topic("cache-policy")
        good = self.rec("Keep the cache small and evict by age", provenance={"content_msg": "transcript:S#u1", "content_span": [0, 5]})
        lag = self.rec("Evict the cache by age only", provenance={"content_msg": "transcript:S#u-not-logged-yet"})
        forged = self.rec("Never cache the auth response")
        wrong = self.rec("Use zebra stripes for the build badge")
        none = self.rec("Paint the shed green")
        self.assertEqual(self.row("SELECT count(*) FROM topic_ledger WHERE state='queued'"), [(5,)])
        self.reply = self.by_text({"Keep the cache small": {"topic": t, "quote": "keep the cache small"}, "Evict the cache by age": {"topic": f"T{t}", "quote": "cache by age"},
                                   "Never cache the auth": {"topic": t, "quote": "never cache the"}, "zebra stripes": {"topic": 0, "new": "Build Badges", "quote": "zebra stripes for the build"},  # a name of its own is never taken
                                   "Paint the shed": {"topic": 0, "new": ""}})
        T.run_queue(self.engine, self.vault, self.state)
        order = {r: n for n, r in enumerate([good, lag, forged, wrong, none])}
        sees = {r: self.attach_row(r) for r in order}
        self.assertEqual(sees[good][1:], ("backfill", "verified"))  # quote is in the record's text and the message resolves in the chat log
        self.assertEqual(sees[lag][1:], ("backfill", "candidate"))  # quote ok, the message is not in the log (yet)
        self.assertEqual(sees[forged][1:], ("backfill", "verified"))  # no message pointer to resolve: the quote check alone
        self.assertIsNone(sees[wrong])  # topic 0 with a name and no `nofit` is no answer
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", wrong), [("unknown", 1)])
        self.assertEqual(self.row("SELECT name FROM topics"), [("cache-policy",)])  # the closed list: no topic was made by an answer
        self.assertIsNone(sees[none])
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", none), [("unknown", 1)])  # no topic and no name is a try, not a final none
        # a claimed quote the record does not carry never verifies
        forged_q = self.rec("Cache nothing on the edge", provenance={"content_msg": "transcript:S#u1"})
        self.reply = self.by_text({"Cache nothing": {"topic": t, "quote": "keep the cache small today"}})  # the unplaced record is asked again in the same batch
        T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(self.attach_row(forged_q)[1:], ("backfill", "candidate"))
        # the lagging message lands later: reverify makes the lag record verified, the wrong-quote ones stay candidates
        self.chatlog([(0, "user", "we should keep the cache small", "c:u1"), (1, "user", "evict by age", "c:u-not-logged-yet")])
        with self.db() as db:
            self.assertEqual(T.reverify(db, self.state), 1)
        self.assertEqual(self.attach_row(lag)[2], "verified")
        self.assertEqual(self.attach_row(forged_q)[2], "candidate")

    def test_a_stale_list_asks_again_with_a_fresh_one(self):
        t, u = self.topic("tee"), self.topic("you")
        self.pad()
        a = self.rec("Decide something about tee things")

        def reply(p):
            with self.db() as db:  # the topic list is merged away while the model thinks
                T.merge(db, t, u) if db.execute("SELECT status FROM topics WHERE id=?", (t,)).fetchone()[0] != "merged" else None
            return {"items": [{"n": 1, "topic": t, "quote": "something about tee"}]}
        self.reply = reply
        T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", a), [("unknown", 0)])  # stale: no try counted
        self.assertIsNone(self.attach_row(a))
        self.reply = lambda p: {"items": [{"n": 1, "topic": u, "quote": "something about tee"}]}
        T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(self.attach_row(a)[0], u)
        self.assertIn(f"T{u} you", self.calls[-1])  # the fresh list names the merge target, not the merged topic
        self.assertNotIn(f"T{t} tee", self.calls[-1])

    def test_j2_window_records_get_a_topic_and_unanswered_ones_are_queued(self):
        t = self.topic("widgets")
        with self.db() as db:
            shown = T.topic_list(db, "p")
        a, b, c = (self.rec(f"Window decision {i} for the widget work") for i in range(3))
        T.j2_apply(self.engine, self.state, "p", shown, [(a, "decision", 0), (b, "decision", 1), (c, "rejected", 0)],
                   [{"kind": "decision", "n": 0, "topic": f"T{t}", "span": "decision 0 for the widget"}, {"kind": "decision", "n": 1, "topic": 99}])
        self.assertEqual(self.attach_row(a), (t, "j2", "verified"))
        self.assertIsNone(self.attach_row(b))  # an id the list did not hold is refused
        self.assertIsNone(self.attach_row(c))
        self.assertEqual(self.row("SELECT state FROM topic_ledger WHERE record_id IN (?,?) ORDER BY record_id", b, c).count(("unknown",)) + self.row("SELECT state FROM topic_ledger WHERE record_id IN (?,?)", b, c).count(("queued",)), 2)
        self.assertIn('"attach"', llm.SYSTEM["j2"])
        self.assertEqual(T.list_block(shown), f"TOPICS (closed list; ids are the answer):\nT{t} widgets")

    def test_j2_note_attaches_what_the_window_wrote(self):
        t = self.topic("widgets")
        data = {"did": ["x"], "decisions": ["Use the widget queue everywhere"], "rejected": [], "attach": [{"kind": "decision", "n": 0, "topic": t, "span": "the widget queue"}]}
        shown = llm._topic_snapshot(self.engine, {"project": "p"})
        llm._note(self.engine, str(self.state), data, "text", {"project": "p", "day": "2026-11-02"}, "S1S1S1S1S1", "/nonexistent.jsonl", 10, str(self.vault), (), shown)
        rows = self.row("SELECT a.via, a.status FROM topic_attach a JOIN records r ON r.id=a.record_id WHERE r.id LIKE 'p-%'")
        self.assertEqual(rows, [("j2", "verified")])

    def test_relates_linker_is_off_unless_the_flag_is_set(self):
        import memrove_v3_queue as queue
        self.assertFalse(queue.flag(self.state, "graph_relates"))
        (self.state / "llm-config.json").write_text('{"graph_relates": true}')
        self.assertTrue(queue.flag(self.state, "graph_relates"))
        (self.state / "llm-config.json").write_text('{"graph_relates": "yes"}')
        self.assertFalse(queue.flag(self.state, "graph_relates"))
        env = {**os.environ, "MEMROVE_READER": "local", "CLAUDE_CODE_SESSION_ID": "s1", "HOME": str(self.vault.parent)}
        r = subprocess.run([sys.executable, str(ROOT / "scripts/memrove_v3.py"), "--vault", str(self.vault), "--state", str(self.state), "remember", "Use the flag", "--kind", "decision",
                            "--why", "x", "--cwd", str(self.vault.parent)], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse((self.state / "graph-pending.txt").exists())

    def test_seed_reads_threads_heads_and_writeups_once(self):
        a, b = self.rec(topic="kept-key"), self.rec("A decision from a thread about the sync")
        (self.state / "threads-index.json").write_text(json.dumps({"threads": {"t-aaa": {"title": "Sync Rewrite", "project": "p", "status": "active"}, "t-bbb": {"title": "Empty!!", "project": "p"}},
                                                                    "records": {b: "t-aaa", "missing-record": "t-aaa"}}), encoding="utf-8")
        docs = self.vault.parent / "work" / "p" / "docs" / "state"
        docs.mkdir(parents=True)
        for i in (1, 2):
            (docs / f"2026-11-0{i}-w{i}.md").write_text(f"---\ntopic: repeated-topic\nstatus: done\ndecision: x{i}\nnext: y\n---\n# T\n")
        (docs / "2026-11-03-once.md").write_text("---\ntopic: once-topic\nstatus: done\ndecision: x\nnext: y\n---\n# T\n")
        (self.vault.parent / "work" / "p" / ".git").mkdir()
        with mock.patch.dict(os.environ, {"MEMROVE_DOC_REPOS": str(self.vault.parent / "work" / "p")}):
            res = T.seed(self.engine, str(self.vault), self.state)
            names = {n for (n,) in self.row("SELECT name FROM topics")}
            self.assertEqual(res["threads"], 2)
            self.assertEqual(res["thread_records"], 1)
            self.assertEqual(res["writeups"], 1)
            self.assertEqual({"sync-rewrite", "empty", "repeated-topic", "kept-key"}, names)
            self.assertEqual(self.attach_row(b)[1:], ("j2", "candidate"))
            self.assertEqual(self.row("SELECT aliases FROM topics WHERE name='sync-rewrite'"), [('["t-aaa"]',)])
            self.assertEqual(T.seed(self.engine, str(self.vault), self.state), {"already": True})
        self.assertIn("equal_to_a_topic", res["links_topic_overlap"])


class Walk(Base):
    def build(self):
        """One topic with three positions over three days and two sessions: an old decision replaced by a newer one, a rejected option, and a write-up."""
        self.chatlog([(10, "user", "use bm25 only", "c:u1"), (11, "user", "no, add the vector arm back", "c:u2"), (12, "user", "drop the reranker", "c:u3")])
        old = self.rec("Use BM25 only for ranking", session="S1", valid_from="2026-10-01", provenance={"content_msg": "transcript:S1#u1"}, topic="ranking")
        new = self.rec("Add the vector arm back to ranking", session="S2", valid_from="2026-11-02", provenance={"content_msg": "transcript:S2#u2"}, supersedes=[old], topic="ranking")
        rej = self.rec("Reject the reranker for ranking", kind="rejected", session="S2", valid_from="2026-11-05", provenance={"content_msg": "transcript:S2#u3"}, topic="ranking")
        return old, new, rej

    def test_topic_walk_prints_positions_with_marks_and_evidence_ids(self):
        old, new, rej = self.build()
        ro = MemoryStore(self.state, self.vault, read_only=True)
        out = T.walk(ro, self.state, "ranking", "p")
        lines = out.splitlines()
        self.assertTrue(lines[0].startswith("topic t1 ranking [active] project p"))
        self.assertIn("3 positions, 2 sessions, 2026-10-01..2026-11-05", lines[1])
        body = [ln for ln in lines if ln.startswith("  20")]
        self.assertEqual([ln.split()[0] for ln in body], ["2026-10-01", "2026-11-02", "2026-11-05"])
        self.assertIn(f"[replaced by rec:{new}", body[0])
        self.assertIn("| msg 10", body[0])
        self.assertIn("| msg 11", body[1])
        self.assertIn("| msg 12", body[2])
        self.assertEqual(T.walk(ro, self.state, "rank", "p").splitlines()[0], lines[0])  # a stem of the name finds it too
        self.assertTrue(T.walk(ro, self.state, "nothing here", "p").startswith("no topic matches"))
        self.assertIn("1 topics", T.listing(ro))

    def test_topic_cli_prints_the_walk_and_lists(self):
        self.build()
        env = {**os.environ, "MEMROVE_READER": "local", "HOME": str(self.vault.parent)}
        cli = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts/memrove_v3.py"), "--vault", str(self.vault), "--state", str(self.state), *a], env=env, capture_output=True, text=True)
        r = cli("topic", "ranking", "--project", "p")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("| msg 11", r.stdout)
        self.assertIn("ranking", cli("topic", "--list").stdout)
        self.assertEqual(cli("topic", "backfill", "--dry-run").returncode, 0)

    def test_budget_keeps_the_oldest_and_newest_positions(self):
        t = self.topic("long-topic")
        for i in range(30):
            with self.db() as db:
                T.attach(db, self.rec(f"Position number {i} on the long topic, with enough words to fill a line", valid_from=f"2026-10-{i + 1:02d}"), t, "cli")
        ro = MemoryStore(self.state, self.vault, read_only=True)
        out = T.walk(ro, self.state, "long-topic", "p", budget=250)
        self.assertLessEqual(len(out), 250 * 4)
        self.assertIn("2026-10-01", out)
        self.assertIn("2026-10-30", out)
        self.assertIn("positions left out", out)

    def test_why_walks_supersedes_both_ways_and_rests_on_back_to_messages(self):
        old, new, rej = self.build()
        base = self.rec("The ranking base: one index for all sources", session="S1", valid_from="2026-09-20")
        with self.db() as db:
            graph.add_edge(db, new, base, "rests_on", "builds on the one-index base", {"by": "user", "basis": "user", "at": "2026-11-02T00:00:00+00:00"})
        ro = MemoryStore(self.state, self.vault, read_only=True)
        out = T.why(ro, self.state, new[:14])
        self.assertIn(f"why rec:{new} | topic t1 ranking (cli, verified)", out)
        self.assertIn(f"replaces: rec:{old}", out)
        self.assertIn("<- msg 10", out)
        self.assertIn("<- msg 11", out)
        self.assertIn("rests on (builds on the one-index base): rec:" + base, out)
        self.assertIn("no chat message resolves", out)  # the base record has no pointer
        fwd = T.why(ro, self.state, old)
        self.assertIn(f"replaced by: rec:{new}", fwd)
        with self.assertRaises(ValueError):
            T.why(ro, self.state, "zzz")


class Plans(Base):
    def test_queries_over_records_use_indexes_and_stay_fast_on_thousands_of_rows(self):
        with self.db() as db:
            rows = [(f"r{i}", json.dumps({"id": f"r{i}", "kind": "decision", "project": f"p{i % 7}", "text": f"decision {i}", "valid_from": "2026-10-01", "status": "active",
                                          "supersedes": [f"r{i - 1}"] if i % 3 == 0 and i else [], **({"topic": f"t{i % 40}"} if i % 5 == 0 else {})})) for i in range(4000)]
            db.executemany("INSERT INTO records VALUES (?,?)", rows)
            db.execute("INSERT INTO topics (project,name,status,ts) VALUES ('p0','x','active','now')")
            db.executemany("INSERT INTO topic_attach VALUES (?,1,'j2','candidate',0,0,NULL,'now')", [(f"r{i}",) for i in range(0, 4000, 4)])
            db.executemany("INSERT INTO topic_ledger VALUES (?,'none',0,'now')", [(f"r{i}",) for i in range(1, 4000, 4)])
            t0 = time.monotonic()
            todo = T.eligible(db)
            took = time.monotonic() - t0
            self.assertEqual(len(todo), 2000)
            self.assertLess(took, 2.0)
            plan = " ".join(r[3] for r in db.execute(
                "EXPLAIN QUERY PLAN SELECT r.id, r.payload FROM records r WHERE json_extract(r.payload,'$.kind') IN (?,?,?,?) AND json_extract(r.payload,'$.valid_to') IS NULL "
                "AND r.id NOT IN (SELECT record_id FROM topic_attach) AND r.id NOT IN (SELECT record_id FROM topic_ledger WHERE state IN ('none','attached','failed'))", T.KINDS))
            self.assertNotIn("SCAN r", plan)  # no full scan of records, and records are never joined with themselves
            self.assertEqual(plan.count("SEARCH r"), 1, plan)
            sync_plan = " ".join(r[3] for r in db.execute(
                "EXPLAIN QUERY PLAN SELECT r.id, a.topic_id, a.via FROM records r LEFT JOIN topic_attach a ON a.record_id=r.id WHERE json_extract(r.payload,'$.topic') IS NOT NULL AND json_extract(r.payload,'$.kind') IN (?,?,?,?)", T.KINDS))
            self.assertEqual(sync_plan.count("SCAN"), 1, sync_plan)  # one pass over records; topic_attach is reached by its primary key, never scanned per record
            self.assertIn("SEARCH a", sync_plan)
            t0 = time.monotonic()
            T.sync_front(db)
            T.sweep(db)
            self.assertLess(time.monotonic() - t0, 3.0)
            self.assertEqual(db.execute("SELECT count(*) FROM topic_attach WHERE via='cli' OR via='sync'").fetchone()[0], 800)


class Backfill(Base):
    def test_dry_run_counts_and_asks_nothing_then_a_run_attaches_under_the_lock(self):
        for i in range(8):
            self.rec(f"Invoices decision {i} must follow the ledger")
        self.rec("An old note-like thing", kind="note")
        ro = MemoryStore(self.state, self.vault, read_only=True)
        calls = len(self.calls)
        dry = T.backfill(type("E", (), {"store": ro})(), str(self.vault), self.state, dry_run=True)
        self.assertEqual((dry["to_attach"], dry["dry_run"], dry["calls_needed"], dry["excluded"]), (8, True, 2, {}))
        self.assertEqual(dry["by_project"], {"p": {"unplaced": 8, "nofit": 0, "topics": 0, "list_building": "cold start", "list_calls": 1, "attach_calls": 1, "calls_needed": 2}})
        self.assertEqual(len(self.calls), calls)

        def reply(p):  # a list-building call (titles) first, then the attach calls (records) against the list it made
            if "TITLES:" in p:
                return {"topics": [{"name": "invoice ledger", "records": [1, 2, 3, 4, 5, 6]}]}
            t = self.row("SELECT id FROM topics WHERE name='invoice-ledger'")[0][0]
            return {"items": [{"n": n, "topic": t, "quote": "must follow the ledger"} for n in range(1, 9)]}
        self.reply = reply
        lock = llm._locked(str(self.state))
        with self.assertRaises(RuntimeError):
            T.backfill(self.engine, str(self.vault), self.state)  # another worker holds llm.lock
        lock.release()
        out = T.backfill(self.engine, str(self.vault), self.state, limit=6)
        self.assertEqual((out["to_attach"], out["run"]["calls"], out["run"]["lists"], out["run"]["attached"]), (6, 2, 1, 6))
        self.assertIsNotNone(llm._locked(str(self.state)))  # released: a new holder gets it
        self.assertEqual(self.row("SELECT count(*) FROM topic_attach WHERE via='backfill' AND status='verified'"), [(6,)])
        self.assertEqual(self.row("SELECT origin, status FROM topics"), [("list", "candidate")])
        out = T.backfill(self.engine, str(self.vault), self.state)
        self.assertEqual(out["to_attach"], 2)  # the rest only; attached records are not asked again

    def test_a_list_call_that_drops_a_proposal_is_counted_not_a_crash(self):
        for i in range(8):
            self.rec(f"Invoices decision {i} must follow the ledger")

        def reply(p):  # live 2026-11-28: the first dropped proposal of a run raised KeyError 'dropped'
            if "TITLES:" in p:
                return {"topics": [{"name": "invoice ledger", "records": [1, 2, 3, 4, 5, 6]}, {"name": "one off", "records": [7]}]}
            t = self.row("SELECT id FROM topics WHERE name='invoice-ledger'")[0][0]
            return {"items": [{"n": n, "topic": t, "quote": "must follow the ledger"} for n in range(1, 9)]}
        self.reply = reply
        out = T.backfill(self.engine, str(self.vault), self.state)
        self.assertEqual((out["run"]["lists"], out["run"]["dropped"], out["run"]["attached"]), (1, {"thin": 1}, 8))

    def test_a_record_forgotten_during_a_batch_is_not_attached(self):
        a, b = self.rec("First decision about invoices"), self.rec("Second decision about invoices")
        t = self.topic("invoices")
        core = Core(self.vault, self.state)

        def reply(p):
            core.forget(a, "hard")  # the owner forgets one while the model answers
            return {"items": [{"n": 1, "topic": t}, {"n": 2, "topic": t}]}
        self.reply = reply
        T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(self.row("SELECT record_id FROM topic_attach"), [(b,)])
        self.assertEqual(self.row("SELECT count(*) FROM topic_ledger WHERE record_id=?", a), [(0,)])


class Round2(Base):
    """Review round 2: answers without a topic, seed order, empty candidates, retired topics, forget and read-only walks, queue coverage."""

    def test_an_answer_with_no_topic_and_no_name_is_a_try_never_a_final_none(self):
        self.pad()
        a = self.rec("A decision the model cannot place")
        self.reply = lambda p: {"items": [{"n": 1, "topic": 0, "new": ""}]}
        T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", a), [("unknown", 1)])
        for _ in range(T.MAX_TRIES):
            T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", a), [("failed", T.MAX_TRIES)])
        with self.db() as db:  # J2: topic 0 and no name leaves the record queued for the worker
            shown = T.topic_list(db, "p")
        b = self.rec("A window decision with no topic")
        T.j2_apply(self.engine, self.state, "p", shown, [(b, "decision", 0)], [{"kind": "decision", "n": 0, "topic": 0, "new": ""}])
        self.assertEqual(self.row("SELECT state FROM topic_ledger WHERE record_id=?", b), [("queued",)])

    def test_an_explicit_none_is_final_and_the_prompt_asks_for_it(self):
        self.topic("something else")
        a, b, c = (self.rec(f"Decision {w} about nothing lasting") for w in ("alpha", "beta", "gamma"))
        self.reply = self.by_text({"alpha": {"topic": 0, "new": "", "none": True}, "beta": {"topic": 0, "new": ""}, "gamma": {"topic": 0, "new": "", "none": "yes"}})
        T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", a), [("none", 0)])  # final
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", b), [("unknown", 1)])  # no topic, no name, no none field: a try
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", c), [("unknown", 1)])  # only a true boolean counts
        n = len(self.calls)
        self.reply = self.by_text({"beta": {"topic": 0, "new": "", "none": True}, "gamma": {"topic": 0, "new": "", "none": True}})
        T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(sorted(s for (s,) in self.row("SELECT state FROM topic_ledger")), ["none"] * 3)
        self.assertNotIn("Decision alpha", self.calls[-1])  # a final none is not asked again
        self.assertEqual(len(self.calls), n + 1)
        self.assertIn('"none"', llm.SYSTEM["topic"])

    def test_backfill_seeds_before_it_picks_rows_and_a_failed_attach_leaves_no_candidate(self):
        a, b = self.rec("Decision about the sync rewrite plan"), self.rec("Another decision about invoices")
        (self.state / "threads-index.json").write_text(json.dumps({"threads": {"t-aaa": {"title": "Sync Rewrite", "project": "p"}}, "records": {a: "t-aaa"}}), encoding="utf-8")
        mine = self.rec("A record somebody attaches while the model thinks")

        def reply(p):
            with self.db() as db:  # the author files `mine` under a topic while the call is out
                T.attach(db, mine, T.get_or_create(db, "p", "authors-pick", "cli", status="active")[0], "cli")
            return {"items": [{"n": n, "topic": inv, "quote": ""} for n in (1, 2)]}
        inv = self.topic("invoices")  # a list topic, so an attach call goes out
        self.reply = reply
        out = T.backfill(self.engine, str(self.vault), self.state)
        self.assertEqual(out["to_attach"], 2)  # the record the seed attached is not asked again
        self.assertFalse(any("sync-rewrite" in c for c in self.calls))  # a seed topic keeps its own records; backfill never offers it (BACKFILL_ORIGINS)
        self.assertEqual(self.attach_row(a)[1], "j2")
        self.assertEqual(self.attach_row(mine)[1], "cli")  # its author's attach was kept over the model's
        self.assertTrue(self.calls)
        self.assertEqual(self.row("SELECT count(*) FROM topics WHERE origin IN ('model','list')"), [(1,)])  # only the list topic: no answer made a topic

    def test_an_answer_naming_a_retired_topic_keeps_the_records_other_state(self):
        t = self.topic("old-subject")
        self.pad()
        a = self.rec("A decision on the old subject")
        with self.db() as db:
            T.set_ledger(db, a, "unknown", 2)

        def reply(p):
            with self.db() as db:
                db.execute("UPDATE topics SET status='retired' WHERE id=?", (t,))
            return {"items": [{"n": 1, "topic": t, "quote": "decision on the old"}]}
        self.reply = reply
        res = T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(res.get("gone"), 1)
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", a), [("unknown", 2)])  # no-op: not dropped
        self.assertIsNone(self.attach_row(a))

    def test_hard_forget_removes_a_topic_only_the_forgotten_record_held(self):
        a = self.rec("Plan the zeta migration", topic="zeta migration")
        b = self.rec("Shared subject one", topic="shared subject")
        c = self.rec("Shared subject two", topic="shared subject")
        thread = self.topic("from-a-thread", origin="thread")
        d = self.rec("Kept under a thread topic")
        with self.db() as db:
            T.attach(db, d, thread, "cli")
            merged = T.get_or_create(db, "p", "model made", "model")[0]
            T.merge(db, merged, thread)
        core = Core(self.vault, self.state)
        core.forget(a, "hard")
        self.assertEqual(self.row("SELECT count(*) FROM topics WHERE name LIKE '%zeta%' OR title LIKE '%zeta%'"), [(0,)])
        core.forget(b, "hard")
        self.assertEqual(self.row("SELECT count(*) FROM topics WHERE name='shared-subject'"), [(1,)])  # c still holds it
        core.forget(c, "hard")
        self.assertEqual(self.row("SELECT count(*) FROM topics WHERE name='shared-subject'"), [(0,)])
        core.forget(d, "hard")  # the thread topic is not record text; the model-made topic merged into it goes, and the thread topic is live again
        self.assertEqual(self.row("SELECT name, status FROM topics ORDER BY id"), [("from-a-thread", "active")])
        self.assertEqual(self.row("SELECT count(*) FROM topic_merge"), [(0,)])

    def test_walk_and_why_run_on_a_state_nobody_may_write(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("memrove_cli", ROOT / "scripts/memrove_v3.py")
        cli_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli_mod)
        self.assertNotIn("topic", cli_mod.WRITES_STATE)
        self.assertEqual(set(cli_mod.TOPIC_WRITES), {"backfill", "merge", "revert", "undo-model"})
        a = self.rec("Use the ranking index", topic="ranking")
        # SQLite's own -shm index and an empty -wal appear when a connection opens a WAL database that no other connection holds open; they carry no data
        snap = lambda: {str(p.relative_to(self.state)): p.read_bytes() for p in sorted(self.state.rglob("*"))
                        if p.is_file() and not p.name.endswith("-shm") and not (p.name.endswith("-wal") and p.stat().st_size == 0)}
        env = {**os.environ, "MEMROVE_READER": "local", "HOME": str(self.vault.parent)}
        cli = lambda *x: subprocess.run([sys.executable, str(ROOT / "scripts/memrove_v3.py"), "--vault", str(self.vault), "--state", str(self.state), *x], env=env, capture_output=True, text=True)
        before = snap()
        for args in (("topic", "ranking", "--project", "p"), ("topic", "--list"), ("why", a), ("topic", "backfill", "--dry-run"), ("topic", "undo-model", "--via", "backfill", "--dry-run")):
            r = cli(*args)
            self.assertEqual(r.returncode, 0, (args, r.stderr))
        self.assertIn("ranking", cli("topic", "ranking", "--project", "p").stdout)
        self.assertEqual(snap(), before)  # not one byte in the state changed

    def test_every_writer_queues_its_live_decision_rejected_lesson_and_preference_records(self):
        notes = self.vault / "notes"
        notes.mkdir()
        for i, kind in enumerate(T.KINDS):  # a hand-written or imported file the sync indexes
            (notes / f"h{i}.md").write_text(f'---\n{{"id": "hand{i}", "kind": "{kind}", "project": "p"}}\n---\nHand written {kind} number {i} about the gadget.\n', encoding="utf-8")
        (notes / "n.md").write_text('---\n{"id": "handnote", "kind": "note", "project": "p"}\n---\nJust a note about the gadget.\n', encoding="utf-8")
        (notes / "p.md").write_text('---\n{"id": "handpriv", "kind": "lesson", "project": "p", "visibility": "private"}\n---\nA private lesson about the gadget.\n', encoding="utf-8")
        self.engine.sync()
        (notes / "i.md").write_text("A file for the direct store ingest.\n", encoding="utf-8")
        self.engine.store.ingest({"id": "direct1", "kind": "rejected", "text": "Rejected through the store ingest", "source": "notes/i.md", "project": "p"})
        got = Core(self.vault, self.state).ingest([{"kind": "preference", "text": "Prefer short names in the gadget code", "project": "p"}, {"kind": "note", "text": "plain note"}])
        ledger = dict(self.row("SELECT record_id, state FROM topic_ledger"))
        for rid in ("hand0", "hand1", "hand2", "hand3", "direct1", got[0]["id"]):
            self.assertEqual(ledger.get(rid), "queued", rid)
        for rid in ("handnote", "handpriv", got[1]["id"]):
            self.assertNotIn(rid, ledger)


class Round3(Base):
    """State audit docs/state/2026-11-27-state-audit-topic-spine.md D2-D5."""
    def test_D2_a_refused_record_fails_alone_not_with_its_batch(self):
        t = self.topic("widget pipeline")
        ids = [self.rec(f"Decision {i} about the widget pipeline stage {i}") for i in range(6)]
        poison = self.rec("POISON text the model refuses to read")
        good = self.by_text({"widget": {"topic": t, "quote": "about the widget"}})
        self.reply = lambda payload: ("err", "unparsable") if "POISON" in payload else good(payload)
        for _ in range(3):
            with self.db() as db:
                T.run_batches(self.engine, str(self.vault), self.state, T.eligible(db), "backfill")
        self.assertEqual(self.row("SELECT record_id FROM topic_ledger WHERE state='failed'"), [(poison,)])
        self.assertEqual(self.row("SELECT count(*) FROM topic_attach")[0][0], len(ids))

    def test_D3_revert_of_the_outer_merge_puts_a_record_filed_under_the_inner_topic_back_under_it(self):
        A, B, C, D = (self.topic(n) for n in ("alpha", "beta", "gamma", "delta"))
        r, r2 = self.rec("A decision about alpha things"), self.rec("A decision about gamma things")
        with self.db() as db:
            m1, m2, m3 = T.merge(db, A, B), T.merge(db, B, C), T.merge(db, C, D)
            T.attach(db, r, A, "cli", "verified")
            T.attach(db, r2, C, "cli", "verified")
            T.revert(db, m2)  # B is live again with A inside; C keeps its own record
            under = lambda rid: T.eff(db, db.execute("SELECT topic_id FROM topic_attach WHERE record_id=?", (rid,)).fetchone()[0])[0][0]
            self.assertEqual((under(r), under(r2)), (B, D))
            T.revert(db, m1)
            self.assertEqual(under(r), A)

    def test_D4_seed_is_not_marked_done_when_an_input_was_unreadable_and_reseed_runs_it_again(self):
        self.rec("Decision about the pipeline")
        (self.state / "threads-index.json").write_text('{"threads": {"t1": {"project": "p", "title": "auth rewrite"', encoding="utf-8")  # torn write
        out = T.seed(self.engine, str(self.vault), self.state)
        self.assertEqual(out["partial"], ["threads-index.json"])
        self.assertEqual(self.row("SELECT count(*) FROM metadata WHERE key='topic_seed'")[0][0], 0)
        (self.state / "threads-index.json").write_text(json.dumps({"threads": {"t1": {"project": "p", "title": "auth rewrite"}}}), encoding="utf-8")
        self.assertEqual(T.seed(self.engine, str(self.vault), self.state)["threads"], 1)  # not "already": the marker was not written
        self.assertEqual(T.seed(self.engine, str(self.vault), self.state), {"already": True})
        self.assertEqual(T.seed(self.engine, str(self.vault), self.state, force=True)["threads"], 0)  # idempotent

    def test_D4_a_missing_threads_index_is_nothing_to_read_and_marks_the_seed(self):
        self.assertNotIn("partial", T.seed(self.engine, str(self.vault), self.state))
        self.assertEqual(self.row("SELECT count(*) FROM metadata WHERE key='topic_seed'")[0][0], 1)

    def test_D4_backfill_reseed_runs_the_seed_again_even_with_nothing_to_attach(self):
        T.seed(self.engine, str(self.vault), self.state)
        (self.state / "threads-index.json").write_text(json.dumps({"threads": {"t1": {"project": "p", "title": "auth rewrite"}}}), encoding="utf-8")
        self.assertEqual(T.backfill(self.engine, str(self.vault), self.state), {"topics": 0, "attached": 0, "to_attach": 0, "by_project": {}, "excluded": {}, "batch": T.BATCH, "calls_needed": 0, "dry_run": False})
        self.assertEqual(T.backfill(self.engine, str(self.vault), self.state, reseed=True)["seed"]["threads"], 1)

    def test_D5_a_forgotten_sessions_alias_rows_do_not_come_back(self):
        sid = "11111111-2222-3333-4444-555555555555"
        self.rec(session=sid)
        (self.state / "session-projects.json").write_text(json.dumps({sid: "p"}), encoding="utf-8")
        with self.db() as db:
            alias.rebuild(db, self.state)
        Core(self.vault, self.state).forget({"session": sid}, "hard")
        with self.db() as db:
            alias.rebuild(db, self.state)
        self.assertEqual(self.row("SELECT count(*) FROM session_alias WHERE session=?", sid)[0][0], 0)


class ListBuilding(Base):
    """2026-11-28: the first live slice made 146 model-named topics, 132 with one record. Attach is closed-list; a per-project list is built first; the model's attaches can be undone."""

    def fill(self, n, project="p", word="Invoices"):
        return [self.rec(f"{word} decision {i} must follow the ledger", project=project) for i in range(n)]

    def kinds(self):
        return ["T" if "TITLES:" in c else "R" for c in self.calls]

    def test_closed_list_an_answer_cannot_make_a_topic_and_the_prompts_no_longer_offer_it(self):
        self.pad()
        a = self.rec("A decision that wants a topic of its own")
        self.reply = lambda p: {"items": [{"n": 1, "topic": 0, "new": "Brand New Subject", "quote": "wants a topic of its own"}]}
        T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(self.row("SELECT name FROM topics"), [("pad-topic",)])
        self.assertIsNone(self.attach_row(a))
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", a), [("unknown", 1)])  # no answer: a try
        with self.db() as db:  # J2 holds to the same list: a name is no answer, the record goes to the backfill worker
            shown = T.topic_list(db, "p")
        b = self.rec("A window decision with a name of its own")
        T.j2_apply(self.engine, self.state, "p", shown, [(b, "decision", 0)], [{"kind": "decision", "n": 0, "topic": 0, "new": "Brand New Subject", "span": "a name of its own"}])
        self.assertEqual(self.row("SELECT name FROM topics"), [("pad-topic",)])
        self.assertEqual(self.row("SELECT state FROM topic_ledger WHERE record_id=?", b), [("queued",)])
        self.assertNotIn('"new"', llm.SYSTEM["topic"])
        self.assertNotIn('"new"', llm.SYSTEM["j2"])
        self.assertIn(str(T.CEILING), llm.SYSTEM["topiclist"])  # the prompt's ceiling is the code's

    def test_nofit_is_not_final_and_a_list_change_of_its_project_reopens_it(self):
        self.pad()
        a, b = self.rec("Decision about a subject the list lacks"), self.rec("Another decision the list lacks")
        other = self.rec("A decision of another project", project="q")
        with self.db() as db:
            T.set_ledger(db, other, "nofit")
        self.reply = self.by_text({"lacks": {"topic": 0, "nofit": True}})
        T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id IN (?,?)", a, b), [("nofit", 0), ("nofit", 0)])
        n = len(self.calls)
        T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(len(self.calls), n)  # not asked again while the list is the same
        with self.db() as db:
            T.get_or_create(db, "p", "a subject the list lacked", "cli")
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id IN (?,?)", a, b), [("queued", 0), ("queued", 0)])
        self.assertEqual(self.row("SELECT state FROM topic_ledger WHERE record_id=?", other), [("nofit",)])  # another project's list did not change

    def test_a_topic_made_while_the_model_answers_is_not_a_nofit(self):
        self.pad()
        a = self.rec("Decision about a subject the list lacks")

        def reply(p):
            with self.db() as db:
                T.get_or_create(db, "p", "made during the call", "list")
            return {"items": [{"n": 1, "topic": 0, "nofit": True}]}
        self.reply = reply
        T.run_queue(self.engine, self.vault, self.state)
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id=?", a), [("unknown", 0)])  # asked again with the fresh list, no try counted

    def test_a_batch_over_the_no_fit_rate_stops_attaching_builds_the_list_and_resumes(self):
        self.topic("other subject")
        self.fill(12)

        def reply(p):
            if "TITLES:" in p:
                return {"topics": [{"name": "invoice ledger", "records": [1, 2, 3, 4, 5, 6]}]}
            t = self.row("SELECT id FROM topics WHERE name='invoice-ledger'")
            return {"items": [{"n": n, **({"topic": t[0][0], "quote": "must follow the ledger"} if t else {"topic": 0, "nofit": True})} for n in range(1, len(p.split("RECORDS:\n")[1].splitlines()) + 1)]}
        self.reply = reply
        with mock.patch.object(T, "BATCH", 6), self.db() as db:
            res = T.run_batches(self.engine, str(self.vault), self.state, T.eligible(db), "backfill")
        self.assertEqual(self.kinds(), ["R", "T", "R", "R"])  # the first batch found no fit: list, then the 12 records (6 reopened + 6 not yet asked)
        self.assertEqual((res["lists"], res["topics_made"], res["nofit"], res["attached"]), (1, 1, 6, 12))
        self.assertEqual(self.row("SELECT count(*) FROM topic_attach WHERE via='backfill'"), [(12,)])
        self.assertEqual(self.row("SELECT origin, status FROM topics WHERE name='invoice-ledger'"), [("list", "candidate")])

    def test_list_building_is_bounded_at_two_rounds_per_project_and_leaves_no_empty_topic(self):
        self.topic("other subject")
        self.fill(12)

        def reply(p):
            if "TITLES:" in p:
                return {"topics": [{"name": f"subject number {self.kinds().count('T')}", "records": [1, 2]}]}
            return {"items": [{"n": n, "topic": 0, "nofit": True} for n in range(1, len(p.split("RECORDS:\n")[1].splitlines()) + 1)]}
        self.reply = reply
        with mock.patch.object(T, "BATCH", 6), self.db() as db:
            res = T.run_batches(self.engine, str(self.vault), self.state, T.eligible(db), "backfill")
        self.assertEqual(self.kinds(), ["R", "T", "R", "T", "R"])  # two list calls, then the project is left
        self.assertEqual(res["needs_list"], ["p"])
        self.assertGreater(self.row("SELECT count(*) FROM topic_ledger WHERE state='nofit'")[0][0], 0)
        self.assertEqual(self.row("SELECT name FROM topics"), [("other-subject",)])  # the topics the lists made held no record: removed

    def test_a_failed_list_call_leaves_the_project_for_the_next_run(self):
        self.fill(6)
        self.reply = lambda p: ("err", "unparsable")
        with self.db() as db:
            res = T.run_batches(self.engine, str(self.vault), self.state, T.eligible(db), "backfill")
        self.assertEqual((res["list_failed"], res["stopped"], res["calls"]), (["p"], "", 1))
        self.assertEqual(self.row("SELECT count(*) FROM topic_ledger WHERE state IN ('failed','nofit','attached')"), [(0,)])

    def test_the_list_sample_is_spread_over_sessions_not_the_newest_first(self):
        rows = [(f"a{i}", {"session": "A", "valid_from": f"2026-11-{30 - i:02d}", "text": f"newest session decision {i}"}) for i in range(20)]
        rows += [(f"{s}{i}", {"session": s, "valid_from": f"2026-10-0{i + 1}", "text": f"older session {s} decision {i}"}) for s in "BC" for i in range(4)]
        with self.db() as db:
            got = T.spread(db, rows, 9)
        self.assertEqual(sorted(r["session"] for _, r in got), ["A"] * 3 + ["B"] * 3 + ["C"] * 3)  # a newest-first cut would be 9 of A
        with self.db() as db:
            many = T.spread(db, [(f"s{i}", {"session": f"S{i}", "valid_from": f"2026-01-{i % 28 + 1:02d}"}) for i in range(300)], 150)
        self.assertEqual(len({r["session"] for _, r in many}), 150)  # more sessions than the sample holds: thinned evenly, none doubled
        ids = self.fill(6)  # the titles the model reads come from the spread
        seen = []
        with self.db() as db:
            T.build_list(self.engine.store._connect, "p", T.eligible(db, "p"), lambda payload, n: seen.append(payload) or {"topics": []})
        self.assertIn("[6] Invoices decision", seen[0])
        self.assertIn("EXISTING TOPICS", seen[0])
        self.assertEqual(len(ids), 6)

    def test_the_size_ceiling_holds_for_a_proposal_and_for_an_attach(self):
        self.fill(8)
        data = {"topics": [{"name": "broad area", "records": [1, 2, 3, 4, 5]}, {"name": "singleton", "records": [1]}, {"name": "", "records": [1, 2]},
                           {"name": "x" * 61, "records": [1, 2]}, {"name": "good subject", "records": [1, 2, 3]}, {"name": "Good Subject", "records": [4, 5]}]}
        with mock.patch.object(T, "CEILING", 4), self.db() as db:
            got = T.build_list(self.engine.store._connect, "p", T.eligible(db, "p"), lambda payload, n: data)
        self.assertEqual(got["dropped"], {"broad": 1, "thin": 1, "name": 2})  # an area, a singleton and two bad names never become topics
        self.assertEqual(self.row("SELECT name, origin, status FROM topics"), [("good-subject", "list", "candidate")])  # the same name twice is one topic
        t = self.row("SELECT id FROM topics")[0][0]
        self.reply = lambda p: {"items": [{"n": n, "topic": t, "quote": "must follow the ledger"} for n in range(1, 9)]}
        with mock.patch.object(T, "CEILING", 3), self.db() as db:
            res = T.run_batches(self.engine, str(self.vault), self.state, T.eligible(db), "backfill")
        self.assertEqual(self.row("SELECT count(*) FROM topic_attach WHERE topic_id=?", t), [(3,)])  # the topic took 3, the other 5 are no-fit: it needs a narrower topic
        self.assertEqual((res["attached"], res["nofit"]), (3, 5))

    def test_a_full_topic_of_any_origin_takes_no_more_and_its_overflow_is_split_under_it(self):
        """The live miss: a broad cli-made seed topic (technical-radar) filled to the ceiling with records that belonged to narrower subjects."""
        broad = self.topic("broad area")  # origin cli, not a list topic
        for i in range(3):
            r = self.rec(f"Broad filler {i} about the area", session=f"B{i}")
            with self.db() as db:
                T.attach(db, r, broad, "cli", "verified")
        self.fill(6)

        def reply(p):
            if "TITLES:" in p:
                return {"topics": [{"name": "invoice ledger", "records": [1, 2, 3], "under": "Broad Area"}]}
            t = self.row("SELECT id FROM topics WHERE name='invoice-ledger'")
            return {"items": [{"n": n, "topic": t[0][0] if t else broad, "quote": "must follow the ledger"} for n in range(1, len(p.split("RECORDS:\n")[1].splitlines()) + 1)]}
        self.reply = reply
        with mock.patch.object(T, "CEILING", 3), self.db() as db:
            res = T.run_batches(self.engine, str(self.vault), self.state, T.eligible(db), "backfill")
        self.assertEqual(self.kinds()[:2], ["R", "T"])  # the whole first batch bounced off the full topic: list building followed
        self.assertIn("T%d broad-area [FULL" % broad, self.calls[0])  # the attach list marks it
        self.assertIn("broad-area [FULL]", self.calls[1])  # so does the list-building prompt
        self.assertEqual(self.row("SELECT count(*) FROM topic_attach WHERE topic_id=?", broad), [(3,)])  # no record was added to it
        self.assertGreaterEqual(res["nofit"], 6)
        self.assertEqual(self.row("SELECT name, origin, parent FROM topics WHERE name='invoice-ledger'"), [("invoice-ledger", "list", broad)])
        ro = MemoryStore(self.state, self.vault, read_only=True)
        self.assertRegex(T.walk(ro, self.state, "broad area", "p"), r"narrower: t\d+ invoice-ledger \(3\)")  # the broad topic's walk reaches the new one

    def test_an_under_that_names_no_full_topic_is_no_parent(self):
        self.pad()
        self.fill(6)
        data = {"topics": [{"name": "ledger entries", "records": [1, 2], "under": "no such topic"}, {"name": "ledger totals", "records": [3, 4], "under": "pad-topic"}]}
        with self.db() as db:
            got = T.build_list(self.engine.store._connect, "p", T.eligible(db, "p"), lambda payload, n: data)  # pad-topic is live but not full
        self.assertEqual(len(got["made"]), 2)
        self.assertEqual(self.row("SELECT parent FROM topics WHERE name IN ('ledger-entries','ledger-totals')"), [(None,), (None,)])

    def test_unknown_and_single_session_projects_are_left_out_and_named(self):
        self.pad()
        self.fill(6, "unknown", "Mystery")
        for i in range(6):
            self.rec(f"Solitary decision {i} from one session", project="solo", session="ONLY")
        self.fill(6, "p", "Kept")
        ro = MemoryStore(self.state, self.vault, read_only=True)
        dry = T.backfill(type("E", (), {"store": ro})(), str(self.vault), self.state, dry_run=True, project=None)
        self.assertEqual(dry["excluded"]["unknown"], {"records": 6, "why": "no project name"})
        self.assertEqual(dry["excluded"]["solo"], {"records": 6, "why": "1 session"})
        self.assertEqual(list(dry["by_project"]), ["p"])
        self.assertEqual(dry["to_attach"], 6)
        self.reply = lambda p: {"items": []}
        T.run_queue(self.engine, self.vault, self.state)
        self.assertTrue(self.calls and all("Kept decision" in c for c in self.calls))  # not one record of a left-out project was sent
        with self.db() as db:
            ids = [i for i, _ in T.eligible(db)]
        self.assertEqual(len(ids), 6 + 6 + 6)  # the left-out records stay as they were, queued, none failed
        self.assertEqual(self.row("SELECT count(*) FROM topic_ledger WHERE state IN ('failed','none','nofit')"), [(0,)])

    def test_a_project_with_one_session_is_named_with_its_session_count(self):
        for i in range(6):
            self.rec(f"Solitary decision {i} here", project="solo", session="ONLY")
        with self.db() as db:
            kept, out = T.usable(db, T.eligible(db))
        self.assertEqual((kept, out), ([], {"solo": "1 session"}))

    def test_every_topic_of_a_project_reaches_the_attach_prompt_and_a_list_over_the_limit_is_reported_not_cut(self):
        ids = [self.topic(f"subject {i}") for i in range(100)]  # the old prompt showed 60
        self.pad()
        self.rec("A decision to file under the long list")
        self.reply = lambda p: {"items": [{"n": 1, "topic": 0, "none": True}]}
        T.run_queue(self.engine, self.vault, self.state)
        self.assertTrue(all(f"T{i} " in self.calls[-1] for i in ids))
        self.assertEqual(len(T.j2_snapshot(self.engine, "p")), 101)  # J2 shows the same whole list
        n = len(self.calls)
        with mock.patch.object(T, "LIST_CAP", 50):
            res = T.run_batches(self.engine, str(self.vault), self.state, [("x", {"project": "p"})], "backfill")
        self.assertEqual((res["list_too_long"], len(self.calls)), (["p"], n))  # a list that long is a finding, not something to cut quietly

    def undo_world(self):
        r = [self.rec(f"Record {i} of the undo world") for i in range(8)]
        with self.db() as db:
            tid = lambda name, origin: T.get_or_create(db, "p", name, origin)[0]
            m1, m2, m3, th, wu = tid("model one", "model"), tid("model two", "model"), tid("model three", "model"), tid("a thread", "thread"), tid("a writeup", "writeup")
            for rid, topic, via in ((r[0], m1, "backfill"), (r[1], m1, "backfill"), (r[2], m2, "backfill"), (r[3], m2, "cli"), (r[4], th, "backfill"),
                                     (r[5], th, "j2"), (r[6], wu, "backfill"), (r[7], m3, "j2")):
                T.attach(db, rid, topic, via)
        return r, dict(m1=m1, m2=m2, m3=m3, th=th, wu=wu)

    def test_undo_model_takes_back_backfill_attaches_to_model_topics_only_and_is_idempotent(self):
        r, t = self.undo_world()
        attaches = lambda: dict(self.row("SELECT record_id, topic_id FROM topic_attach"))
        before = attaches()
        ro = MemoryStore(self.state, self.vault, read_only=True)
        with ro._connect() as db:
            dry = T.undo_model(db, "backfill", dry_run=True)
        self.assertEqual(dry, {"attaches": 3, "topics": 1, "ledger_rows": 3, "kept": {"model": 2, "thread": 2, "writeup": 1}, "dry_run": True})
        self.assertEqual(attaches(), before)  # a dry run changed nothing
        with self.db() as db:
            out = T.undo_model(db, "backfill")
        self.assertEqual({k: out[k] for k in ("attaches", "topics", "ledger_rows", "kept")}, {k: dry[k] for k in ("attaches", "topics", "ledger_rows", "kept")})  # the dry run said what the run did
        self.assertEqual(attaches(), {k: v for k, v in before.items() if k not in r[:3]})  # model two keeps its cli record; thread and write-up attaches stay
        self.assertEqual(sorted(i for (i,) in self.row("SELECT id FROM topics WHERE origin='model'")), [t["m2"], t["m3"]])  # model one held nothing else: gone
        self.assertEqual(self.row("SELECT state, tries FROM topic_ledger WHERE record_id IN (?,?,?)", *r[:3]), [("queued", 0)] * 3)  # can be asked again
        self.assertEqual(self.row("SELECT record_id, topic_id, via FROM topic_attach_log ORDER BY record_id"), sorted((r[i], t["m1"] if i < 2 else t["m2"], "undo:backfill") for i in range(3)))  # logged
        self.assertEqual(self.row("SELECT state FROM topic_ledger WHERE record_id IN (?,?)", r[4], r[6]), [("attached",)] * 2)
        with self.db() as db:
            again = T.undo_model(db, "backfill")
        self.assertEqual((again["attaches"], again["topics"], again["ledger_rows"]), (0, 0, 0))
        with self.db() as db:  # the undone records are eligible again: no ledger state hides them
            self.assertTrue(set(r[:3]) <= {i for i, _ in T.eligible(db, "p", states=("queued",))})
        with self.assertRaises(ValueError), self.db() as db:
            T.undo_model(db, "cli")
        with self.assertRaises(ValueError), self.db() as db:
            T.undo_model(db, "backfill", origin="list")

    def test_a_seed_topic_in_the_project_does_not_turn_backfill_nofit_into_unknown(self):
        self.topic("a product key", origin="cli")  # live 2026-11-28: a seed topic the backfill list leaves out read as "a topic was made meanwhile"
        self.topic("invoices")
        self.pad()
        a = self.rec("A decision on shipping labels")
        self.reply = lambda p: {"items": [{"n": n, "topic": 0, "nofit": True} for n in range(1, 41)]}
        T.backfill(self.engine, str(self.vault), self.state)
        self.assertEqual(self.row("SELECT state FROM topic_ledger WHERE record_id=?", a), [("nofit",)])

    def test_undo_with_origin_cli_requeues_records_and_keeps_the_author_topics(self):
        r = [self.rec(f"Decision {i} about the product as a whole") for i in range(3)]
        with self.db() as db:
            cli = T.get_or_create(db, "p", "the product", "cli")[0]
            T.attach(db, r[0], cli, "backfill"), T.attach(db, r[1], cli, "cli"), T.attach(db, r[2], cli, "j2")
        with self.db() as db:
            out = T.undo_model(db, "backfill", origin="cli")
        self.assertEqual((out["attaches"], out["topics"]), (1, 0))
        self.assertEqual(sorted(i for (i,) in self.row("SELECT record_id FROM topic_attach")), sorted(r[1:]))  # the author's own and j2 attaches stay
        self.assertEqual(self.row("SELECT id FROM topics WHERE origin='cli'"), [(cli,)])  # an author topic is never deleted
        self.assertEqual(self.row("SELECT state FROM topic_ledger WHERE record_id=?", r[0]), [("queued",)])
        self.assertIn("most specific", llm.SYSTEM["topic"])  # the re-ask prefers a narrower topic

    def test_the_ledger_migration_rebuilds_an_old_table_once_and_keeps_its_rows(self):
        a = self.rec("A record with an old ledger row")
        raw = sqlite3.connect(self.state / "memory.sqlite3")
        raw.executescript("DROP TABLE topic_ledger; CREATE TABLE topic_ledger (record_id TEXT PRIMARY KEY, state TEXT NOT NULL CHECK(state IN ('queued','attached','none','unknown','failed')), "
                          "tries INTEGER NOT NULL DEFAULT 0, ts TEXT NOT NULL);")
        raw.execute("INSERT INTO topic_ledger VALUES (?,?,?,?)", (a, "unknown", 2, "2026-11-28T00:00:00+00:00"))
        raw.commit()
        with self.assertRaises(sqlite3.IntegrityError):
            raw.execute("INSERT INTO topic_ledger VALUES ('x','nofit',0,'t')")
        raw.close()
        with MemoryStore(self.state, self.vault, read_only=True)._connect() as db:  # a read-only open reads it and leaves it alone
            self.assertEqual(len(db.execute("SELECT * FROM topic_ledger").fetchall()), 1)
        store = MemoryStore(self.state, self.vault)
        with store._connect() as db:
            self.assertEqual(db.execute("SELECT * FROM topic_ledger").fetchall(), [(a, "unknown", 2, "2026-11-28T00:00:00+00:00")])
            T.set_ledger(db, a, "nofit")
        MemoryStore(self.state, self.vault)  # a second open finds nothing to do
        self.assertEqual(self.row("SELECT state FROM topic_ledger WHERE record_id=?", a), [("nofit",)])
        self.assertEqual(self.row("SELECT count(*) FROM sqlite_master WHERE name LIKE 'topic_ledger%'"), [(1,)])


class Concepts:
    """A stand-in for the daemon's embedder with the same interface: a text is the count of each concept's words in it (Turkish and English words share an axis), unit length."""
    name, dim, titled = "fake-concepts", 3, False
    AXES = (("graph", "graf"), ("invoice", "fatura"), ("cache", "onbellek"))

    def embed(self, texts, kind="doc", titles=None):
        import array
        out = []
        for t in texts:
            v = [float(sum(t.lower().count(w) for w in axis)) for axis in self.AXES]
            n = sum(x * x for x in v) ** 0.5 or 1.0
            out.append(array.array("f", (x / n for x in v)))
        return out

    def embed_query(self, texts):
        return self.embed(texts, "query")


class Meaning(Base):
    """`topic <query>` in the owner's Turkish: a query no topic name matches is ranked by meaning over names, titles and attached records."""

    def setUp(self):
        super().setUp()
        import memrove_v3_embed as E
        self.emb, rows = Concepts(), []
        self.t = {name: self.topic(name) for name in ("graph recall", "export format", "build speed", "invoice backlog")}  # the last holds no record (a thread or write-up seed): only its name can match
        for topic, text in (("graph recall", "Walk the graph edges before recall"), ("export format", "Invoice totals go last in the export"), ("build speed", "Keep the cache between builds")):
            rid = self.rec(text)
            with self.db() as db:
                T.attach(db, rid, self.t[topic], "cli", "verified")
                rows.append((rid, T._rec(db, rid)))
        E.VecStore(self.state).refresh(rows, self.emb)  # record vectors as sync leaves them in vectors.sqlite3
        self.ro = MemoryStore(self.state, self.vault, read_only=True)

    def test_a_turkish_query_lists_the_nearest_topics_with_ids_and_walks_the_best(self):
        by_name = T.walk(self.ro, self.state, "graf", "p", embedder=self.emb)  # matches the topic name's concept
        self.assertTrue(by_name.startswith("no topic name matches 'graf'; closest by meaning:\n  t%d graph-recall [p] 1 records" % self.t["graph recall"]), by_name)
        self.assertIn("topic t%d graph-recall [active] project p" % self.t["graph recall"], by_name)  # the best one is walked
        by_record = T.walk(self.ro, self.state, "fatura", "p", embedder=self.emb)  # "export format" names no invoice: its attached record does
        near = [ln for ln in by_record.splitlines() if ln.startswith("  t")]
        self.assertEqual(len(near), 4)  # every topic, best first, each with its id
        self.assertEqual({ln.split()[0] for ln in near[:2]}, {"t%d" % self.t["export format"], "t%d" % self.t["invoice backlog"]})  # one by its record, one (no record) by its name

    def test_a_word_match_stays_the_first_try_and_a_silent_daemon_is_said(self):
        boom = mock.Mock(side_effect=AssertionError("asked the embedder"))
        self.assertIn("topic t%d graph-recall" % self.t["graph recall"], T.walk(self.ro, self.state, "graph recall", "p", embedder=boom))
        boom.embed_query.assert_not_called()
        out = T.walk(self.ro, self.state, "graf", "p")  # no embedder given: the daemon socket does not exist
        self.assertTrue(out.startswith("no topic matches 'graf'") and "daemon is off" in out, out)


if __name__ == "__main__":
    unittest.main()
