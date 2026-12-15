#!/usr/bin/env python3
"""The living graph: a save writes near edges, settle types or tombstones them, a lower origin never overwrites a higher one, search shows the edges
within its old length and logs them, the typer is off by default. Real sync engine and real CLI on temporary stores; no model call."""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.dont_write_bytecode = True
import memrove_core as C  # noqa: E402
import memrove_v3_chatsearch as cs  # noqa: E402
import memrove_v3_docsearch as docsearch  # noqa: E402
import memrove_v3_exposure as ex  # noqa: E402
import memrove_v3_graph as G  # noqa: E402
import memrove_v3_llm as llm  # noqa: E402
import memrove_v3_near as near  # noqa: E402
import memrove_v3_suspense as suspense  # noqa: E402
import memrove_v3_typer as typer  # noqa: E402
from memrove_v3_sync import SyncEngine, render  # noqa: E402

TEXTS = ["Use the zebrafish queue for the ingestion pipeline", "Switch the ingestion pipeline to the zebrafish queue v2",
         "Zebrafish queue ingestion pipeline needs retries", "Zebrafish ingestion queue pipeline keeps a dead letter list", "Paint the bike shed green"]


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="v3-living-graph-")
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        self.vault, self.state = base / "vault", base / "state"
        self.vault.mkdir()
        self.engine = SyncEngine(self.vault, self.state)
        patch = mock.patch.object(docsearch, "repos", return_value=[])   # search walks every docs/*.md of the repos on this machine: none here
        patch.start()
        self.addCleanup(patch.stop)

    def put(self, rid, text, project="p", **meta):
        path = self.vault / f"notes/observed/decision/{rid}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render({"id": rid, "kind": "decision", "project": project, "status": "active", "valid_from": "2026-11-05", **meta}, text + "\n"), encoding="utf-8")
        return self.engine.sync(full=False)

    def typer_on(self):
        (self.state / "llm-config.json").write_text(json.dumps({"graph_typer": True}), encoding="utf-8")   # edges are queued for the typer only while it is on

    def put_all(self, n=4):
        for i, t in enumerate(TEXTS[:n]):
            self.put(f"d{i}", t)

    def sql(self, q, *args):
        with self.engine.store._connect() as db:
            return db.execute(q, args).fetchall()

    def near_edges(self, src=None):
        return self.sql("SELECT src,dst,score,origin FROM graph_edges WHERE type='near'" + (" AND src=?" if src else "") + " ORDER BY src,dst", *([src] if src else []))

    def settle(self, new, nb, mode, why=None):
        return suspense.settle(self.engine, new, nb, mode, why)


class SaveWritesNearEdges(Base):
    def test_save_links_similar_records_and_resync_adds_nothing(self):
        self.put_all()
        rows = self.near_edges("d2")
        self.assertEqual({r[1] for r in rows}, {"d0", "d1"})   # the two similar records, not the bike shed
        self.assertTrue(all(r[2] >= near.FLOOR and r[3] == "auto" for r in rows))
        self.assertLessEqual(len(self.near_edges("d3")), near.MAX_NEAR)
        self.assertEqual(self.near_edges("d4"), [])   # nothing similar: no edge
        self.assertEqual(self.sql("SELECT 1 FROM typer_queue"), [])   # the typer is off: no edge waits for it
        before = (self.near_edges(), self.sql("SELECT * FROM near_done"))
        self.put("d3", TEXTS[3])   # same text again: the file is rewritten, the edges-done mark holds
        self.engine.sync(full=True)
        self.assertEqual((self.near_edges(), self.sql("SELECT * FROM near_done")), before)

    def test_edges_are_in_the_save_transaction(self):
        self.put_all(3)
        with self.engine.store._connect() as db:   # one connection sees the record and its edges together or neither
            n = db.execute("SELECT count(*) FROM graph_edges g JOIN records r ON r.id=g.src WHERE g.type='near'").fetchone()[0]
        self.assertEqual(n, len(self.near_edges()))
        with mock.patch.object(near.Linker, "link", side_effect=RuntimeError("boom")), mock.patch("sys.stderr"):
            res = self.put("d9", "Zebrafish queue ingestion pipeline again")
        self.assertEqual(res["indexed"], 1)   # a linker failure is a warning: the save stands
        self.assertEqual(res["warnings"][0]["source"], "near")
        self.assertEqual(self.near_edges("d9"), [])

    def test_offer_prints_the_near_neighbours(self):
        self.put_all()
        lines = suspense.offer(self.engine, self.state, "p", TEXTS[2], "d2", "s1", set())
        self.assertLessEqual(len([ln for ln in lines if ln.startswith("neighbour ")]), suspense.NEAR_SHOWN)
        self.assertTrue(lines[-1].startswith("  answer each:"), lines)   # the meaning of the answers, once
        near_lines = [ln for ln in lines if " near 0." in ln.split("\n")[0]]
        self.assertEqual(len(near_lines), 2, lines)   # the two near edges the save wrote, with their scores, first
        self.assertTrue(all("--contradicts" in ln and "--refines" in ln for ln in near_lines), lines)
        self.assertTrue(lines[0].startswith("neighbour rec:d0 ("), lines)   # best score first
        self.assertEqual({r[0] for r in self.sql("SELECT nb_id FROM suspense WHERE new_id='d2'")} & {"d0", "d1"}, {"d0", "d1"})   # booked as open pairs

    def test_a_small_edit_keeps_the_near_edges_that_stay_similar(self):
        self.put_all()
        before = {r[1] for r in self.near_edges("d2")}
        self.put("d2", TEXTS[2] + " today")
        self.assertEqual({r[1] for r in self.near_edges("d2")}, before)

    def test_a_changed_text_replaces_only_its_own_auto_edges(self):
        self.put_all()
        self.settle("d2", "d0", "rests_on", "builds on it")
        self.put("d2", "Bike shed paint colours and brushes")   # no longer similar to anything
        self.assertEqual(self.near_edges("d2"), [])
        self.assertEqual(self.sql("SELECT origin FROM graph_edges WHERE src='d2' AND dst='d0' AND type='rests_on'"), [("agent",)])   # the agent's edge stays


class SettleTypes(Base):
    def test_each_type_and_unrelated(self):
        self.put_all()
        for mode in ("rests_on", "refines", "contradicts"):
            self.settle("d2", "d0", mode, f"why {mode}")
            row = self.sql("SELECT origin, why FROM graph_edges WHERE src='d2' AND dst='d0' AND type=?", mode)
            self.assertEqual(row, [("agent", f"why {mode}")])
        self.assertEqual(self.sql("SELECT 1 FROM graph_edges WHERE src='d2' AND dst='d0' AND type='near'"), [])   # the typed edge took the near edge's place
        with self.assertRaises(ValueError):
            self.settle("d2", "d1", "refines", "")   # a relation needs a why
        self.settle("d2", "d1", "unrelated")
        self.assertEqual(self.sql("SELECT 1 FROM graph_edges WHERE src='d2' AND dst='d1'"), [])
        self.assertEqual(self.sql("SELECT a,b,by FROM edge_tombstone"), [("d1", "d2", "agent:memrove-cli")])

    def test_a_later_save_does_not_recreate_a_tombstoned_pair(self):
        self.put_all()
        self.settle("d2", "d1", "unrelated")
        self.put("d2", TEXTS[2] + " and more retries")   # changed text: linked again
        self.put("d1", TEXTS[1] + " today")
        self.assertEqual(self.sql("SELECT 1 FROM graph_edges WHERE (src='d2' AND dst='d1') OR (src='d1' AND dst='d2')"), [])
        with self.engine.store._connect() as db:   # and no writer below the agent can
            self.assertEqual(G.add_edge(db, "d2", "d1", "near", "again", G.provenance("code:near", "code"), score=0.9), "tombstoned")
            self.assertEqual(G.add_edge(db, "d2", "d1", "relates", "model", G.provenance("job:j5", "model", model="haiku", job="j5")), "tombstoned")

    def test_undo_queues_the_restored_edge_only_while_the_typer_is_on(self):
        self.put_all()   # typer off: nothing queued
        self.settle("d2", "d0", "contradicts", "they disagree")
        self.settle("d2", "d0", "undo")
        self.assertEqual(self.sql("SELECT 1 FROM typer_queue"), [])
        self.typer_on()
        self.settle("d2", "d0", "contradicts", "they disagree again")
        self.settle("d2", "d0", "undo")
        self.assertEqual(self.sql("SELECT src, dst FROM typer_queue"), [("d2", "d0")])

    def test_undo_restores_the_prior_row(self):
        self.put_all()
        near_row = self.sql("SELECT why, score, origin, prov FROM graph_edges WHERE src='d2' AND dst='d0' AND type='near'")
        self.settle("d2", "d0", "contradicts", "they disagree")
        self.settle("d2", "d0", "undo")
        self.assertEqual(self.sql("SELECT why, score, origin, prov FROM graph_edges WHERE src='d2' AND dst='d0' AND type='near'"), near_row)
        self.assertEqual(self.sql("SELECT 1 FROM graph_edges WHERE type='contradicts'"), [])
        self.settle("d2", "d1", "unrelated")
        self.settle("d2", "d1", "undo")   # the tombstone goes and the near edge is back
        self.assertEqual(self.sql("SELECT 1 FROM edge_tombstone"), [])
        self.assertEqual(len(self.sql("SELECT 1 FROM graph_edges WHERE src='d2' AND dst='d1' AND type='near'")), 1)
        self.settle("d2", "d0", "contradicts", "again")
        self.sql("UPDATE graph_edges SET why='edited', ts='x' WHERE type='contradicts'")   # a later writer changed the row: no blind undo
        with self.assertRaises(ValueError):
            self.settle("d2", "d0", "undo")


class RankGuard(Base):
    def test_a_lower_origin_cannot_overwrite_a_higher_one(self):
        with self.engine.store._connect() as db:
            G.ensure(db)
            agent = G.provenance("agent:x", "agent")
            self.assertEqual(G.add_edge(db, "a", "b", "contradicts", "agent says so", agent), "new")
            for prov in (G.provenance("job:j5", "model", model="haiku", job="j5"), G.provenance("job:typer", "model", job="typer"), G.provenance("code:near", "code")):
                self.assertEqual(G.add_edge(db, "a", "b", "contradicts", "a model guess", prov), "kept")
            row = db.execute("SELECT why, origin FROM graph_edges WHERE src='a' AND dst='b'").fetchone()
            self.assertEqual(tuple(row), ("agent says so", "agent"))
            self.assertEqual(G.add_edge(db, "a", "b", "contradicts", "owner says so", G.provenance("user", "user")), "updated")   # a higher one does
            self.assertEqual(db.execute("SELECT origin FROM graph_edges WHERE src='a' AND dst='b'").fetchone()[0], "owner")

    def test_old_rows_keep_their_meaning(self):
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE graph_edges(src TEXT NOT NULL, dst TEXT NOT NULL, type TEXT NOT NULL, why TEXT NOT NULL, prov TEXT NOT NULL, ts TEXT NOT NULL, PRIMARY KEY(src,dst,type))")
        for dst, basis in (("o", "user"), ("g", "agent"), ("m", "model")):
            db.execute("INSERT INTO graph_edges VALUES ('s',?,'relates','w',?,'2026-10-01')", (dst, json.dumps({"by": "x", "basis": basis, "at": "2026-10-01"})))
        G.ensure(db)
        self.assertEqual(dict(db.execute("SELECT dst, origin FROM graph_edges")), {"o": "owner", "g": "agent", "m": "model"})


class SearchShowsEdges(Base):
    """Hit `h` (the only record the query finds) has edges to records the query does not find."""
    TOPICS = ("CREATE TABLE IF NOT EXISTS topics (id INTEGER PRIMARY KEY, project TEXT NOT NULL, name TEXT NOT NULL, title TEXT NOT NULL DEFAULT '', aliases TEXT NOT NULL DEFAULT '[]', "
              "parent INTEGER, status TEXT NOT NULL DEFAULT 'active', merged_into INTEGER, rev INTEGER NOT NULL DEFAULT 0, origin TEXT NOT NULL DEFAULT '', ts TEXT NOT NULL DEFAULT '')",
              "CREATE TABLE IF NOT EXISTS topic_attach (record_id TEXT PRIMARY KEY, topic_id INTEGER NOT NULL, via TEXT NOT NULL, status TEXT NOT NULL, q_ok INTEGER NOT NULL DEFAULT 0, "
              "rev_seen INTEGER NOT NULL DEFAULT 0, merge_id INTEGER, ts TEXT NOT NULL DEFAULT '')")

    def setUp(self):
        super().setUp()
        old = cs.GRAPH_SHARE   # a one-hit answer is one short line: give the edge lines room, except in the length test
        cs.GRAPH_SHARE = 5.0
        self.addCleanup(setattr, cs, "GRAPH_SHARE", old)
        self.put("h", "quokkaflux routing table design")
        for rid, text in (("n1", "alpha budget notes"), ("n2", "bravo hiring plan"), ("n3", "charlie travel rules"), ("n4", "delta invoice flow"), ("n5", "echo lunch menu"), ("n6", "foxtrot paint colours")):
            self.put(rid, text)
        self.agent, self.model = G.provenance("agent:x", "agent"), G.provenance("job:j5", "model", model="haiku", job="j5")
        self.near_rows = {r[1] for r in self.near_edges("h")}

    def edge(self, dst, typ, prov=None, score=None, src="h"):
        with self.engine.store._connect() as db:
            G.add_edge(db, src, dst, typ, f"{typ} why", prov or self.agent, score=score)

    def search(self, q="quokkaflux", **kw):
        return cs.search(self.state, q, expand=False, **kw)

    def under(self, out):
        lines = out.splitlines()
        i = next(n for n, ln in enumerate(lines) if ln.startswith("rec:h|"))
        got = []
        for ln in lines[i + 1:]:
            if not ln.startswith("  > "):
                break
            got.append(ln)
        return got

    def test_typed_first_then_one_near_line_and_the_hidden_ones_stay_hidden(self):
        self.edge("n1", "refines")
        self.edge("n2", "contradicts")
        self.edge("n3", "relates", self.model)   # a candidate edge of the old model jobs: hidden
        self.edge("n4", "near", G.provenance("code:near", "code"), 0.40)
        self.edge("n5", "near", G.provenance("code:near", "code"), 0.55)
        self.edge("n6", "relates", G.provenance("job:typer", "model", job="typer"))   # the typer's edge: shown, marked `?`
        under = self.under(self.search())
        self.assertEqual(len(under), 3, under)   # two typed lines at most, then one near line
        self.assertTrue(under[0].startswith("  > contradicts rec:n2") and under[1].startswith("  > refines rec:n1"), under)   # by type: contradicts before refines
        self.assertTrue(under[2].startswith("  > ~ near rec:n5") and "(0.55)" in under[2], under)   # the best near edge, with its score
        self.assertNotIn("rec:n3", "\n".join(under))

    def test_a_question_mark_line_ranks_below_a_verified_one(self):
        self.edge("n6", "relates", G.provenance("job:typer", "model", job="typer"))
        self.edge("n1", "refines")
        under = self.under(self.search())
        self.assertEqual([ln.split()[1:3] for ln in under], [["refines", "rec:n1"], ["?", "relates"]], under)

    def test_cross_topic_edges_come_first(self):
        with self.engine.store._connect() as db:
            db.execute("INSERT INTO topics (id, project, name, ts) VALUES (1,'p','one','t'),(2,'p','two','t')")
            db.executemany("INSERT INTO topic_attach (record_id, topic_id, via, status, ts) VALUES (?,?,'sync','verified','t')", [("h", 1), ("n1", 1), ("n2", 2)])
        self.edge("n1", "contradicts")   # same topic, higher type rank than refines
        self.edge("n2", "refines")      # another topic: first
        under = self.under(self.search())
        self.assertEqual([ln.split()[2] for ln in under[:2]], ["rec:n2", "rec:n1"], under)

    def test_edges_with_a_replaced_end_are_hidden_but_supersedes_stays(self):
        self.edge("n1", "contradicts")
        self.put("n1b", "alpha budget notes revised", supersedes=["n1"])
        self.assertNotIn("rec:n1", "\n".join(self.under(self.search())))   # n1 is replaced: the edge to it is hidden
        self.edge("n1", "supersedes", src="n1b")
        self.edge("n1b", "refines")
        out = self.search()
        self.assertIn("rec:n1b", "\n".join(self.under(out)))

    def test_a_message_hit_shows_the_edges_of_its_record(self):
        import memrove_v3_chatlog as chatlog
        chatlog.append(self.state, [{"kind": "user", "text": "grumpyllama discussion of the router", "date": "2026-11-05T10:00:00+00:00"}])
        with self.engine.store._connect() as db:
            db.execute("UPDATE records SET payload=json_set(payload,'$.source_msg_id',0) WHERE id='h'")
        self.edge("n1", "refines")
        out = self.search("grumpyllama").splitlines()
        i = next(n for n, ln in enumerate(out) if ln.startswith("0|"))
        self.assertTrue(out[i + 1].startswith("  > refines rec:n1"), out)

    def test_the_answer_stays_within_the_old_length_and_the_top_hits_stay(self):
        for i in range(12):   # a long tail of weak hits
            self.put(f"t{i}", f"quokkaflux tail record {i} " + "filler words " * 12)
        for dst in ("n1", "n2", "n3", "n4"):
            self.edge(dst, "refines")
        cs.GRAPH_SHARE = 0.4
        with mock.patch.object(cs, "graph", lambda state, rows, room, history=False, *a: (rows, {})):
            plain = self.search("quokkaflux", top=14)
        full = self.search("quokkaflux", top=14)
        self.assertGreater(len(self.under(full)), 0)
        self.assertLessEqual(len(full), max(len(plain), cs.FULL_ANSWER))   # edge lines fill a short answer up to a full one, never past it
        first = lambda out: [ln.split("|")[0] for ln in out.splitlines() if "|" in ln and not ln.startswith("  >")][:3]
        self.assertEqual(first(full), first(plain))   # the top hits are never displaced
        with mock.patch.object(cs, "FULL_ANSWER", 0):   # an answer already full: edge lines only take what displaced tail hits free
            full = self.search("quokkaflux", top=14)
        self.assertLessEqual(len(full), len(plain))   # here the hits group into 2 lines, both protected: no tail to displace, so no edge line

    def test_cli_logs_the_shown_edge_lines_and_the_later_open(self):
        self.edge("n1", "refines")
        for i in range(6):   # the CLI runs with the real GRAPH_SHARE: the answer needs some length for the edge line to fit
            self.put(f"t{i}", f"quokkaflux tail record {i} " + "filler words " * 12)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "MEMROVE"))}
        env.update(HOME=str(self.state.parent), MEMROVE_SESSION="s-edge", MEMROVE_NO_LLM="1", MEMROVE_READER="local")
        run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts/memrove_v3.py"), "--vault", str(self.vault), "--state", str(self.state), *a], env=env, capture_output=True, text=True)
        out = run("search", "quokkaflux")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("> refines rec:n1", out.stdout)
        shown = self.sql("SELECT item_id, slot FROM exposure WHERE path='edge'")
        self.assertIn("h>n1:refines", [k for k, _ in shown])
        self.assertTrue(dict(shown)["h>n1:refines"].startswith("q:") and dict(shown)["h>n1:refines"].endswith("|rec:n1"), shown)
        self.assertEqual(run("show", "n1").returncode, 0)
        self.assertEqual(run("show", "n1").returncode, 0)   # a second open of the same edge in the session logs nothing new
        self.assertEqual(self.sql("SELECT item_id FROM exposure WHERE path='edge_open'"), [("h>n1:refines",)])


class Typer(Base):
    def test_off_by_default_and_the_queue_fills_on_save(self):
        self.put_all()
        self.assertEqual(self.sql("SELECT 1 FROM typer_queue"), [])   # off: nothing is queued
        calls = []
        with mock.patch.object(llm, "RUNNER", lambda *a, **k: calls.append(a) or ('{"pairs":[]}', 0.0, None)):
            res = typer.run(self.engine, self.vault, self.state)
        self.assertEqual((res["stopped"], res["asked"], calls), ("off", 0, []))
        self.typer_on()
        self.put("d1", TEXTS[1] + " again")   # a changed text is linked again, now with the typer on
        self.assertTrue(self.sql("SELECT src,dst FROM typer_queue WHERE state='queued'"))

    def test_switch_on_types_edges_never_retires_and_refuses_supersedes(self):
        self.typer_on()
        self.put_all()
        asked = {}

        def runner(system, payload, vault=None):
            asked.update(json.loads(payload))
            return json.dumps({"pairs": [{"n": 0, "type": "refines", "why": "narrows it"}, {"n": 1, "type": "supersedes", "why": "replaces"}, {"n": 2, "type": "none"}]}), 0.0, None
        before = self.sql("SELECT id, payload FROM records ORDER BY id")
        with mock.patch.object(llm, "RUNNER", runner), mock.patch.object(llm, "disabled", lambda *a, **k: False):
            res = typer.run(self.engine, self.vault, self.state, limit=3, budget={"left": 1, "calls": 0, "cost": 0.0})
        self.assertEqual((res["asked"], res["typed"]), (3, 1), res)
        self.assertEqual(len(asked["pairs"]), 3)
        self.assertEqual(self.sql("SELECT origin FROM graph_edges WHERE type='refines'"), [("typed",)])
        self.assertEqual(self.sql("SELECT 1 FROM graph_edges WHERE type='supersedes'"), [])
        self.assertEqual(self.sql("SELECT id, payload FROM records ORDER BY id"), before)   # edge-only: no record changed
        states = dict(self.sql("SELECT n, c FROM (SELECT state AS n, count(*) AS c FROM typer_queue GROUP BY state)"))
        self.assertEqual(states.get("left"), 1)   # `none`
        self.assertEqual(self.sql("SELECT tries FROM typer_queue WHERE state='queued' AND tries>0 LIMIT 1"), [(1,)])   # the refused answer counts as one try
        tries = self.sql("SELECT src, dst, tries FROM typer_queue ORDER BY 1, 2")
        with mock.patch.object(llm, "RUNNER", lambda *a, **k: (None, 0.0, "timeout")), mock.patch.object(llm, "disabled", lambda *a, **k: False):
            for _ in range(4):   # an outage is not an answer: tries stay, nothing leaves the queue
                typer.run(self.engine, self.vault, self.state, limit=3, budget={"left": 1, "calls": 0, "cost": 0.0})
        self.assertEqual(self.sql("SELECT src, dst, tries FROM typer_queue ORDER BY 1, 2"), tries)


class Liveness(Base):
    def test_hard_forget_takes_the_edges_and_queue_rows_with_it(self):
        self.put_all()
        with self.engine.store._connect() as db:
            G.drop_record(db, "d0")
        self.assertEqual(self.sql("SELECT 1 FROM graph_edges WHERE src='d0' OR dst='d0'"), [])
        self.assertEqual(self.sql("SELECT 1 FROM typer_queue WHERE src='d0' OR dst='d0'"), [])
        self.assertEqual(self.sql("SELECT 1 FROM near_done WHERE id='d0'"), [])

    def test_a_deleted_source_file_takes_its_edges(self):
        self.put_all()
        (self.vault / "notes/observed/decision/d0.md").unlink()
        self.engine.sync(full=True)
        self.assertEqual(self.sql("SELECT 1 FROM graph_edges WHERE src='d0' OR dst='d0'"), [])

    def test_a_replaced_record_closes_its_near_edges(self):
        self.put_all()
        self.put("d5", "Zebrafish queue ingestion pipeline v3", supersedes=["d0"])
        self.assertEqual(self.sql("SELECT 1 FROM graph_edges WHERE (src='d0' OR dst='d0') AND type='near' AND valid_to IS NULL"), [])


class Tx(Base):
    def tx(self, f):
        with self.engine.store._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            res = f(db)
            db.commit()
            return res

    def clock(self, at):
        """Freeze the graph clock at `at` (HH:MM today); returns the setter."""
        t = [at]
        patch = mock.patch.object(G, "now", lambda: f"2026-11-29T{t[0]}:00+00:00")
        patch.start()
        self.addCleanup(patch.stop)
        return lambda v: t.__setitem__(0, v)


class AuditFixes(Tx):
    """One test per finding of docs/state/2026-11-29-state-audit-living-graph-code.md (F1-F12); each failed on bd8379f."""

    def test_typer_apply_after_forget_writes_nothing(self):   # F1
        self.typer_on()
        self.put("b", TEXTS[0])
        self.put("a", TEXTS[0])
        with self.engine.store._connect() as db:
            batch = typer.queued(db, 8)
        self.assertTrue(batch)
        C.Core(self.vault, self.state).forget("a", "hard")   # while the model call runs
        self.tx(lambda db: typer.apply(db, batch, {"pairs": [{"n": 0, "type": "relates", "why": "both are about the zebrafish secret-token-xyz"}]}))
        self.assertEqual(self.sql("SELECT src,dst,type FROM graph_edges"), [])

    def test_a_missing_file_keeps_the_agents_edge(self):   # F2
        self.put_all()
        suspense.settle(self.engine, "d2", "d0", "rests_on", "builds on d0", "sessA")
        path = self.vault / "notes/observed/decision/d0.md"
        body = path.read_text()
        path.unlink()
        self.engine.sync(full=True)
        self.assertEqual(self.sql("SELECT origin, valid_to IS NOT NULL FROM graph_edges WHERE type='rests_on'"), [("agent", 1)])   # closed, not deleted
        self.assertEqual(self.sql("SELECT undone, after IS NOT NULL FROM edge_events WHERE kind='retype'"), [(0, 1)])
        path.write_text(body)
        self.engine.sync(full=True)
        self.assertEqual(suspense.settle(self.engine, "d2", "d0", "undo", None, "sessA"), "d2 d0 undo")   # the undo still works
        self.assertEqual(self.sql("SELECT 1 FROM graph_edges WHERE type='rests_on'"), [])

    def test_hard_forget_still_clears_events_and_history(self):   # F2 and F5: only a hard forget deletes
        self.put_all()
        suspense.settle(self.engine, "d2", "d0", "rests_on", "builds on d0", "sessA")
        C.Core(self.vault, self.state).forget("d0", "hard")
        self.assertEqual(self.sql("SELECT 1 FROM graph_edges WHERE type='rests_on'"), [])
        self.assertEqual(self.sql("SELECT prior, after, undone FROM edge_events WHERE src='d2' AND dst='d0'"), [(None, None, 1)])

    def test_budget_skipped_edit_is_linked_by_the_next_sync(self):   # F3
        self.put_all()
        orig = near.link_all
        with mock.patch.object(near, "link_all", lambda db, st, recs: orig(db, st, recs, budget_s=-1)):
            self.put("d3", TEXTS[3] + " and alarms on lag")
        self.assertEqual(self.sql("SELECT sha FROM near_done WHERE id='d3'"), [("",)])
        self.engine.sync(full=True)
        cur = {r[0]: near.sha_of(json.loads(r[1])) for r in self.sql("SELECT id, payload FROM records")}
        self.assertEqual({i: s for i, s in self.sql("SELECT id, sha FROM near_done")}, cur)

    def test_settle_over_an_owner_edge_is_refused_and_undo_leaves_it(self):   # F4
        self.put_all()
        self.tx(lambda db: G.add_edge(db, "d2", "d0", "rests_on", "owner said so", G.provenance("user", "user")))
        with self.assertRaises(ValueError):
            self.settle("d2", "d0", "rests_on", "agent why")
        with self.assertRaises(ValueError):
            self.settle("d2", "d0", "undo")
        self.assertEqual(self.sql("SELECT origin, why FROM graph_edges WHERE type='rests_on'"), [("owner", "owner said so")])

    def test_as_of_between_close_and_relink_stays_empty(self):   # F5
        self.put_all()
        at = self.clock("10:00")
        suspense.settle(self.engine, "d2", "d1", "rests_on", "builds on d1")
        t_link = self.sql("SELECT valid_from FROM graph_edges WHERE type='rests_on'")[0][0]
        self.tx(lambda db: G.close_edges(db, "d1", "2026-11-29T10:30:00+00:00"))
        core = C.Core(self.vault, self.state)
        gap = "2026-11-29T10:40:00+00:00"
        self.assertEqual(core.edges_as_of("d2", gap), [])
        at("10:50")
        suspense.settle(self.engine, "d2", "d1", "rests_on", "relinked later")   # an agent re-link reopens the edge from now on
        self.assertEqual(core.edges_as_of("d2", gap), [])
        self.assertEqual(core.edges_as_of("d2", t_link), [("d2", "d1", "rests_on")])   # and the closed interval is still there

    def test_as_of_keeps_a_link_that_was_undone(self):   # F5
        self.put_all()
        at = self.clock("11:00")
        suspense.settle(self.engine, "d2", "d1", "rests_on", "x")
        t = self.sql("SELECT valid_from FROM graph_edges WHERE type='rests_on'")[0][0]
        at("11:20")
        suspense.settle(self.engine, "d2", "d1", "undo")
        self.assertEqual(C.Core(self.vault, self.state).edges_as_of("d2", t), [("d2", "d1", "rests_on")])

    def test_undo_of_a_retype_requeues_the_pair(self):   # F6
        self.typer_on()
        self.put_all()
        src, dst = self.sql("SELECT src,dst FROM graph_edges WHERE type='near' ORDER BY src,dst")[0]
        self.settle(src, dst, "rests_on", "builds on it")
        self.assertEqual(self.sql("SELECT 1 FROM typer_queue WHERE src=? AND dst=?", src, dst), [])
        self.settle(src, dst, "undo")
        self.assertEqual(self.sql("SELECT state FROM typer_queue WHERE src=? AND dst=?", src, dst), [("queued",)])

    def test_a_record_saved_without_vectors_is_relinked_when_they_exist(self):   # F7
        with mock.patch.object(near, "MAX_EMBED", 0):
            self.put_all()
        self.assertEqual(self.near_edges(), [])
        self.engine.sync(full=True)
        self.assertTrue(self.near_edges("d2"))
        self.assertTrue(all(not sha.endswith(":d0") for (sha,) in self.sql("SELECT sha FROM near_done")))

    def test_inbound_and_cross_project_near_edges_leave_with_the_change(self):   # F8
        self.put("b", TEXTS[0])
        self.put("a", TEXTS[0])
        self.assertEqual(self.near_edges("a")[0][1], "b")
        self.put("b", "Paint the bike shed green and buy milk")
        self.assertEqual(self.near_edges(), [])
        self.put("b", TEXTS[0])
        self.assertTrue(self.near_edges())
        self.put("b", TEXTS[0], project="other")
        self.assertEqual(self.near_edges(), [])

    def test_undo_refuses_another_sessions_change(self):   # F9
        self.put_all()
        suspense.settle(self.engine, "d2", "d1", "rests_on", "session A's reason", "sessA")
        suspense.settle(self.engine, "d2", "d1", "rests_on", "session B's reason", "sessB")
        with self.assertRaises(ValueError):
            suspense.settle(self.engine, "d2", "d1", "undo", None, "sessA")
        self.assertEqual(self.sql("SELECT why FROM graph_edges WHERE type='rests_on'"), [("session B's reason",)])

    def test_near_failure_never_costs_the_save(self):   # F10
        self.put_all(2)
        with mock.patch.object(near.Linker, "__init__", side_effect=sqlite3.OperationalError("malformed JSON")), mock.patch("sys.stderr"):
            warnings = self.put("d9", TEXTS[2])
        self.assertTrue(self.sql("SELECT 1 FROM records WHERE id='d9'"))
        self.assertEqual((warnings["status"], [w["source"] for w in warnings["warnings"]]), ("degraded", ["near"]))
        self.assertEqual(self.sql("SELECT sha FROM near_done WHERE id='d9'"), [("",)])   # queued: the next sync links it
        self.engine.sync(full=True)
        self.assertTrue(self.near_edges("d9"))

    def test_a_second_process_migrating_first_is_not_an_error(self):   # F11
        with self.engine.store._connect() as db:
            G.ensure(db)

            class Stale:   # the PRAGMA a process read before the other one altered the table
                def execute(self, sql, *a):
                    return [] if sql.startswith("PRAGMA table_info") else db.execute(sql, *a)
            G.migrate(Stale())

    def test_two_opens_of_one_edge_target_in_one_session_log_one_row(self):   # F12
        self.put_all()
        S = ex.key("sess-race")
        ex.log(str(self.state), "edge", ["d2>d1:rests_on"], "q:1|rec:d1", S)
        ts = [threading.Thread(target=ex.log_edge_open, args=(str(self.state), "rec:d1", S)) for _ in range(2)]   # BEGIN IMMEDIATE: the two opens serialise, the second reads the first's row
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(self.sql("SELECT count(*) FROM exposure WHERE path='edge_open'"), [(1,)])


class WriteUpEdges(Base):
    def add_doc(self, did, project, path, title, decision):
        import memrove_v3_docs as D
        with self.engine.store._connect() as db:
            db.execute(D.SCHEMA)
            db.execute("INSERT OR REPLACE INTO docs VALUES (?,?,?,?,?,?,?,?,?,?)", (did, project, path, 0, 0, "note", title, decision, "", json.dumps({"fm": {"decision": decision}})))

    def test_save_links_its_write_up_and_search_shows_it(self):
        self.add_doc("doc:p/docs/state/zebra.md", "p", "docs/state/zebra.md", "Zebrafish queue ingestion pipeline", "Use the zebrafish queue for the ingestion pipeline with retries")
        self.add_doc("doc:q/docs/state/shed.md", "q", "docs/state/shed.md", "Zebrafish queue ingestion pipeline", "Use the zebrafish queue for the ingestion pipeline with retries")   # another project, not research: never linked
        self.add_doc("doc:q/docs/research/bikes.md", "q", "docs/research/bikes.md", "Bike shed paint", "Paint the bike shed green or red")
        self.put_all()
        self.put("d4", TEXTS[4])
        docs = self.sql("SELECT src,dst FROM graph_edges WHERE type='near' AND dst LIKE 'doc:%' ORDER BY src")
        self.assertIn(("d0", "doc:p/docs/state/zebra.md"), docs)
        self.assertNotIn("doc:q/docs/state/shed.md", {d for _, d in docs})
        self.assertIn(("d4", "doc:q/docs/research/bikes.md"), docs)   # docs/research of any project
        self.assertLessEqual(max(sum(1 for s, _ in docs if s == x) for x in {s for s, _ in docs}), 1)
        self.assertEqual(self.sql("SELECT count(*) FROM typer_queue WHERE dst LIKE 'doc:%'"), [(0,)])
        with self.engine.store._connect() as db:
            self.assertTrue(all(not i.startswith("doc:") for i, _ in near.of(db, "d0")))
        import memrove_v3_neighbours as nb
        lines = nb.neighbours(str(self.state), ["rec:d0"])
        self.assertTrue(any(x.startswith("  > ~ write-up docs/state/zebra.md") for x in lines.get("rec:d0", [])), lines)
        with self.engine.store._connect() as db:
            db.execute("DELETE FROM docs WHERE id='doc:p/docs/state/zebra.md'")   # the file left the index: the line goes
        self.assertFalse(any("write-up" in x for x in nb.neighbours(str(self.state), ["rec:d0"]).get("rec:d0", [])))


class Unlink(WriteUpEdges):
    def test_unlink_removes_a_typed_link_and_undo_brings_it_back(self):
        self.put_all()
        self.settle("d2", "d1", "rests_on", "builds on it")
        self.settle("d2", "d1", "unlink")
        self.assertEqual(self.sql("SELECT type FROM graph_edges WHERE src='d2' AND dst='d1'"), [])
        self.settle("d2", "d1", "undo")
        self.assertEqual(self.sql("SELECT type, origin FROM graph_edges WHERE src='d2' AND dst='d1'"), [("rests_on", "agent")])

    def test_unlink_a_write_up_by_its_path_and_refuse_an_owner_link(self):
        self.add_doc("doc:p/docs/state/zebra.md", "p", "docs/state/zebra.md", "Zebrafish queue ingestion pipeline", "Use the zebrafish queue for the ingestion pipeline with retries")
        self.put_all()
        root = self.state.parent / "p"
        (root / "docs/state").mkdir(parents=True)
        (root / "docs/state/zebra.md").write_text("# zebra\n")
        with mock.patch.object(docsearch, "repos", return_value=[root]):
            self.settle("d0", str(root / "docs/state/zebra.md"), "unlink")
        self.assertEqual(self.sql("SELECT 1 FROM graph_edges WHERE src='d0' AND dst LIKE 'doc:%'"), [])
        with self.engine.store._connect() as db:
            G.add_edge(db, "d3", "d1", "rests_on", "the owner said so", G.provenance("owner", "user"))
        with self.assertRaises(ValueError):
            self.settle("d3", "d1", "unlink")


if __name__ == "__main__":
    unittest.main()
