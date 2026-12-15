#!/usr/bin/env python3
"""Hypothesis stateful check of the record lifecycle and graph closure on the real code (docs/state/2026-12-13-state-audit-lifecycle.md). Invariants: I1 no open edge on a dead record
after a sync, I2 a record servable again has the edges its close listed, I3 the supersedes edge follows the records' lists (replaces, sync, undo, sync broke it), I4 a status or
valid_to change moves the revision, I5 a second sync changes nothing, I6 a record closed by a replacer has its edge. Skipped when hypothesis is not importable.
Run: uv run --offline --with hypothesis python3 tests/v3_lifecycle_machine_test.py   (MAX_EXAMPLES=200 STEPS=20 for the audit's depth; default 60)
Mutation run (each break must fail its invariant): scripts/lifecycle_mutations.sh"""
import json
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

warnings.simplefilter("ignore")
REPO = Path(os.environ.get("MEMROVE_REPO") or Path(__file__).resolve().parents[1])   # MEMROVE_REPO: a mutated copy (the mutation run)
sys.path.insert(0, str(REPO / "template/.claude/scripts"))
sys.dont_write_bytecode = True
os.environ["MEMROVE_NO_LLM"] = "1"
os.environ["MEMROVE_MODELD_SOCK"] = "/nonexistent/modeld.sock"
import memrove_core as core  # noqa: E402
import memrove_v3_graph as graph  # noqa: E402
import memrove_v3_suspense as suspense  # noqa: E402
from memrove_v3_kinds import NON_SERVABLE  # noqa: E402
from memrove_v3_projections import update_record  # noqa: E402
try:
    import hypothesis  # noqa: F401
except ImportError:
    hypothesis = None
import unittest  # noqa: E402

AGENT = graph.provenance("agent:test", "agent")
N = int(os.environ.get("N_RECORDS", 3))
ENABLED = set(os.environ.get("INVARIANTS", "I1 I2 I3 I4 I5 I6").split())


def build():
    from hypothesis import HealthCheck, settings, strategies as st
    from hypothesis.stateful import RuleBasedStateMachine, invariant, rule, precondition

    idx = st.integers(0, N - 1)

    class Lifecycle(RuleBasedStateMachine):
        def __init__(self):
            super().__init__()
            self.tmp = tempfile.mkdtemp(prefix="lcm-")
            (Path(self.tmp) / "v").mkdir(exist_ok=True)
            self.c = core.Core(Path(self.tmp) / "v", Path(self.tmp) / "s")
            self.ids = [self.c.ingest({"kind": "decision", "text": f"decision number {i} about the {w} pipeline", "why": "w", "project": "p", "valid_from": f"2026-01-0{i + 1}"})[0]["id"]
                        for i, w in enumerate(["alpha", "bravo", "charlie", "delta"][:N])]
            self.seen = {}   # id -> (status, valid_to, revision) at the last look
            self.settled = False
            self.log = []

        def teardown(self):
            shutil.rmtree(self.tmp, ignore_errors=True)

        def payload(self, rid):
            with self.c.store._connect() as db:
                return json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])

        def note(self, s):
            self.log.append(s)
            self.settled = False
            self._look()

        def _look(self):   # I4: a change of status or validity moves the revision
            for i in self.ids:
                p = self.payload(i)
                cur = (p.get("status"), p.get("valid_to"), p["revision"])
                old = self.seen.get(i)
                if "I4" in ENABLED and old and old[:2] != cur[:2]:
                    assert cur[2] > old[2], f"I4: {i} status/valid_to {old[:2]} -> {cur[:2]} with revision {old[2]} -> {cur[2]} after {self.log}"
                self.seen[i] = cur

        @rule(i=idx, s=st.sampled_from(["retired", "rejected", "dropped_llm", "source_missing"]))
        def kill(self, i, s):
            update_record(self.c.sync, self.ids[i], {"status": s}); self.note(f"kill {i} {s}")

        @rule(i=idx)
        def restore(self, i):
            update_record(self.c.sync, self.ids[i], {"status": "active", "pinned": True}); self.note(f"restore {i}")

        @rule(i=idx, d=st.sampled_from(["2026-03-01", "2026-04-01"]))
        def close(self, i, d):
            self.c._patch(self.ids[i], "close", valid_to=d); self.note(f"close {i} {d}")

        @rule(i=idx)
        def reopen_validity(self, i):
            update_record(self.c.sync, self.ids[i], {"valid_to": None, "invalid_recorded_at": None, "status": "active"}); self.note(f"clear valid_to {i}")

        @rule(i=idx, j=idx)
        def link(self, i, j):
            if i != j:
                with self.c.store._connect() as db:
                    graph.add_edge(db, self.ids[i], self.ids[j], "rests_on", "w", AGENT)
                self.note(f"link {i}->{j}")

        @rule(i=idx, j=idx, mode=st.sampled_from(["replaces", "undo"]))
        def settle(self, i, j, mode):
            if i != j:
                try:
                    suspense.settle(self.c.sync, self.ids[i], self.ids[j], mode)
                except ValueError:
                    return
                self.note(f"settle {mode} {i} {j}")

        @rule(i=idx, j=idx)
        def unrelated(self, i, j):
            if i != j:
                suspense.settle(self.c.sync, self.ids[i], self.ids[j], "unrelated")
                self.note(f"unrelated {i} {j}")

        @rule()
        def sync(self):
            self.c.sync.sync()
            with self.c.store._connect() as db:
                graph.ensure(db)
                graph.close_orphan_edges(db)
            self.log.append("sync")
            self._look()
            self.settled = True

        def edges(self, db):
            return db.execute("SELECT src,dst,type,valid_from,valid_to,origin FROM graph_edges ORDER BY 1,2,3").fetchall()

        @precondition(lambda self: self.settled and "I5" in ENABLED)
        @invariant()
        def i5_a_second_sync_changes_nothing(self):
            with self.c.store._connect() as db:
                before = (self.edges(db), db.execute("SELECT count(*) FROM record_closes").fetchone(), db.execute("SELECT count(*) FROM edge_events").fetchone())
            self.c.sync.sync()
            with self.c.store._connect() as db:
                graph.close_orphan_edges(db)
                after = (self.edges(db), db.execute("SELECT count(*) FROM record_closes").fetchone(), db.execute("SELECT count(*) FROM edge_events").fetchone())
            assert before == after, f"I5: a second sync changed the graph after {self.log}"

        @precondition(lambda self: self.settled and "I1" in ENABLED)
        @invariant()
        def i1_no_open_edge_on_a_dead_record(self):
            with self.c.store._connect() as db:
                for rid, e in ((i, db.execute("SELECT src,dst,type FROM graph_edges WHERE (src=? OR dst=?) AND valid_to IS NULL AND type!='supersedes'", (i, i)).fetchall()) for i in self.ids):
                    p = self.payload(rid)
                    dead = p.get("valid_to") or p.get("status") in NON_SERVABLE
                    assert not (dead and e), f"I1: {rid} is dead ({p.get('status')}, {p.get('valid_to')}) and keeps open edges {e} after {self.log}"

        @precondition(lambda self: self.settled and "I2" in ENABLED)
        @invariant()
        def i2_a_restored_record_has_the_edges_its_close_listed(self):
            with self.c.store._connect() as db:
                live = lambda x: (lambda p: not p.get("valid_to") and p.get("status") not in NON_SERVABLE)(self.payload(x)) if x in self.ids else True
                for rid, at, edges in db.execute("SELECT rid, at, edges FROM record_closes").fetchall():
                    if not live(rid):
                        continue
                    for s, d, t in json.loads(edges):
                        other = d if s == rid else s
                        row = db.execute("SELECT valid_to FROM graph_edges WHERE src=? AND dst=? AND type=?", (s, d, t)).fetchone()
                        assert not (live(other) and row and row[0] is not None), f"I2: {rid} is servable again, {s}->{d} ({t}) listed in its close at {at} stays closed ({row[0]}) after {self.log}"

        @precondition(lambda self: self.settled and "I3" in ENABLED)
        @invariant()
        def i3_the_supersedes_edge_follows_the_records_lists(self):
            want = set()
            for i in self.ids:
                p = self.payload(i)
                for o in graph.as_list(p.get("supersedes")):
                    want.add((i, o))
                for n in graph.as_list(p.get("superseded_by")):
                    want.add((n, i))
            with self.c.store._connect() as db:
                have = {(s, d) for s, d in db.execute("SELECT src,dst FROM graph_edges WHERE type='supersedes' AND valid_to IS NULL AND origin='auto'")}
            assert have <= want, f"I3: open supersedes edges {sorted(have - want)} that no record lists after {self.log}"


        @precondition(lambda self: self.settled and "I6" in ENABLED)
        @invariant()
        def i6_a_closed_by_supersede_record_has_its_supersedes_edge(self):
            with self.c.store._connect() as db:
                for n in self.ids:
                    for o in graph.as_list(self.payload(n).get("supersedes")):
                        po = self.payload(o)
                        pn = self.payload(n)   # a replacer that is itself dead (retired, rejected ...) gets no edge: suspense.card_line reports that pair, so it is left out here
                        if po.get("superseded_by") and n in graph.as_list(po.get("superseded_by")) and po.get("valid_to") and pn.get("status") not in NON_SERVABLE and not pn.get("valid_to"):
                            row = db.execute("SELECT valid_to FROM graph_edges WHERE src=? AND dst=? AND type='supersedes'", (n, o)).fetchone()
                            assert row and row[0] is None, f"I6: {o} was closed as superseded by {n} but the graph has no open supersedes edge ({row}) after {self.log}"


    Lifecycle.TestCase.settings = settings(max_examples=int(os.environ.get("MAX_EXAMPLES", 60)), stateful_step_count=int(os.environ.get("STEPS", 20)), deadline=None, database=None,
                                           suppress_health_check=list(HealthCheck))
    return Lifecycle.TestCase


@unittest.skipUnless(hypothesis, "hypothesis is not installed (uv run --offline --with hypothesis python3 tests/v3_lifecycle_machine_test.py)")
class TestLifecycle(unittest.TestCase):
    def test_machine(self):
        res = unittest.TextTestRunner(verbosity=0, stream=sys.stderr).run(unittest.defaultTestLoader.loadTestsFromTestCase(build()))
        self.assertTrue(res.wasSuccessful())


if __name__ == "__main__":
    unittest.main()
