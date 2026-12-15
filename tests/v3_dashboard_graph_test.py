#!/usr/bin/env python3
"""Dashboard graph view: GET /api/graph returns live record nodes and typed edges; near edges only on request; closed edges and deleted records left out; the page has a Graph tab."""
import contextlib
import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_dashboard_test as base  # noqa: E402  (a module import: the base class is not collected twice)


class Graph(base.Dashboard):
    def edges(self):
        with contextlib.closing(sqlite3.connect(self.state / "memory.sqlite3")) as db:
            db.execute("CREATE TABLE IF NOT EXISTS graph_edges(src TEXT NOT NULL, dst TEXT NOT NULL, type TEXT NOT NULL, why TEXT NOT NULL, prov TEXT NOT NULL, ts TEXT NOT NULL, PRIMARY KEY(src,dst,type))")
            cols = {r[1] for r in db.execute("PRAGMA table_info(graph_edges)")}
            for c in ("valid_from", "valid_to", "recorded_at", "status", "origin", "score", "typed_as"):
                if c not in cols:
                    db.execute(f"ALTER TABLE graph_edges ADD COLUMN {c}")
            ts = "2026-12-14T10:00:00+00:00"
            for src, dst, typ, vt, origin in ((self.b, self.a, "rests_on", None, "agent"), (self.a, self.b, "near", None, "auto"), (self.b, self.a, "refines", "2026-12-14T11:00:00+00:00", "agent"),
                                              (self.a, self.b, "relates", None, "model"), (self.a, "concept:zebrafish", "part_of", None, "model"), (self.b, "concept:zebrafish", "part_of", None, "model")):
                db.execute("INSERT OR REPLACE INTO graph_edges(src,dst,type,why,prov,ts,valid_from,valid_to,recorded_at,status,origin) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (src, dst, typ, "w", "{}", ts, ts, vt, ts, "verified", origin))
            db.commit()

    def test_graph_returns_typed_edges_and_hides_near_by_default(self):
        self.edges()
        code, g = self.call("GET", "/api/graph")
        self.assertEqual(code, 200)
        ids = {n["id"] for n in g["nodes"]}
        self.assertTrue({self.a, self.b} <= ids)
        self.assertTrue(all("kind" in n and "label" in n for n in g["nodes"]))
        types = {(e["src"], e["dst"], e["type"]) for e in g["edges"]}
        self.assertIn((self.b, self.a, "rests_on"), types)
        self.assertNotIn((self.a, self.b, "near"), types)
        self.assertNotIn((self.b, self.a, "refines"), types)   # a closed edge (valid_to set) is not drawn
        self.assertTrue(all(e["src"] in ids and e["dst"] in ids for e in g["edges"]))   # no dangling edge

    def test_near_edges_come_only_when_asked(self):
        self.edges()
        code, g = self.call("GET", "/api/graph?near=1")
        self.assertEqual(code, 200)
        self.assertIn((self.a, self.b, "near"), {(e["src"], e["dst"], e["type"]) for e in g["edges"]})

    def test_a_deleted_record_leaves_the_graph(self):
        self.edges()
        code, _ = self.call("POST", "/api/record/delete", {"id": self.a, "mode": "tombstone", "why": "graph test"})
        self.assertEqual(code, 200)
        code, g = self.call("GET", "/api/graph")
        self.assertNotIn(self.a, {n["id"] for n in g["nodes"]})
        self.assertFalse([e for e in g["edges"] if self.a in (e["src"], e["dst"])])

    def test_concepts_are_hub_nodes_and_edges_carry_their_writer(self):
        self.edges()
        code, g = self.call("GET", "/api/graph")
        self.assertEqual(code, 200)
        hub = [n for n in g["nodes"] if n["id"] == "concept:zebrafish"]
        self.assertEqual(len(hub), 1, "a concept that live records are part_of is a node")
        self.assertEqual(hub[0]["kind"], "concept")
        self.assertIn("zebrafish", hub[0]["label"])
        by = {(e["src"], e["dst"], e["type"]): e for e in g["edges"]}
        self.assertEqual(by[(self.a, "concept:zebrafish", "part_of")]["origin"], "model")
        self.assertEqual(by[(self.b, self.a, "rests_on")]["origin"], "agent")

    def test_model_relates_edges_can_be_left_out(self):
        self.edges()
        _, g = self.call("GET", "/api/graph?relates=0")
        types = {e["type"] for e in g["edges"]}
        self.assertNotIn("relates", types)
        self.assertIn("rests_on", types)
        _, g = self.call("GET", "/api/graph")
        self.assertIn("relates", {e["type"] for e in g["edges"]})

    def test_isolated_records_are_left_out_unless_asked(self):
        self.edges()
        lone, _ = self.save("A lone record about tide tables that nothing links to, kept only for this graph test.", "--rests-on", "none")
        _, g = self.call("GET", "/api/graph")
        self.assertNotIn(lone, {n["id"] for n in g["nodes"]})
        _, g = self.call("GET", "/api/graph?isolated=1")
        self.assertIn(lone, {n["id"] for n in g["nodes"]})

    def test_graph_needs_the_token(self):
        code, _ = self.call("GET", "/api/graph", token=False)
        self.assertEqual(code, 403)

    def test_the_page_has_a_graph_tab_and_loads_nothing_from_outside(self):
        code, html = self.call("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn("'Graph'", html)
        self.assertIn("/api/graph", html)
        for bad in ("http://", "https://", "<script src", "@import"):
            self.assertNotIn(bad, html.replace("http://127.0.0.1", ""))


if __name__ == "__main__":
    unittest.main()
