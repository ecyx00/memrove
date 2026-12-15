#!/usr/bin/env python3
"""Inference (phase 3): `infer` refusals and its one transaction, `reason` (premises not opened, abstain), G1 as a scan invariant, the label and the cap on every read path, and the
phase 2 events (premise close, text change, failing check, reassess) on kind inference. CLI tests run the real command on a temporary store. No model."""
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.path.insert(0, str(ROOT / "tests"))
sys.dont_write_bytecode = True
from v3_revise_test import Cli  # noqa: E402
import memrove_v3_graph as G  # noqa: E402
import memrove_v3_infer as infer  # noqa: E402
import memrove_v3_revise as revise  # noqa: E402

A = "Use zebrafish queue for ingestion pipeline"
B = "Cache the zebrafish ingestion results for one hour"
C = "Warm the quokkafoo cache before the nightly zebrafish run"
CLAIM = "Zebrafish ingestion stays cheap because one queue feeds one cached result"
WHY = "the single queue plus the cache means no second read"


class Base(Cli):
    def prem(self, text, *a, session="s1"):
        return self.save(text, "--rests-on", "none", *a, session=session)[0]

    def sha(self, rid):
        return revise.sha_of(self.payload(rid))

    def ref(self, *rids):
        return ",".join(f"{r}@{self.sha(r)}" for r in rids)

    def infer(self, claim, *rids, why=WHY, ok=True, session="s1"):
        p = self.cli("infer", claim, "--from", self.ref(*rids), "--why", why, ok=ok, session=session)
        return p.stdout.strip(), p

    def three(self):
        return self.prem(A), self.prem(B), self.prem(C)

    def edges(self, rid):
        return self.sql("SELECT dst, origin FROM graph_edges WHERE src=? AND type='rests_on' AND valid_to IS NULL ORDER BY dst", rid)


class InferSave(Base):
    def test_saves_the_claim_with_bundle_edges_and_basis(self):
        a, b, _ = self.three()
        i, _ = self.infer(CLAIM, a, b)
        r = self.payload(i)
        self.assertEqual((r["kind"], r["text"], r["why"], r["bundle"], r["derived_from"]), ("inference", CLAIM, WHY, self.ref(a, b).split(","), [a, b]))
        self.assertTrue({"claim", "rule"}.isdisjoint(r))                                       # B2: text and why, no claim or rule keys
        self.assertEqual(self.edges(i), sorted([(a, "agent"), (b, "agent")]))                  # origins the walk follows (B1/B5)
        self.assertTrue({o for _, o in self.edges(i)} <= set(revise.ORIGINS))
        self.assertEqual(self.sql("SELECT root, sha FROM review_basis WHERE rid=? ORDER BY root", i), sorted([(a, self.sha(a)), (b, self.sha(b))]))
        self.assertTrue((self.vault / "notes/observed/inference" / (i.removeprefix("obs-") + ".md")).is_file())
        self.cli("sync")                                                                        # a sync indexes the same file and keeps the stored bundle
        self.assertEqual(self.payload(i)["bundle"], r["bundle"])
        j, p = self.infer(CLAIM, a, b)                                                          # the same claim from the same premises is idempotent
        self.assertEqual(j, i)
        self.assertIn("(exists)", p.stderr)

    def test_refusals_each_save_nothing(self):
        a, b, c = self.three()
        refused = lambda *args: self.cli("infer", CLAIM, *args, "--why", WHY, ok=False)
        self.assertNotEqual(refused("--from", self.ref(a)).returncode, 0)                       # one premise is a restatement
        self.assertIn("at least 2", refused("--from", self.ref(a)).stderr)
        self.assertIn("id@sha", refused("--from", f"{a},{b}").stderr)                           # no sha: the agent did not read it
        self.assertIn("twice", refused("--from", self.ref(a, a)).stderr)
        i, _ = self.infer(CLAIM, a, b)
        self.assertIn("is an inference", refused("--from", self.ref(i, c)).stderr)             # B13: no chains
        self.payload_set(a, text=A + " with the dead-letter queue")
        self.assertIn("changed since you read it", refused("--from", f"{a}@{revise.sha_of({'text': A})},{b}@{self.sha(b)}").stderr)   # B8: a stale sha
        self.sql("UPDATE records SET payload=json_patch(payload, ?) WHERE id=?", json.dumps({"status": "rejected"}), c)
        self.assertIn("not live", refused("--from", self.ref(b, c)).stderr)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE json_extract(payload,'$.kind')='inference'"), [(1,)])   # only the first one was saved

    def test_cross_project_premises_are_refused_and_project_less_ones_follow_the_project(self):
        a = self.prem(A, "--project", "alpha")
        b = self.prem(B, "--project", "beta")
        c = self.prem(C, "--project", "alpha")
        p = self.cli("infer", CLAIM, "--from", self.ref(a, b), "--why", WHY, ok=False)
        self.assertIn("2 projects", p.stderr)
        i, _ = self.infer(CLAIM, a, c)
        self.assertEqual(self.payload(i)["project"], "alpha")
        from memrove_v3_kinds import effective_scope
        self.assertEqual(effective_scope(self.payload(i)), "project:alpha")                     # B9: scope project, not user

    def test_a_closed_collision_is_refused_with_its_id(self):
        a, b, _ = self.three()
        i, _ = self.infer(CLAIM, a, b)
        from memrove_v3_projections import update_record
        update_record(self.engine(), i, {"status": "retired"})
        p = self.cli("infer", CLAIM, "--from", self.ref(a, b), "--why", WHY, ok=False)          # B6
        self.assertIn(i, p.stderr)
        self.assertIn("closed", p.stderr)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE json_extract(payload,'$.kind')='inference'"), [(1,)])

    def test_the_same_claim_from_other_premises_is_another_inference(self):
        a, b, c = self.three()
        self.assertNotEqual(self.infer(CLAIM, a, b)[0], self.infer(CLAIM, a, c)[0])

    def test_a_reader_may_not_use_a_premise_it_cannot_see(self):
        a, b, _ = self.three()
        with self.assertRaisesRegex(ValueError, "not visible"):
            infer.infer(self.engine(), CLAIM, self.ref(a, b).split(","), WHY, "s1", "claude-code", ok=lambda rid: rid != a)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE json_extract(payload,'$.kind')='inference'"), [(0,)])

    def test_one_transaction_a_failure_after_the_record_write_leaves_nothing(self):
        a, b, _ = self.three()
        for patched in ("on_link", "type_edge"):
            target = revise if patched == "on_link" else G
            with mock.patch.object(target, patched, side_effect=RuntimeError("injected")):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    infer.infer(self.engine(), CLAIM, self.ref(a, b).split(","), WHY, "s1", "claude-code")
            for table, where in (("records", "json_extract(payload,'$.kind')='inference'"), ("events", "record LIKE '%\"kind\":\"inference\"%'"), ("graph_edges", "type='rests_on'"),
                                 ("review_basis", "1"), ("markdown_sources", "source LIKE 'notes/observed/inference/%'")):
                self.assertEqual(self.sql(f"SELECT count(*) FROM {table} WHERE {where}"), [(0,)], (patched, table))
            self.assertEqual(list((self.vault / "notes/observed").glob("inference/*")), [])    # the file is gone too: a sync would index a claim without its links
        i, _ = self.infer(CLAIM, a, b)                                                          # and the save works once the failure is gone
        self.assertEqual(len(self.edges(i)), 2)

    def test_the_premise_links_of_an_inference_are_not_removed_or_retyped(self):             # B5
        a, b, _ = self.three()
        i, _ = self.infer(CLAIM, a, b)
        for mode in ("--unlink", "--unrelated", "--undo"):
            p = self.cli("settle", i, a, mode, ok=False)
            self.assertIn("premise of the inference", p.stderr, mode)
        p = self.cli("settle", i, a, "--refines", "--why-link", "retype", ok=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(len(self.edges(i)), 2)

    def test_hard_forget_of_a_premise_removes_the_inference(self):                           # B3, the inference part
        a, b, _ = self.three()
        i, _ = self.infer(CLAIM, a, b)
        from memrove_core import Core
        Core(self.vault, self.state).forget(a, "hard")
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE id=?", i), [(0,)])
        self.assertEqual(self.sql("SELECT count(*) FROM graph_edges WHERE src=? OR dst=?", i, i), [(0,)])
        self.assertFalse(list((self.vault / "notes/observed").glob("inference/*")))


class Reason(Base):
    def setUp(self):
        super().setUp()
        self.a = self.prem(A)
        self.b = self.save(B, "--rests-on", self.a, "--why-link", "caches the queue results")[0]
        self.c = self.save(C, "--rests-on", self.b, "--why-link", "warms that cache")[0]

    def reason(self, q, session="s2"):
        return self.cli("reason", q, session=session).stdout

    def test_a_record_id_returns_what_it_rests_on_and_what_rests_on_it_with_shas_and_reasons(self):
        out = self.reason(self.b)
        self.assertIn(f"{self.a}@{self.sha(self.a)} decision", out)
        self.assertIn("picked: it rests on this", out)
        self.assertIn(f"{self.c}@{self.sha(self.c)} decision", out)
        self.assertIn("picked: rests on it", out)
        self.assertIn(f"{self.b}@", out)                                                        # the named record is listed too (the agent may not have opened it)
        self.assertLessEqual(len(out), infer.CAP_CHARS + 600)

    def test_a_question_finds_records_by_words_then_walks_from_them(self):
        out = self.reason("quokkafoo cache nightly run")
        self.assertIn(f"{self.c}@", out)
        self.assertIn("picked: matches the question", out)
        self.assertIn(f"{self.b}@", out)                                                        # C rests on B

    def test_a_question_seeds_and_picks_only_the_current_project_and_project_less(self):   # infer refuses premises from two projects
        proj = self.payload(self.c)["project"]
        self.payload_set(self.b, project="elsewhere")
        out = self.cli("reason", "quokkafoo cache nightly run", "--project", proj, session="s2").stdout
        self.assertNotIn(self.b, out)   # B matches the words and C rests on it, but it is another project's
        self.assertIn(self.b, self.cli("reason", "quokkafoo cache nightly run", "--project", "elsewhere", session="s2").stdout + self.reason(self.b))   # its own project, or named

    def test_it_never_lists_a_record_the_session_opened(self):
        self.cli("show", self.a, session="s2")
        self.cli("zoom", "1", session="s2", ok=False)                                           # a chat message number opens no record
        out = self.reason(self.b)
        self.assertNotIn(self.a, out)
        self.assertIn(self.c, out)
        self.assertIn(self.a, self.reason(self.b, session="s3"))                                # another session never opened it
        self.cli("show", self.c, session="s2")
        out = self.reason(self.b)
        self.assertIn("abstain", out)                                                           # the abstain case: nothing unopened qualifies
        self.assertNotIn(self.a, out.split("abstain", 1)[1].split("Nothing")[0].replace(self.b, ""))
        self.assertNotIn("@", out)

    def test_it_abstains_on_a_record_with_no_neighbours_and_on_no_match(self):
        lone = self.prem("A lonely decision about gardening tomatoes")
        self.assertIn("abstain", self.reason(lone))
        self.assertIn("abstain", self.reason("xylophone unrelated wording entirely"))

    def test_the_size_cap_holds(self):
        for n in range(14):
            self.save(f"Zebrafish ingestion detail number {n} " + "word " * 60, "--rests-on", self.a, "--why-link", f"detail {n}")
        out = self.reason(self.a)
        body = out.split("\n", 1)[1]
        self.assertLessEqual(len(body), infer.CAP_CHARS + 400)
        self.assertGreater(body.count("picked:"), 1)

    def test_a_restricted_reader_gets_only_records_it_may_see(self):
        out = infer.reason(self.state, self.b, "s9", ok=lambda rid: rid != self.a)
        self.assertNotIn(self.a, out)
        self.assertIn(self.c, out)


class G1(Base):
    def test_every_served_inference_is_maintained_or_under_review(self):
        a, b, c = self.three()
        i, _ = self.infer(CLAIM, a, b)
        j, _ = self.infer(CLAIM + " again", b, c)
        with sqlite3.connect(self.state / "memory.sqlite3") as db:
            self.assertEqual(infer.violations(db), [])
            self.save("Use the plain queue for ingestion", "--replaces", a)                    # premise closes: the walk opens a row in the same transaction
            self.assertEqual(infer.violations(db), [])
            self.cli("settle", i, a, "--keep", "--why-link", "still holds")                     # kept: the premise stays dead, the row is kept
            self.assertEqual(infer.violations(db), [])
            from memrove_v3_projections import update_record
            update_record(self.engine(), c, {"text": C + " twice"})                             # premise text changes
            self.assertEqual(infer.violations(db), [])

    def test_the_scan_catches_what_g1_forbids(self):
        a, b, _ = self.three()
        i, _ = self.infer(CLAIM, a, b)
        with sqlite3.connect(self.state / "memory.sqlite3") as db:
            db.execute("UPDATE graph_edges SET valid_to='2026-01-01' WHERE src=? AND dst=?", (i, a))   # a bundle premise without its edge
            self.assertEqual([v[2] for v in infer.violations(db)], ["no open rests_on edge of an allowed origin"])
            db.execute("UPDATE graph_edges SET valid_to=NULL WHERE src=? AND dst=?", (i, a))
            db.execute("UPDATE records SET payload=json_patch(payload, ?) WHERE id=?", (json.dumps({"text": "changed behind the walk's back"}), b))   # a text edit no row saw
            self.assertEqual([v[1] for v in infer.violations(db)], [b])


class Relink(Base):
    """State audit D1-D3: an inference indexed by sync (a killed infer's note, a store rebuilt from the vault) gets its links back; re-saving over an open review says so."""

    def viol(self):
        with sqlite3.connect(self.state / "memory.sqlite3") as db:
            return infer.violations(db)

    def killed_infer(self, a, b):
        """`infer` killed after the note file is written and before the commit (queue_new -> os._exit): the file stays, the transaction rolls back."""
        code = (f"import sys, os, runpy\nsys.path.insert(0, {str(ROOT / 'template/.claude/scripts')!r})\nimport memrove_v3_topics as t\nt.queue_new = lambda *a, **k: os._exit(9)\n"
                f"sys.argv = [{str(ROOT / 'scripts/memrove_v3.py')!r}, '--vault', {str(self.vault)!r}, '--state', {str(self.state)!r}, 'infer', {CLAIM!r}, '--from', {self.ref(a, b)!r}, '--why', {WHY!r}]\n"
                f"runpy.run_path({str(ROOT / 'scripts/memrove_v3.py')!r}, run_name='__main__')\n")
        p = subprocess.run([sys.executable, "-c", code], env={**self.env, "CLAUDE_CODE_SESSION_ID": "s1"}, capture_output=True, text=True)
        self.assertEqual(p.returncode, 9, p.stderr)
        self.assertEqual(len(list((self.vault / "notes/observed/inference").glob("*.md"))), 1)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE json_extract(payload,'$.kind')='inference'"), [(0,)])

    def test_d1_a_killed_infer_is_relinked_by_the_next_sync(self):
        a, b, _ = self.three()
        self.killed_infer(a, b)
        self.cli("sync")
        (i,) = [r[0] for r in self.sql("SELECT id FROM records WHERE json_extract(payload,'$.kind')='inference'")]
        self.assertEqual(self.viol(), [])
        self.assertEqual([d for d, _ in self.edges(i)], sorted([a, b]))
        self.assertEqual(self.sql("SELECT root, sha FROM review_basis WHERE rid=? ORDER BY root", i), sorted([(a, self.sha(a)), (b, self.sha(b))]))

    def test_d1_a_premise_edited_between_the_kill_and_the_sync_opens_a_row(self):
        from memrove_v3_projections import update_record
        a, b, _ = self.three()
        self.killed_infer(a, b)
        update_record(self.engine(), a, {"text": A + " with a dead letter queue"})
        self.cli("sync")
        (i,) = [r[0] for r in self.sql("SELECT id FROM records WHERE json_extract(payload,'$.kind')='inference'")]
        self.assertEqual(self.sql("SELECT rid, root, kind, state FROM review"), [(i, a, "text", "open")])   # the basis is the bundle's sha, not the edited text's
        self.assertEqual(self.viol(), [])

    def test_d1_a_premise_closed_between_the_kill_and_the_sync_puts_it_under_review(self):
        from memrove_v3_projections import update_record
        a, b, _ = self.three()
        self.killed_infer(a, b)
        update_record(self.engine(), a, {"status": "retired"})
        self.cli("sync")
        (i,) = [r[0] for r in self.sql("SELECT id FROM records WHERE json_extract(payload,'$.kind')='inference'")]
        self.assertEqual(self.sql("SELECT rid, root, kind, state FROM review"), [(i, a, "close", "open")])
        self.assertEqual(self.viol(), [])

    def test_d2_a_store_rebuilt_from_the_vault_keeps_every_inference_linked(self):
        from memrove_v3_projections import update_record
        a, b, c = self.three()
        i, _ = self.infer(CLAIM, a, b)
        j, _ = self.infer(CLAIM + " again", b, c)
        shutil.rmtree(self.state)
        self.cli("sync")
        self.assertEqual(self.viol(), [])
        self.assertEqual([d for d, _ in self.edges(i)], sorted([a, b]))
        update_record(self.engine(), a, {"text": A + " edited after the rebuild"})
        self.assertEqual(self.sql("SELECT rid, root, kind, state FROM review"), [(i, a, "text", "open")])   # j does not rest on a: no row
        self.cli("sync")                                                                       # a second sync writes nothing new
        self.assertEqual(self.sql("SELECT count(*) FROM review"), [(1,)])
        self.assertEqual(self.viol(), [])

    def test_d3_resaving_over_an_open_review_names_the_row_and_settle(self):
        from memrove_v3_projections import update_record
        a, b, _ = self.three()
        i, _ = self.infer(CLAIM, a, b)
        _, quiet = self.infer(CLAIM, a, b)
        self.assertNotIn("review", quiet.stderr)                                               # nothing open: the plain line
        update_record(self.engine(), a, {"text": A + " with a dead letter queue"})
        j, p = self.infer(CLAIM, a, b)
        self.assertEqual(j, i)
        self.assertIn("(exists)", p.stderr)
        self.assertIn(f"a review is open on {a}", p.stderr)
        self.assertIn(f"settle {i} {a} --keep", p.stderr)


class ReadPaths(Base):
    def world(self):
        a, b, c = self.three()
        i, _ = self.infer(CLAIM, a, b)
        return a, b, c, i

    def test_show(self):
        a, b, c, i = self.world()
        out = json.loads(self.cli("show", i).stdout)
        self.assertEqual(out["inference"], f"inference (from {a}, {b}; by claude-code)")
        self.assertEqual(json.loads(self.cli("show", a).stdout)["sha"], self.sha(a))          # the sha infer --from pins

    def test_search_labels_the_hit_and_puts_the_premise_first(self):
        a, b, c, i = self.world()
        out = self.cli("search", "zebrafish ingestion cheap queue cache").stdout
        lines = out.splitlines()
        at = next(n for n, ln in enumerate(lines) if ln.startswith(f"rec:{i}|"))
        self.assertEqual(lines[at + 1].strip(), f"inference (from {a}, {b}; by claude-code)")
        for p in (a, b):
            if any(ln.startswith(f"rec:{p}|") for ln in lines):
                self.assertLess(next(n for n, ln in enumerate(lines) if ln.startswith(f"rec:{p}|")), at)

    def test_search_page_holds_at_most_two_inferences(self):
        a, b, c = self.three()
        ids = [self.infer(f"{CLAIM} variant {n}", *pair)[0] for n, pair in enumerate(((a, b), (a, c), (b, c)))]
        out = self.cli("search", "zebrafish ingestion cheap queue cache variant").stdout
        self.assertEqual(sum(f"rec:{i}|" in out for i in ids), 2)
        self.assertEqual(out.count("inference (from"), 2)

    def test_arrange_orders_premise_above_inference_and_caps_at_two(self):
        a, b, c, i = self.world()
        j, _ = self.infer("another claim zebrafish", a, c)
        k, _ = self.infer("third claim zebrafish", b, c)
        got = infer.arrange(self.state, [i, j, k, a], lambda x: x)
        self.assertEqual(got, [a, i, j])                                                        # a rose above i; k was the third inference

    def test_recall(self):
        import memrove_v3_recall as recall
        a, b, c, i = self.world()
        elsewhere = self.proj.parent / "elsewhere"
        (elsewhere / ".git").mkdir(parents=True)
        with mock.patch.dict(os.environ, {"MEMROVE_RECALL_MODE": "gate", "MEMROVE_NO_RECALL": "0"}):
            out = recall.recall(recall.StateStore(self.state), "zebrafish ingestion stays cheap because one queue feeds one cached result please", str(elsewhere), "sx")
        self.assertIn(f"inference (from {a}, {b}; by claude-code): ", out)

    def test_subrecall(self):
        import memrove_v3_subrecall as sr
        a, b, c, i = self.world()
        items = [{"id": f"rec:{i}", "date": "2026-12-13", "kind": "inference", "text": CLAIM, "user": False, "score": 0}]
        with mock.patch.object(sr, "recall", return_value=items), mock.patch("memrove_v3_neighbours.newer", return_value={}):
            text = sr.block(str(self.state), "zebrafish ingestion queue", "myproj")
        self.assertIn(f"[rec:{i} 2026-12-13 inference (from {a}, {b}; by claude-code)]", text)

    def test_card(self):
        a, b, c, i = self.world()
        self.save("Use the plain queue for ingestion", "--replaces", a)
        out = self.cli("card", "--did", "x", "--next", "y").stdout
        self.assertIn(f"{i} (inference)", out)                                                  # the premise closed: the inference is under review, and says what it is

    def test_why(self):
        a, b, c, i = self.world()
        out = self.cli("why", i).stdout
        self.assertIn(f"inference (from {a}, {b}; by claude-code)", out)
        self.assertIn(f"rests on (", out)


class PageBlocks(unittest.TestCase):
    def test_a_hit_moves_and_goes_with_its_boundary_and_indented_lines(self):   # diff-review-25 I1
        import importlib.util as iu
        sp = iu.spec_from_file_location("memrove_v3_cli_page", Path(__file__).resolve().parents[1] / "scripts" / "memrove_v3.py")
        m = iu.module_from_spec(sp)
        sp.loader.exec_module(m)
        text = ("rec:INF1|d|inference|claim x\n  > rests_on rec:P1 premise one\nrec:P1|d|decision|premise one\n  > relates rec:Z about Z\n"
                "rec:INF2|d|inference|c2\nREPLACED by x\nrec:INF3|d|inference|c3\n  > rests_on rec:P3 p3\n123|msg line")
        inf = {"INF1": {"from": ["P1", "P2"]}, "INF2": {"from": ["P1", "P3"]}, "INF3": {"from": ["P3", "P1"]}}
        with mock.patch.object(infer, "info", lambda s, r: {k: v for k, v in inf.items() if k in r}), \
                mock.patch.object(infer, "labels", lambda s, r: {k: "inference (from ..)" for k in r if k in inf}):
            got = m._inference_lines("x", text)
        self.assertEqual(got.splitlines(), ["rec:P1|d|decision|premise one", "  > relates rec:Z about Z", "rec:INF1|d|inference|claim x",
                                            "  inference (from ..)", "  > rests_on rec:P1 premise one", "rec:INF2|d|inference|c2",
                                            "  inference (from ..)", "123|msg line"])


class Events(Base):
    """Phase 2's root events on kind inference: each opens a review row on it, for any premise of the bundle."""

    def case(self, rnd):
        self.setUp()
        ids = [self.prem(t) for t in (A, B, C)]
        picked = rnd.sample(ids, 2)
        i, _ = self.infer(CLAIM, *picked)
        hit = rnd.choice(picked)
        return i, hit

    def test_close_text_check_and_reassess_open_a_row_on_the_inference(self):
        from memrove_v3_projections import update_record
        for seed in range(3):
            rnd = random.Random(seed)
            for event in ("close", "text", "check", "reassess"):
                i, hit = self.case(rnd)
                eng = self.engine()
                if event == "close":
                    self.save("Replacement for the premise " + event, "--replaces", hit)
                elif event == "text":
                    update_record(eng, hit, {"text": self.payload(hit)["text"] + " and one more clause"})
                elif event == "check":
                    with eng.store._connect() as db:
                        db.execute("BEGIN IMMEDIATE")
                        revise.sync_checks(db, {hit: {"ok": False, "since": 7, "at": 9}})
                else:
                    update_record(eng, hit, {"reassess": {"by": "other-1", "reason": "weaker evidence", "at": "2026-12-01"}})
                kinds = [k for (k,) in self.sql("SELECT kind FROM review WHERE rid=? AND root=? AND state='open'", i, hit)]
                self.assertEqual(kinds, [event], (seed, event))
                self.assertIn("review:", self.cli("show", i).stdout, (seed, event))
                with sqlite3.connect(self.state / "memory.sqlite3") as db:
                    self.assertEqual(infer.violations(db), [], (seed, event))                   # and G1 holds in that state


if __name__ == "__main__":
    unittest.main()
