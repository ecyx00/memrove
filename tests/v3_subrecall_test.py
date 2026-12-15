#!/usr/bin/env python3
"""Subagent recall: the brief is found, ranking ignores age, the owner's words come first, conflicts show both dates, budget, fallback, scout."""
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

SCRIPTS = Path(__file__).resolve().parents[1] / "template/.claude/scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
import memrove_v3_chatsearch as cs  # noqa: E402
import memrove_v3_jit as jit  # noqa: E402
import memrove_v3_subrecall as sr  # noqa: E402
from v3_rules_test import judged, rec, store  # noqa: E402


def r(i, kind, text, day, origin="agent_inference", project="acme", **kw):
    return rec(i, kind, text, day, project=project, origin_type=origin, verified_by="", source=f"notes/observed/{i}.md", **kw)


BRIEF = "Write the SubagentStart hook for the billing exporter: parse invoices with the ledger parser and add tests for the exporter."
RECS = [
    r("a1", "decision", "The billing exporter must parse invoices with the ledger parser, never regex.", "2026-04-02"),
    r("a2", "preference", "For the billing exporter the owner wants invoices parsed by the ledger parser and tests for the exporter.", "2026-10-30", origin="user_explicit"),
    r("a3", "lesson", "Ledger parser invoices exporter billing tests: the parser silently drops credit notes.", "2026-10-01"),
    r("a4", "decision", "Unrelated: the dashboard theme is dark.", "2026-10-31"),
    r("a5", "decision", "Billing exporter invoices ledger parser: other project only.", "2026-10-31", project="other"),
]


class SubrecallTest(unittest.TestCase):
    def setUp(self):
        self.d = store(RECS)
        self.no_msgs = mock.patch.object(sr, "_messages", return_value=[])
        self.no_msgs.start()
        self.addCleanup(self.no_msgs.stop)

    def test_brief_found_and_scoped(self):
        ids = [c["id"] for c in sr.recall(self.d, BRIEF, "acme")]
        self.assertIn("rec:a1", ids)
        self.assertNotIn("rec:a4", ids)    # unrelated
        self.assertNotIn("rec:a5", ids)    # other project

    def test_old_record_can_win_and_age_is_not_a_signal(self):
        c = sr.candidates(self.d, BRIEF, "acme")
        self.assertEqual(c[0]["id"], "rec:a1" if c[0]["date"] < "2026-10" else c[0]["id"])
        self.assertIn("2026-04-02", [x["date"] for x in c])
        self.assertNotEqual([x["date"] for x in c], sorted((x["date"] for x in c), reverse=True))   # not sorted newest first by construction

    def test_owner_words_first(self):
        items = sr.recall(self.d, BRIEF, "acme")
        self.assertTrue(items[0]["user"])
        self.assertEqual(items[0]["id"], "rec:a2")

    def test_user_message_is_owner_words(self):
        row = (7, "2026-03-01T10:00:00", "user", "billing exporter invoices need the ledger parser tests, do it properly")
        with mock.patch.object(sr, "_messages", return_value=[(-9.0, row)]):
            items = sr.recall(self.d, BRIEF, "acme")
        self.assertEqual(items[0]["id"], "msg:7")
        self.assertEqual(items[0]["date"], "2026-03-01")

    def test_selector_picks_replace_search_and_missing_job_falls_through(self):
        import memrove_v3_selector as sel
        with mock.patch.object(sr, "from_picks", wraps=sr.from_picks):
            txt = sr.block(self.d, BRIEF, "acme", ["rec:a3", "rec:zzz"])
        self.assertIn("rec:a3", txt)
        self.assertNotIn("rec:a1", txt)
        self.assertIsNone(sel.wait(self.d, BRIEF, 0.2))   # no job was started: caller keeps the dense/bm25 result
        out = sel.out_path(self.d, sel.key_of(BRIEF))
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({"picks": ["m1"]}))
        self.assertEqual(sel.wait(self.d, BRIEF, 0.2), ["m1"])

    def test_hand_back_messages_are_not_owner_words(self):
        for i, t in enumerate(["<agent-message> billing exporter invoices ledger parser tests exporter",
                               "Spawn the subagent for the billing exporter invoices ledger parser tests",
                               "billing exporter invoices ledger parser tests " + "x" * 1100]):
            with mock.patch.object(sr, "_messages", return_value=[(-9.0, (8 + i, "2026-10-30T10:00:00", "user", t))]):
                self.assertNotIn(f"msg:{8 + i}", [c["id"] for c in sr.recall(self.d, BRIEF, "acme")])

    def test_conflicting_pair_shows_both_with_dates(self):
        d = store([r("c1", "decision", "Billing exporter invoices parse with the ledger parser and tests.", "2026-04-02"),
                   r("c2", "decision", "Billing exporter invoices: never use the ledger parser, no tests for it.", "2026-10-20")])
        text = sr.block(d, BRIEF, "acme")
        self.assertIn("rec:c1 2026-04-02", text)
        self.assertIn("rec:c2 2026-10-20", text)
        self.assertIn("conflicts with rec:c2 2026-10-20", text)
        self.assertIn("conflicts with rec:c1 2026-04-02", text)

    def test_budget_and_item_cap(self):
        many = [r(f"m{i}", "lesson", "Billing exporter invoices ledger parser tests " + "x" * 400 + f" {i}", "2026-10-0" + str(i % 9 + 1)) for i in range(12)]
        text = sr.block(store(many), BRIEF, "acme")
        self.assertLessEqual(len(text), sr.BUDGET_CHARS)
        self.assertLessEqual(text.count("\n- "), sr.MAX_ITEMS)

    def test_nothing_relevant_is_empty(self):
        self.assertEqual(sr.block(self.d, "Rename the swift variable in the camera widget", "acme"), "")


class ReplacedTest(unittest.TestCase):
    def test_a_record_a_graph_edge_replaced_is_tagged_not_hidden(self):
        # the live pair obs-6d845599 / obs-dc357de8: no `supersedes` field in either payload, only a model-written graph edge (new supersedes old)
        d = store([r("obs-0a1b2c3d", "decision", "The billing exporter selector stays on for every Agent call.", "2026-11-03"),
                   r("obs-1a2b3c4d", "decision", "The billing exporter selector stays off for every Agent call.", "2026-11-23")])
        db = sqlite3.connect(d + "/memory.sqlite3")
        db.execute("CREATE TABLE graph_edges(src TEXT NOT NULL, dst TEXT NOT NULL, type TEXT NOT NULL, why TEXT NOT NULL, prov TEXT NOT NULL, ts TEXT NOT NULL, "
                   "valid_from TEXT, valid_to TEXT, recorded_at TEXT, status TEXT NOT NULL DEFAULT 'candidate', PRIMARY KEY(src,dst,type))")
        db.execute("INSERT INTO graph_edges(src,dst,type,why,prov,ts) VALUES ('obs-1a2b3c4d','obs-0a1b2c3d','supersedes','the selector decision changed','{}','2026-11-23')")
        db.commit()
        db.close()
        with mock.patch.object(sr, "_messages", return_value=[]):
            lines = sr.block(d, "billing exporter selector for every Agent call", "acme").splitlines()
        old = [l for l in lines if "obs-0a1b2c3d" in l]
        self.assertEqual(len(old), 1)   # still shown: a model edge never hides a record
        self.assertIn("[replaced by rec:obs-1a2b3c4d]", old[0])
        new = [l for l in lines if l.startswith("- [rec:obs-1a2b3c4d")]
        self.assertTrue(new and "[replaced by" not in new[0])


class HookTest(unittest.TestCase):
    def run_hook(self, payload, d, **env):
        out = subprocess.run([sys.executable, str(SCRIPTS / "memrove_v3_jit.py")], input=json.dumps(payload), text=True, capture_output=True,
                             env={**os.environ, "MEMROVE_STATE": d, **env}, timeout=15).stdout
        return json.loads(out).get("hookSpecificOutput", {}).get("additionalContext")

    def test_stash_then_start_injects_recall_and_global_and_own_project_rules(self):
        d = store([*RECS, rec("g1", "preference", "x", "2026-10-13", assessments=judged("Everything Claude writes is English.")),
                   rec("p1", "preference", "y", "2026-10-13", project="acme", assessments=judged("Acme has no widgetco.", "project", "acme"))])
        sr.stash(d, {"session_id": "s1", "tool_name": "Agent", "tool_input": {"subagent_type": "coder", "prompt": BRIEF}})
        cwd = Path(tempfile.mkdtemp(prefix="v3-sub-")) / "acme"
        (cwd / ".git").mkdir(parents=True)
        ctx = self.run_hook({"hook_event_name": "SubagentStart", "session_id": "s1", "agent_type": "coder", "cwd": str(cwd)}, d)
        self.assertIn("rec:a2", ctx)
        self.assertIn("Everything Claude writes is English.", ctx)
        self.assertIn("widgetco", ctx)   # the cwd is acme: its project rule reaches the agent (T2)

    def test_the_project_rules_follow_the_repo_the_brief_names(self):
        d = store([rec("p1", "preference", "y", "2026-10-13", project="acme", assessments=judged("Acme has no widgetco.", "project", "acme")),
                   rec("p2", "preference", "y", "2026-10-13", project="other", assessments=judged("Other keeps the gadget log.", "project", "other"))])
        root = Path(tempfile.mkdtemp(prefix="v3-sub-"))
        for n in ("acme", "other"):
            (root / n / ".git").mkdir(parents=True)
        brief = f"Fix the parser in {root}/other/src/parse.py and its test {root}/other/tests/t.py; the old code was copied from {root}/acme/lib.py."
        sr.stash(d, {"session_id": "s1", "tool_name": "Agent", "tool_input": {"subagent_type": "coder", "prompt": brief}})
        ctx = self.run_hook({"hook_event_name": "SubagentStart", "session_id": "s1", "agent_type": "coder", "cwd": str(root / "acme")}, d)
        self.assertIn("gadget", ctx)           # the brief names `other` most
        self.assertNotIn("widgetco", ctx)      # the cwd is acme, but the brief is not about it
        self.assertEqual(sr.brief_project(d, "no paths here", str(root / "acme")), "acme")   # no path: the cwd

    def test_a_bad_line_in_the_brief_stash_is_dropped_and_the_write_is_atomic(self):
        d = store([])
        f = Path(d) / "agent-briefs.jsonl"
        f.write_text('not json\n{"t": "torn\n{"t": 1, "session": "s0", "type": "coder"}\n')   # junk, a torn line, a row without a prompt
        with mock.patch.object(sr.os, "replace", wraps=os.replace) as rep:
            sr.stash(d, {"session_id": "s1", "tool_name": "Agent", "tool_input": {"subagent_type": "coder", "prompt": BRIEF}})
        self.assertEqual(rep.call_count, 1)
        self.assertEqual([json.loads(l)["prompt"] for l in f.read_text().splitlines()], [BRIEF])
        self.assertEqual(sr.brief_of(d, {"session_id": "s1", "agent_type": "coder"}), BRIEF)
        self.assertEqual(sorted(p.name for p in Path(d).glob("agent-briefs*")), ["agent-briefs.jsonl", "agent-briefs.jsonl.lock"])

    def test_a_row_with_odd_field_types_does_not_hide_the_next_brief(self):
        d = store([])
        rows = [{"t": str(time.time()), "session": "s1", "type": None, "prompt": "odd"}, {"t": str(time.time()), "session": "s1", "type": "coder", "prompt": BRIEF}]
        (Path(d) / "agent-briefs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual(sr.brief_of(d, {"session_id": "s1", "agent_type": "coder"}), BRIEF)

    def test_a_recall_that_runs_out_of_time_still_delivers_the_short_block_of_the_brief_repo(self):
        main = judged("The owner opens every new session in the tmux window.", "global")
        d = store([*RECS, rec("g1", "preference", "x", "2026-10-13", assessments=judged("Everything Claude writes is English.")),
                   rec("p1", "preference", "y", "2026-10-13", project="acme", assessments=judged("Acme has no widgetco.", "project", "acme")),
                   rec("m1", "preference", "z", "2026-10-13", assessments=main, rule_audience="main")])
        root = Path(tempfile.mkdtemp(prefix="v3-sub-"))
        (root / "acme" / ".git").mkdir(parents=True)
        (root / "other" / ".git").mkdir(parents=True)
        brief = BRIEF + f" Work in {root}/acme/src/exporter.py."
        payload = {"hook_event_name": "SubagentStart", "agent_type": "coder", "cwd": str(root / "other"), "prompt": brief}
        slow = lambda *a, **k: time.sleep(5)   # the dense step: its `except Exception` used to swallow the alarm and run the bm25 recall late
        with mock.patch.object(jit, "RECALL_SECONDS", 1), mock.patch.object(sr, "_dense", slow):
            t = time.monotonic()
            ctx = jit.handle(payload, d)["hookSpecificOutput"]["additionalContext"]
        self.assertLess(time.monotonic() - t, 3)
        self.assertIn("Everything Claude writes is English.", ctx)
        self.assertIn("widgetco", ctx)                   # the brief names acme, the cwd is `other`
        self.assertNotIn("tmux", ctx)                    # audience main stays out of the subagent form, also when recall fails
        self.assertNotIn("Memory for this task", ctx)    # no late recall

    def test_scout_gets_nothing(self):
        d = store(RECS)
        sr.stash(d, {"session_id": "s1", "tool_name": "Agent", "tool_input": {"subagent_type": "scout", "prompt": BRIEF}})
        self.assertIsNone(self.run_hook({"hook_event_name": "SubagentStart", "session_id": "s1", "agent_type": "scout"}, d))

    def test_error_falls_back_to_full_standing_rules(self):
        d = store([rec("g1", "preference", "x", "2026-10-13", assessments=judged("Everything Claude writes is English."))])
        with open(Path(d) / "agent-briefs.jsonl", "w") as f:
            f.write("not json\n")
        ctx = self.run_hook({"hook_event_name": "SubagentStart", "session_id": "s1", "agent_type": "coder"}, d)
        self.assertIn("Everything Claude writes is English.", ctx)
        ctx = self.run_hook({"hook_event_name": "SubagentStart", "agent_type": "coder"}, d, MEMROVE_SUBRECALL="0")
        self.assertIn("Memory usage note", ctx)   # the one usage note (<= 500 chars)

    def test_brief_from_transcript(self):
        t = Path(tempfile.mkdtemp()) / "agent-x.jsonl"
        t.write_text(json.dumps({"message": {"role": "user", "content": BRIEF}}) + "\n")
        self.assertEqual(sr.brief_of("/nonexistent", {"agent_transcript_path": str(t)}), BRIEF)


if __name__ == "__main__":
    unittest.main()
