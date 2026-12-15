#!/usr/bin/env python3
"""Use gates: refusals at Agent launch, new docs/state|design writes and AskUserQuestion until the agent cites what memrove served it;
G-past line with recall cards off plus its Stop log row; kill switches, fail-open, brief/search exposure, doctor lines.
Transcript rows copy the shape of a real Claude Code transcript (keys and nesting), with neutral text."""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "template/.claude/scripts"
sys.path.insert(0, str(SCRIPTS))
sys.dont_write_bytecode = True
import memrove_v3_exposure as ex  # noqa: E402
import memrove_v3_gates as gates  # noqa: E402
import memrove_v3_hook as hook  # noqa: E402
import memrove_v3_jit as jit  # noqa: E402

SID = "sess-1"
REC, DOC = "obs-0a1b2c3d4e5f6a7b", "docs/state/2026-12-01-topic-a.md"


def human(uuid, text, ts, **extra):   # shape of a typed prompt row in a real transcript
    return {"parentUuid": None, "isSidechain": False, "promptId": "p-" + uuid, "type": "user", "uuid": uuid, "timestamp": ts,
            "origin": {"kind": "human"}, "message": {"role": "user", "content": text}, **extra}


def tool_use(uuid, tid, command, ts):
    return {"parentUuid": None, "isSidechain": False, "type": "assistant", "uuid": uuid, "timestamp": ts,
            "message": {"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": "Bash", "input": {"command": command}, "caller": {"type": "direct"}}]}}


def tool_result(uuid, tid, ts, is_error=False):
    return {"parentUuid": None, "isSidechain": False, "type": "user", "uuid": uuid, "timestamp": ts, "toolUseResult": {"stdout": "ok"},
            "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": "ok", "is_error": is_error}]}}


def iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + ".000Z"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3-gates-", dir=os.environ.get("TMPDIR"))).resolve()
        self.state = self.tmp / "state"
        self.state.mkdir()
        sqlite3.connect(self.state / "memory.sqlite3").close()
        self.t0 = time.time() - 100
        self.transcript = self.tmp / "t.jsonl"
        self.rows = [human("u-turn-1", "please build the thing", iso(self.t0))]
        self.flush()
        for k in list(os.environ):
            if k.startswith(("MEMROVE_GATE", "MEMROVE_INVOKED")):
                self.addCleanup(os.environ.__setitem__, k, os.environ.pop(k))

    def flush(self):
        self.transcript.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.rows))

    def serve(self, ids, path="brief", ts=None, sid=SID):
        db = sqlite3.connect(self.state / "memory.sqlite3")
        db.execute(ex.SCHEMA)
        db.executemany("INSERT INTO exposure(session, ts, path, item_id, slot) VALUES(?,?,?,?,?)", [(ex.key(sid), ts or time.time(), path, i, None) for i in ids])
        db.commit()
        db.close()

    def call(self, tool, ti, agent=None, sid=SID):
        p = {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": ti, "session_id": sid, "transcript_path": str(self.transcript), "cwd": str(self.tmp)}
        if agent:
            p["agent_id"] = agent
        return jit.handle(p, str(self.state))

    def launch(self, prompt, kind="coder", **kw):
        return self.call("Agent", {"subagent_type": kind, "prompt": prompt, "description": "d"}, **kw)

    def write(self, name, content, sub="state", **kw):
        return self.call("Write", {"file_path": str(self.tmp / "docs" / sub / name), "content": content}, **kw)

    def rows_log(self):
        p = self.state / "gates.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def denied(self, out):
        return bool(out) and out["hookSpecificOutput"].get("permissionDecision") == "deny"


class LaunchGate(Base):
    def test_refuses_without_citation_and_leaves_no_brief_stash(self):
        out = self.launch("Implement the thing in /repo.")
        self.assertTrue(self.denied(out))
        self.assertIn("memrove brief", out["hookSpecificOutput"]["permissionDecisionReason"])
        self.assertEqual([r["result"] for r in self.rows_log()], ["refuse"])
        self.assertFalse((self.state / "agent-briefs.jsonl").exists())   # B7: decided before the stash

    def test_passes_on_served_citation_by_id_or_relative_doc_path(self):
        self.serve([REC, "/Users/x/Projects/r/" + DOC])   # a brief prints absolute paths; the agent cites docs/...
        for brief in (f"Rests on {REC}.", f"Read {DOC} first."):
            self.assertFalse(self.denied(self.launch(brief)))
        self.assertEqual([r["result"] for r in self.rows_log()], ["cited", "cited"])
        self.assertEqual(self.rows_log()[0]["cited"], [REC])

    def test_cited_but_not_served_is_refused(self):
        self.serve(["obs-ffffffffffff1111"], sid="another-session")   # exists in the table, not served to this session
        self.serve([REC], path="rules")                                 # shown at session start, not a read
        self.assertTrue(self.denied(self.launch(f"Rests on {REC} and obs-ffffffffffff1111 and {DOC}.")))

    def test_escape_passes_and_is_logged(self):
        self.assertFalse(self.denied(self.launch("Do it. memrove: none found - flash reranker recall")))
        row = self.rows_log()[0]
        self.assertEqual((row["result"], row["query"]), ("escape", "flash reranker recall"))

    def test_a_short_record_id_prefix_counts_when_the_full_id_was_served(self):
        self.serve(["obs-5bea1907ead1156693e3a984", "p-dcd6b6fda309c21f"], path="search")
        self.assertFalse(self.denied(self.launch("Rests on obs-5bea1907 and p-dcd6b6fda309c21f.")))
        self.assertTrue(self.denied(self.launch("Rests on obs-5bea1900, not served.")))

    def test_a_doc_opened_with_memrove_doc_counts_and_the_builder_check_is_exempt(self):
        self.serve(["/x/proj/docs/state/2026-12-14-a.md"], path="doc")
        self.assertFalse(self.denied(self.launch("Read docs/state/2026-12-14-a.md and plan.")))
        self.assertFalse(self.denied(self.launch("You cannot talk to the person who wrote it. Read the design.", kind="worker")))

    def test_the_refusal_placeholder_is_no_escape(self):
        self.assertTrue(self.denied(self.launch("Do it. memrove: none found - <your query>")))

    def test_parallel_uncited_launches_are_each_refused(self):   # audit D2: the cap is per call input, not per turn
        self.assertEqual([self.denied(self.launch(f"no citation {i}")) for i in range(4)], [True] * 4)

    def test_a_turn_never_sticks_past_the_turn_cap(self):
        got = [self.denied(self.launch(f"no citation {i}")) for i in range(gates.TURN_CAP + 1)]
        self.assertEqual(got, [True] * gates.TURN_CAP + [False])

    def test_an_owner_row_with_a_line_separator_is_one_row(self):   # audit D1
        self.rows.append(human("u-sep", "first part\u2028second part", iso(time.time() - 1)))
        self.flush()
        self.assertEqual(gates.boundary(str(self.transcript))[0], "u-sep")

    def test_norm_takes_the_docs_folder_not_a_name_ending_in_docs(self):   # audit D6
        self.assertEqual(gates.norm("/x/mydocs/a/docs/state/b.md"), "docs/state/b.md")
        self.assertEqual(gates.norm("/x/proj/docs/state/b.md"), "docs/state/b.md")

    def test_fourth_attempt_in_one_owner_turn_passes_as_cap(self):
        results = [self.denied(self.launch("no citation")) for _ in range(4)]
        self.assertEqual(results, [True, True, True, False])
        self.assertEqual([r["result"] for r in self.rows_log()], ["refuse"] * 3 + ["cap"])
        self.rows.append(human("u-turn-2", "next ask", iso(time.time() - 1)))   # a new owner turn gets its own count
        self.flush()
        self.assertTrue(self.denied(self.launch("no citation")))

    def test_gate_counts_per_gate_in_a_turn(self):
        for _ in range(3):
            self.launch("no citation")
        self.assertTrue(self.denied(self.call("AskUserQuestion", {"questions": [{"question": "which?"}]})))

    def test_subagent_payload_is_not_gated(self):
        self.assertFalse(self.denied(self.launch("no citation", agent="a1")))
        self.assertEqual(self.rows_log(), [])

    def test_exemptions(self):
        for kind in ("scout", "advisor", "researcher", "plugin:scout"):
            self.assertFalse(self.denied(self.launch("look up x", kind=kind)), kind)
        self.assertFalse(self.denied(self.launch("Review the diff with the diff-review skill.")))
        self.assertFalse(self.denied(self.launch("Read REVIEW.md and review commit abc.", kind="general-purpose")))
        self.assertEqual(self.rows_log(), [])
        self.assertTrue(self.denied(self.launch("no citation", kind="general-purpose")))
        self.assertTrue(self.denied(self.call("Agent", {"prompt": "no subagent_type means general-purpose"})))


class WriteGate(Base):
    def test_new_state_doc_needs_a_served_rests_on(self):
        doc = "---\ntopic: x\nrests-on: {}\n---\n\n# X\n"
        self.assertTrue(self.denied(self.write("2026-12-13-x.md", doc.format("none"))))
        self.serve([REC])
        self.assertFalse(self.denied(self.write("2026-12-13-x.md", doc.format(REC))))
        self.assertTrue(self.denied(self.write("2026-12-13-x.md", doc.format("none") + f"\nbody mentions {REC}\n")))   # only rests-on / Sources count
        self.assertFalse(self.denied(self.write("2026-12-13-x.md", f"# X\n\n## Sources\n\n- {REC}\n\n## Next\n")))
        self.assertFalse(self.denied(self.write("2026-12-13-x.md", "# X\n\nmemrove: none found - topic x\n")))

    def test_exempt_files(self):
        for sub, name in (("state", "2026-12-13-diff-review-x.md"), ("state", "state-audit-use-gates.md"), ("state", "2026-12-13-state-maintain-x.md"),
                          ("evidence", "2026-12-13-x.md"), ("research", "x.md")):
            self.assertFalse(self.denied(self.write(name, "# no cites", sub=sub)), name)
        existing = self.tmp / "docs/state/old.md"
        existing.parent.mkdir(parents=True)
        existing.write_text("old")
        self.assertFalse(self.denied(self.write("old.md", "# rewrite")))   # an overwrite is an edit
        self.assertEqual(self.rows_log(), [])

    def test_subagent_only_gated_on_docs_design(self):
        self.assertFalse(self.denied(self.write("2026-12-13-x.md", "# x", agent="a1")))
        self.assertTrue(self.denied(self.write("2026-12-13-x.md", "# x", sub="design", agent="a1")))


class AskGate(Base):
    def q(self, text="which option?"):
        return self.call("AskUserQuestion", {"questions": [{"question": text, "options": []}]})

    def test_needs_a_memrove_read_in_this_owner_turn(self):
        self.serve([REC], ts=self.t0 - 50)   # before the owner's turn: does not count
        self.assertTrue(self.denied(self.q()))
        self.serve([REC], path="search", ts=self.t0 + 5)
        self.assertFalse(self.denied(self.q()))
        self.assertEqual([r["result"] for r in self.rows_log()], ["refuse", "cited"])

    def test_escape(self):
        self.assertFalse(self.denied(self.q("memrove: none found - batch size decision")))
        self.assertEqual(self.rows_log()[0]["result"], "escape")


class Switches(Base):
    def test_kill_switches(self):
        for env in ({"MEMROVE_GATES": "0"}, {"MEMROVE_GATE_LAUNCH": "0"}, {"MEMROVE_INVOKED_BY": "x"}, {"CLAUDE_CODE_ENTRYPOINT": "sdk-cli"}):
            with patch.dict(os.environ, env):
                self.assertFalse(self.denied(self.launch("no citation")), env)
        self.assertEqual(self.rows_log(), [])
        with patch.dict(os.environ, {"MEMROVE_GATE_LAUNCH": "0"}):   # one switch leaves the others on
            self.assertTrue(self.denied(self.call("AskUserQuestion", {"questions": []})))
        with patch.dict(os.environ, {"MEMROVE_GATE_ASK": "0", "MEMROVE_GATE_WRITE": "0"}):
            self.assertTrue(self.denied(self.launch("no citation")))

    def test_gate_that_raises_passes_and_leaves_a_row(self):
        with patch.object(gates, "served", side_effect=RuntimeError("boom")):
            self.assertFalse(self.denied(self.launch("no citation")))
        self.assertEqual([(r["gate"], r["result"], r["reason"]) for r in self.rows_log()], [("launch", "error", "RuntimeError")])
        with patch.object(gates, "classify", side_effect=ValueError):   # even the error row is best effort
            self.assertFalse(self.denied(self.launch("no citation")))

    def test_no_boundary_no_state_no_session_pass(self):
        self.rows = [tool_result("r1", "t1", iso(self.t0))]   # only a tool_result: not an owner turn
        self.flush()
        self.assertFalse(self.denied(self.launch("no citation")))
        self.assertEqual(self.rows_log()[0]["result"], "no-boundary")
        self.assertIsNone(jit.handle({"hook_event_name": "PreToolUse", "tool_name": "Agent", "tool_input": {"prompt": "x"}, "session_id": SID,
                                      "transcript_path": str(self.transcript)}, None))   # B9: no state dir
        self.assertFalse(self.denied(self.call("Agent", {"prompt": "x"}, sid=None)))

    def test_boundary_ignores_meta_sidechain_tool_result_and_compact_rows(self):
        ts = iso(self.t0 + 1)
        self.rows += [tool_result("r1", "t1", ts), human("m1", "skill text", ts, isMeta=True), human("c1", "summary", ts, isCompactSummary=True),
                      human("s1", "sub", ts, isSidechain=True), human("n1", "<task-notification>done", ts, origin={"kind": "task-notification"})]
        self.flush()
        self.assertEqual(gates.boundary(self.transcript)[0], "u-turn-1")
        self.rows.append(human("u-turn-2", [{"type": "text", "text": "with image"}, {"type": "image", "source": {}}], ts))
        self.rows.append("")   # torn last line
        self.transcript.write_text("".join(json.dumps(r) + "\n" for r in self.rows[:-1]) + '{"type": "us')
        self.assertEqual(gates.boundary(self.transcript)[0], "u-turn-2")


class Exposure(unittest.TestCase):
    def test_shown_parses_brief_and_search_lines(self):
        brief = ("Open each doc you rely on before you brief or design.\nstate:\n- /r/docs/state/2026-12-01-a.md — decision: x\n"
                 "other (other repos):\n- [o] /o/docs/design/b.md — decision: y\ndecision records:\n- obs-0123456789ab 2026-12-01 decision | text\n")
        self.assertEqual(ex.shown(brief), ["/r/docs/state/2026-12-01-a.md", "/o/docs/design/b.md", "obs-0123456789ab"])
        search = ("head|2026-12-01|topic open|docs/state/2026-12-01-a.md|snippet\nhead|2026-12-02|t2|rec:obs-aaaaaaaa11|s\n"
                  "12|2026-12-01|chat|message\n\ndocs (open with memrove doc PATH):\ndoc|2026-12-01|/r/docs/state/2026-12-01-a.md|Result|snip")
        self.assertEqual(ex.shown(search), ["docs/state/2026-12-01-a.md", "rec:obs-aaaaaaaa11", "/r/docs/state/2026-12-01-a.md"])


class CliExposure(unittest.TestCase):
    """The real CLI: brief and search write the doc paths they print to the exposure table, under the session of CLAUDE_CODE_SESSION_ID."""

    def test_brief_and_search_log_doc_paths(self):
        tmp = Path(tempfile.mkdtemp(prefix="v3-gates-cli-", dir=os.environ.get("TMPDIR"))).resolve()
        vault, state, repo = tmp / "Vault", tmp / "state", tmp / "work" / "proj"
        vault.mkdir()
        (repo / ".git").mkdir(parents=True)
        (repo / "docs/state").mkdir(parents=True)
        (repo / "docs/state/2026-12-01-flashrank-reranker.md").write_text(
            "---\ntopic: flashrank-reranker\nstatus: open\ndecision: flashrank reranker beats the baseline reranker on recall\nnext: n\n---\n\n# flashrank reranker\n\n"
            "The flashrank reranker reached high recall on the gold set.\n")
        (repo / "docs/state/2026-12-02-other.md").write_text("# other\n\nnothing here\n")
        env = {**{k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "MEMROVE"))}, "MEMROVE_READER": "local", "HOME": str(tmp),
               "CLAUDE_CODE_SESSION_ID": SID, "MEMROVE_NO_LLM": "1", "MEMROVE_DOC_REPOS": str(repo)}

        def cli(*a):
            r = subprocess.run([sys.executable, str(ROOT / "scripts/memrove_v3.py"), "--vault", str(vault), "--state", str(state), *a], env=env, capture_output=True, text=True, cwd=repo)
            self.assertEqual(r.returncode, 0, r.stderr)
            return r.stdout

        cli("remember", "Seed record so the store exists.", "--kind", "lesson", "--cwd", str(repo))
        self.assertIn("flashrank-reranker.md", cli("brief", "flashrank reranker recall"))
        self.assertIn("flashrank-reranker.md", cli("search", "flashrank reranker recall"))
        db = sqlite3.connect(state / "memory.sqlite3")
        got = {(p, Path(i).name) for p, i in db.execute("SELECT path, item_id FROM exposure WHERE session=?", (ex.key(SID),))}
        self.assertIn(("brief", "2026-12-01-flashrank-reranker.md"), got)
        self.assertIn(("search", "2026-12-01-flashrank-reranker.md"), got)
        self.assertEqual(gates.served(state, ex.key(SID)) >= {"docs/state/2026-12-01-flashrank-reranker.md"}, True)   # the gate reads it as served
        db.close()
        t0 = time.time()
        cli("search", "qqzzx vvkkp")   # zero hits: still a search for G-ask
        self.assertTrue(gates.searched_since(state, ex.key(SID), t0))


class Past(Base):
    PROMPT = "daha once ne demistik flashrank reranker hakkinda"

    def payload(self, **kw):
        return {"hook_event_name": "UserPromptSubmit", "prompt": self.PROMPT, "session_id": SID, "cwd": str(self.tmp), "transcript_path": str(self.transcript), **kw}

    def test_line_with_recall_cards_off_logs_a_fire(self):
        self.assertEqual(hook.recall_hook(self.state, self.payload()), "{}")   # push.json absent: recall cards are off
        line = hook.pastref_line(self.payload(), self.state)
        self.assertIn("memrove search", line)
        self.assertIn("before you reply", line)
        self.assertEqual([(r["gate"], r["result"]) for r in self.rows_log()], [("past", "fire")])
        self.assertEqual(self.rows_log()[0]["session"], ex.key(SID))

    def test_global_hook_end_to_end_with_recall_cards_off(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "MEMROVE"))}
        env.update(HOME=str(self.tmp), MEMROVE_V3_NO_SPAWN="1")
        vault = self.tmp / "Vault"
        vault.mkdir()
        r = subprocess.run([sys.executable, str(SCRIPTS / "memrove_v3_hook.py"), "--vault", str(vault), "--state", str(self.state), "--harness", "claude", "--global"],
                           input=json.dumps(self.payload()), capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("this prompt may build on earlier work", json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"])
        self.assertEqual([x["result"] for x in self.rows_log()], ["fire"])

    def test_kill_switch(self):
        for env in ({"MEMROVE_GATES": "0"}, {"MEMROVE_GATE_PAST": "0"}):
            with patch.dict(os.environ, env):
                self.assertEqual(hook.pastref_line(self.payload(), self.state), "")
        self.assertEqual(self.rows_log(), [])

    def stop(self, **kw):
        gates.stop(str(self.state), {"hook_event_name": "Stop", "session_id": SID, "transcript_path": str(self.transcript), **kw})
        return [r["result"] for r in self.rows_log() if r["gate"] == "past" and r["result"] != "fire"]

    def test_stop_logs_search_or_none_and_never_blocks(self):
        self.rows = [human("u1", self.PROMPT, iso(self.t0))]
        self.flush()
        self.assertEqual(self.stop(), ["no-search"])
        self.assertEqual(self.stop(stop_hook_active=True), ["no-search"])   # nothing new logged on the forced follow-up
        self.rows += [tool_use("a1", "t1", 'memrove search "flashrank"', iso(self.t0 + 1)), tool_result("r1", "t1", iso(self.t0 + 2), is_error=True)]
        self.flush()
        self.assertEqual(self.stop(), ["no-search", "no-search"])   # B8: a failed search does not count
        self.rows += [tool_use("a2", "t2", 'memrove search "flashrank"', iso(self.t0 + 3)), tool_result("r2", "t2", iso(self.t0 + 4))]
        self.flush()
        self.assertEqual(self.stop(), ["no-search", "no-search", "searched"])
        self.rows = [human("u2", "testleri calistir", iso(self.t0 + 5))]   # no past cue: no row
        self.flush()
        self.assertEqual(len(self.stop()), 3)
        with patch.dict(os.environ, {"MEMROVE_PASTREF": "0"}):   # audit D3: no line given, no row
            self.rows = [human("u3", self.PROMPT, iso(self.t0 + 6))]
            self.flush()
            self.assertEqual(len(self.stop()), 3)
        with patch.dict(os.environ, {"MEMROVE_GATE_PAST": "0"}):
            self.rows = [human("u3", self.PROMPT, iso(self.t0 + 6))]
            self.flush()
            self.assertEqual(len(self.stop()), 3)


class Doctor(unittest.TestCase):
    def test_one_line_per_gate_for_seven_days(self):
        tmp = Path(tempfile.mkdtemp(prefix="v3-gates-doc-", dir=os.environ.get("TMPDIR")))
        now = time.time()
        rows = [("launch", "cited", 1), ("launch", "cited", 2), ("launch", "refuse", 1), ("launch", "escape", 1), ("launch", "cap", 1), ("launch", "refuse", 30),
                ("write", "error", 1), ("ask", "no-boundary", 1), ("past", "fire", 1), ("past", "fire", 2), ("past", "searched", 1), ("past", "no-search", 2)]
        (tmp / "gates.jsonl").write_text("".join(json.dumps({"ts": now - d * 86400, "gate": g, "result": r}) + "\n" for g, r, d in rows) + "not json\n")
        self.assertEqual(gates.doctor(tmp, now=now), [
            "G-launch (7d): fires 5, cited 2, escapes 1, refusals 1, caps 1, no-boundary 0, errors 0",
            "G-write (7d): fires 1, cited 0, escapes 0, refusals 0, caps 0, no-boundary 0, errors 1",
            "G-ask (7d): fires 1, cited 0, escapes 0, refusals 0, caps 0, no-boundary 1, errors 0",
            "G-past (7d): fires 2, turns with a memrove read 1, without 1, errors 0",
            "G-save (7d): fires 0, saved 0, escapes 0, missed 0, errors 0"])
        self.assertEqual(len(gates.doctor(tmp / "none")), 5)   # no file: five zero lines


class LogFile(Base):
    def test_rows_are_single_lines_and_rotate_by_rename(self):
        gates.log(self.state, "launch", "refuse", "x" * 5000, cited=["a"] * 50, query="q" * 5000)
        raw = (self.state / "gates.jsonl").read_text()
        self.assertEqual(len(raw.splitlines()), 1)
        self.assertLess(len(raw), 4096)
        (self.state / "gates.jsonl").write_text("x" * (gates.LOG_MAX + 1))
        gates.log(self.state, "launch", "refuse")
        self.assertEqual((self.state / "gates.jsonl.1").stat().st_size, gates.LOG_MAX + 1)   # renamed, not truncated
        self.assertEqual(len(self.rows_log()), 1)


if __name__ == "__main__":
    unittest.main()
