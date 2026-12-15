#!/usr/bin/env python3
"""Model-written memory parts A and C (docs/state/2026-12-14-model-written-memory-design.md): the Stop save gate (G-save) and `memrove connect` with its candidates.
Gate tests use transcript rows copied in shape from a real Claude Code transcript (v3_gates_test helpers), neutral text; the hook runs as a real subprocess.
Connect tests run the real CLI on a temporary store. No model."""
import json
import os
import sqlite3
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "template/.claude/scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "tests"))
sys.dont_write_bytecode = True
import memrove_v3_connect as connect  # noqa: E402
import memrove_v3_exposure as ex  # noqa: E402
import memrove_v3_gates as gates  # noqa: E402
import memrove_v3_hook as hook  # noqa: E402
import memrove_v3_revise as revise  # noqa: E402
from v3_gates_test import SID, Base, human, iso, tool_result, tool_use  # noqa: E402
from v3_revise_test import Cli  # noqa: E402

CUE = "bundan sonra her kayit once memrove brief ile baslasin, bunu kural yapalim"   # a decision cue (kural, yapalim, bundan sonra)
PAST = "daha once ne demistik flashrank hakkinda, bunu kural olsun"                   # a past-reference prompt that is also a decision cue
DOC = "/repo/docs/state/2026-12-14-thing.md"


def assistant_text(uuid, text, ts):
    return {"parentUuid": None, "isSidechain": False, "type": "assistant", "uuid": uuid, "timestamp": ts,
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}


def write_doc(uuid, tid, path, ts):
    return {"parentUuid": None, "isSidechain": False, "type": "assistant", "uuid": uuid, "timestamp": ts,
            "message": {"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": "Write", "input": {"file_path": path, "content": "x"}, "caller": {"type": "direct"}}]}}


def write_result(uuid, tid, ts, created=True):
    """tool_result row of a Write: Claude Code answers a new file with 'File created successfully ...' (toolUseResult.type create) and an overwrite with 'The file ... has been updated'."""
    r = tool_result(uuid, tid, ts)
    r["message"]["content"][0]["content"] = "File created successfully at: " + DOC if created else f"The file {DOC} has been updated. Here is the result of running `cat -n`"
    r["toolUseResult"] = {"type": "create" if created else "update", "filePath": DOC}
    return r


class Save(Base):
    """G-save never blocks at Stop: a block after the final answer buried that answer in focus mode (owner, 2026-12-15). The nudge comes before the answer
    (a commit: PreToolUse Bash context; a decision cue: the UserPromptSubmit line); Stop only logs saved | escape | missed | error, once per owner turn."""
    def turn(self, prompt, *steps, ok=True):
        """A fresh owner turn: the prompt, then (command, ...) Bash calls that each came back without error (ok) or with one."""
        self.n = getattr(self, "n", 0) + 1
        self.rows = [human(f"u-{self.n}", prompt, iso(self.t0))]
        for n, cmd in enumerate(steps):
            self.rows += [tool_use(f"a{n}", f"t{n}", cmd, iso(self.t0 + 1 + n)), tool_result(f"r{n}", f"t{n}", iso(self.t0 + 1.5 + n), is_error=not ok)]
        self.flush()

    def stop(self, **kw):
        out = gates.stop(str(self.state), {"hook_event_name": "Stop", "session_id": SID, "transcript_path": str(self.transcript), **kw})
        self.assertIsNone(out, "Stop never returns a block")
        return out

    def results(self, gate="save"):
        return [r["result"] for r in self.rows_log() if r["gate"] == gate]

    def last(self):
        """The save result this owner turn logged, or None."""
        rows = [r for r in self.rows_log() if r["gate"] == "save" and r.get("turn") == f"u-{self.n}"]
        return rows[-1]["result"] if rows else None

    def test_commit_without_a_save_is_logged_missed_once_and_never_blocks(self):
        self.turn("please build the thing", 'git add -A && git commit -m "feat: thing"')
        self.stop()
        self.stop()                                             # Stop again in the same owner turn (a background task ended)
        self.stop(stop_hook_active=True)
        self.assertEqual(self.results(), ["missed"])
        self.assertIn("ran a git commit", self.rows_log()[0]["reason"])
        self.assertEqual(list((self.state / "gate-once").glob("*.main.save.*")) if (self.state / "gate-once").exists() else [], [], "no block marker")

    def test_commit_with_a_new_state_doc_is_saved(self):
        self.turn("please build the thing")
        self.rows += [write_doc("w1", "tw", DOC, iso(self.t0 + 1)), write_result("rw", "tw", iso(self.t0 + 2)),
                      tool_use("a1", "t1", 'git commit -m "docs: thing"', iso(self.t0 + 3)), tool_result("r1", "t1", iso(self.t0 + 4))]
        self.flush()
        self.stop()
        self.assertEqual(self.results(), ["saved"])
        self.assertEqual(self.rows_log()[0]["reason"], "ran a git commit")

    def test_an_overwrite_of_an_old_doc_is_no_save(self):
        self.turn("please build the thing")
        self.rows += [write_doc("w1", "tw", DOC, iso(self.t0 + 1)), write_result("rw", "tw", iso(self.t0 + 2), created=False),
                      tool_use("a1", "t1", 'git commit -m "docs: edit"', iso(self.t0 + 3)), tool_result("r1", "t1", iso(self.t0 + 4))]
        self.flush()
        self.stop()
        self.assertEqual(self.last(), "missed")

    def test_a_command_counts_only_as_a_command_of_its_own(self):
        for cmd in ('echo "memrove remember x --kind lesson"', 'git commit -m "memrove remember x"', "grep 'git commit' notes.md && echo memrove remember",
                    'git add . && git commit -m "x; memrove remember y"'):
            self.turn(CUE, cmd)
            self.stop()
            self.assertEqual(self.last(), "missed", cmd)
        self.turn("please run the tests", 'grep "git commit" README.md')
        self.stop()
        self.assertIsNone(self.last())
        for cmd in ('cd /repo && memrove remember "x" --kind lesson --why y', "FOO=1 memrove card --text z", 'git add -A\nmemrove settle a b --keep', "ls | memrove infer c --from a@1,b@2 --why w"):
            self.turn(CUE, cmd)
            self.stop()
            self.assertEqual(self.last(), "saved", cmd)
        self.turn("please run the tests", 'cd /repo && git add -A && git commit -m "feat: x"')
        self.stop()
        self.assertEqual(self.last(), "missed")
        self.turn("please run the tests", "git commit -m \"$(cat <<'EOF'\nfix: x\n\nmemrove remember y\nEOF\n)\"")
        self.stop()
        self.assertEqual(self.last(), "missed")

    def test_the_transcript_tail_is_parsed_once_per_stop(self):
        self.turn(PAST)
        with patch.object(gates, "boundary", wraps=gates.boundary) as spy:
            self.stop()
        self.assertEqual(spy.call_count, 1)
        self.assertEqual((self.results(), self.results("past")), (["missed"], ["no-search"]))

    def test_a_headless_transcript_is_never_logged(self):
        self.turn("please build the thing", 'git commit -m "x"')
        self.rows[0]["entrypoint"] = "sdk-cli"
        self.flush()
        self.stop()
        self.assertEqual(self.results(), [])

    def test_the_hook_prints_no_block_at_stop(self):
        self.turn(PAST, 'git commit -m "x"')
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "MEMROVE"))}
        env.update(HOME=str(self.tmp), MEMROVE_V3_NO_SPAWN="1")
        vault = self.tmp / "Vault"
        vault.mkdir()
        r = subprocess.run([sys.executable, str(SCRIPTS / "memrove_v3_hook.py"), "--vault", str(vault), "--state", str(self.state), "--harness", "claude", "--global"],
                           input=json.dumps({"hook_event_name": "Stop", "session_id": SID, "cwd": str(self.tmp), "transcript_path": str(self.transcript)}), capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout), {})                 # one JSON, no decision
        self.assertEqual((self.results(), self.results("past")), (["missed"], ["no-search"]))

    def test_an_exists_answer_is_no_save(self):
        for answer, want in (("obs-0a1b2c3d4e5f6a7b (exists)", "missed"), ("obs-0a1b2c3d4e5f6a7b (refreshed)", "saved"), ("obs-0a1b2c3d4e5f6a7b", "saved")):
            self.turn(CUE, "memrove connect a b --how h --why w")
            self.rows[2]["message"]["content"][0]["content"] = answer
            self.flush()
            self.stop()
            self.assertEqual(self.last(), want, answer)

    def test_one_row_per_owner_turn(self):
        self.turn("please build the thing", 'git commit -m "x"', 'memrove remember "x" --kind lesson --why y --rests-on none')
        for _ in range(3):
            self.stop()
        self.assertEqual(self.results(), ["saved"])
        self.turn(CUE)
        self.rows += [assistant_text("t1", "memrove: nothing lasting - only a question", iso(self.t0 + 2))]
        self.flush()
        for _ in range(2):
            self.stop()
        self.assertEqual(self.results(), ["saved", "escape"])

    def test_an_owner_row_beyond_the_first_2_mb_is_found_and_a_give_up_is_logged(self):
        self.turn("please build the thing", 'git commit -m "x"')
        big = tool_result("rbig", "t0", iso(self.t0 + 1.7))
        big["message"]["content"][0]["content"] = "x" * (3 << 20)
        self.rows.insert(3, big)
        self.flush()
        self.assertGreater(self.transcript.stat().st_size, gates.TAIL)
        self.stop()
        self.assertEqual(self.results(), ["missed"])
        with patch.object(gates, "TAIL_MAX", gates.TAIL):
            self.turn("please build the thing", 'git commit -m "x"')
            self.rows.insert(3, big)
            self.flush()
            self.stop()
        self.assertEqual(self.results(), ["missed", "error"])
        self.assertIn("no owner turn", self.rows_log()[-1]["reason"])

    def test_a_failed_commit_is_no_lasting_work(self):
        self.turn("please build the thing", "git commit -m x", ok=False)
        self.stop()
        self.assertEqual(self.results(), [])

    def test_cue_prompt_without_a_write_is_missed_and_a_plain_prompt_leaves_no_row(self):
        self.turn(CUE)
        self.stop()
        self.assertIn("reads like a decision", self.rows_log()[0]["reason"])
        self.turn("please run the tests")
        self.stop()
        self.assertEqual(self.results(), ["missed"])

    def test_a_memrove_write_in_the_turn_is_saved(self):
        for cmd in ('memrove remember "x" --kind lesson --why y --rests-on none', "memrove settle a b --keep", "memrove card --text z", 'memrove connect a b --how h --why w',
                    'memrove infer "c" --from a@1,b@2 --why w', "memrove proposals accept p1 --why mine", "memrove proposals reject p1 --why no"):
            self.turn(CUE, cmd)
            self.stop()
        self.assertEqual(self.results(), ["saved"] * 7)
        self.turn(CUE, 'memrove remember "x" --kind lesson --why y --rests-on none', ok=False)
        self.stop()
        self.assertEqual(self.last(), "missed")
        self.turn(CUE, 'memrove search "x"')
        self.stop()
        self.assertEqual(self.last(), "missed")

    def test_escape_is_logged_the_placeholder_is_no_escape(self):
        self.turn(CUE)
        self.rows += [assistant_text("t1", "Done. memrove: nothing lasting - a question, nothing was decided", iso(self.t0 + 2))]
        self.flush()
        self.stop()
        self.assertEqual((self.results(), self.rows_log()[0]["query"]), (["escape"], "a question, nothing was decided"))
        self.turn(CUE)
        self.rows += [assistant_text("t2", "memrove: nothing lasting - <reason>", iso(self.t0 + 2))]
        self.flush()
        self.stop()
        self.assertEqual(self.last(), "missed")

    def test_subagents_switches_and_no_boundary(self):
        self.turn(CUE)
        self.stop(agent_id="a1")
        for env in ({"MEMROVE_GATE_SAVE": "0"}, {"MEMROVE_GATES": "0"}, {"MEMROVE_INVOKED_BY": "x"}):
            with patch.dict(os.environ, env):
                self.stop()
        self.assertEqual(self.results(), [])
        self.transcript.write_text("")
        self.stop()
        self.assertEqual(self.results(), ["error"])


class SaveNudge(unittest.TestCase):
    """The save reminder reaches the agent before its final answer: a git commit gets PreToolUse context, a decision cue gets a UserPromptSubmit line."""
    def pre(self, cmd, **kw):
        import memrove_v3_jit as jit
        return jit.handle({"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": cmd}, "session_id": SID, **kw}, None)

    def ctx(self, out):
        return ((out or {}).get("hookSpecificOutput") or {}).get("additionalContext", "")

    def test_a_commit_gets_the_save_reminder_before_it_runs(self):
        for cmd in ('git commit -m "feat: x"', 'cd /repo && git add -A && git commit -qm "x"', "git -C /repo commit -m x"):
            text = self.ctx(self.pre(cmd))
            self.assertIn("memrove remember", text, cmd)
            self.assertIn("memrove: nothing lasting", text, cmd)
            self.assertNotIn("decision", ((self.pre(cmd) or {}).get("hookSpecificOutput") or {}).get("permissionDecision", ""), "a reminder, never a deny")

    def test_no_reminder_for_other_commands_subagents_or_switches(self):
        for cmd in ('grep "git commit" README.md', 'echo "git commit"', "git status"):
            self.assertNotIn("memrove remember", self.ctx(self.pre(cmd)), cmd)
        self.assertNotIn("memrove remember", self.ctx(self.pre('git commit -m x', agent_id="a1")))
        with patch.dict(os.environ, {"MEMROVE_GATE_SAVE": "0"}):
            self.assertNotIn("memrove remember", self.ctx(self.pre('git commit -m x')))

    def test_a_decision_cue_prompt_gets_the_line_and_a_plain_or_long_one_does_not(self):
        line = gates.cue_line(CUE)
        self.assertIn("memrove remember", line)
        self.assertIn("--user --quote", line)
        self.assertEqual(gates.cue_line("please run the tests"), "")
        self.assertEqual(gates.cue_line(CUE + " x" * 400), "")
        with patch.dict(os.environ, {"MEMROVE_GATE_SAVE": "0"}):
            self.assertEqual(gates.cue_line(CUE), "")

    def test_the_prompt_hook_adds_the_cue_line(self):
        payload = {"hook_event_name": "UserPromptSubmit", "session_id": SID, "prompt": CUE}
        self.assertIn("--user --quote", hook.pastref_line(payload) + hook.save_cue_line(payload))


class Doctor(unittest.TestCase):
    def test_g_save_line(self):
        import tempfile
        tmp, now = Path(tempfile.mkdtemp(prefix="v3-save-doc-", dir=os.environ.get("TMPDIR"))), 1_800_000_000
        (tmp / "gates.jsonl").write_text("".join(json.dumps({"ts": now - 86400, "gate": "save", "result": r}) + "\n" for r in ("saved", "saved", "escape", "missed", "error")))
        self.assertIn("G-save (7d): fires 4, saved 2, escapes 1, missed 1, errors 1", gates.doctor(tmp, now=now))


A = "Use zebrafish queue for ingestion pipeline"
B = "Backoff with jitter so retry storms never align"
WHY_A, WHY_B = "one queue feeds one worker so ordering holds", "clients that wait the same time retry together and amplify the storm"
HOW, WHYC = "both serialise contenders through one gate so order cannot fork", "design the retry path as a single gate too"


class Connect(Cli):
    def setUp(self):
        super().setUp()
        self.a = self.save(A, "--project", "alpha", "--why", WHY_A, "--rests-on", "none")[0]
        self.b = self.save(B, "--project", "beta", "--why", WHY_B, "--rests-on", "none")[0]

    def serve(self, *rids, session="s1"):
        for r in rids:
            self.cli("show", r, session=session)

    def connect(self, a=None, b=None, ok=True, session="s1", how=HOW, why=WHYC):
        p = self.cli("connect", a or self.a, b or self.b, "--how", how, "--why", why, ok=ok, session=session)
        return p.stdout.strip(), p

    def test_passes_across_projects_and_writes_the_record_with_two_edges(self):
        self.serve(self.a, self.b)
        c, _ = self.connect()
        r = self.payload(c)
        self.assertEqual((r["kind"], r["text"], r["why"], r.get("project")), ("connection", HOW, WHYC, None))
        self.assertEqual(c, connect.connection_id(self.a, self.b)[1])
        self.assertEqual(r["bundle"], sorted(f"{i}@{revise.sha_of(self.payload(i))}" for i in (self.a, self.b)))
        self.assertEqual(self.sql("SELECT dst, origin FROM graph_edges WHERE src=? AND type='rests_on' AND valid_to IS NULL ORDER BY dst", c), sorted([(self.a, "agent"), (self.b, "agent")]))
        self.assertEqual(len(self.sql("SELECT 1 FROM review_basis WHERE rid=?", c)), 2)
        self.assertTrue((self.vault / "notes/observed/connection" / (c.removeprefix("obs-") + ".md")).is_file())
        self.cli("sync")                                               # a sync indexes the same file and keeps the bundle
        self.assertEqual(self.payload(c)["bundle"], r["bundle"])

    def test_refused_when_an_end_was_not_served_and_nothing_is_saved(self):
        self.serve(self.a)
        p = self.cli("connect", self.a, self.b, "--how", HOW, "--why", WHYC, ok=False)
        self.assertIn("not served to this session", p.stderr)
        self.serve(self.b, session="another")                         # served to another session only
        self.assertIn("not served", self.cli("connect", self.a, self.b, "--how", HOW, "--why", WHYC, ok=False).stderr)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE json_extract(payload,'$.kind')='connection'"), [(0,)])
        self.assertFalse((self.vault / "notes/observed/connection").exists() and any((self.vault / "notes/observed/connection").iterdir()))

    def test_one_project_needs_two_different_topics(self):
        a2 = self.save("Warm the zebrafish cache nightly", "--project", "alpha", "--why", "x", "--rests-on", "none", "--topic", "ingest")[0]
        a3 = self.save("Shard the zebrafish queue per tenant", "--project", "alpha", "--why", "y", "--rests-on", "none", "--topic", "ingest")[0]
        a4 = self.save("Pin the dashboard colours", "--project", "alpha", "--why", "z", "--rests-on", "none", "--topic", "ui")[0]
        self.serve(self.a, a2, a3, a4)
        self.assertIn("has no topic", self.connect(self.a, a2, ok=False)[1].stderr)       # same project, no topic attach on one end
        self.assertIn("share a topic", self.connect(a2, a3, ok=False)[1].stderr)            # same project, same topic: a similarity
        c, _ = self.connect(a2, a4)                                                         # same project, different topics: passes
        self.assertEqual(self.payload(c)["kind"], "connection")

    def test_the_same_pair_twice_returns_exists(self):
        self.serve(self.a, self.b)
        c, _ = self.connect()
        d, p = self.connect(self.b, self.a, how="other words entirely")     # either order, other words: the same pair
        self.assertEqual(d, c)
        self.assertIn("(exists)", p.stderr)
        self.assertEqual(self.payload(c)["text"], HOW)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE json_extract(payload,'$.kind')='connection'"), [(1,)])

    def test_connect_on_a_changed_or_closed_pair_refreshes_it_and_only_an_unchanged_pair_exists(self):
        self.serve(self.a, self.b)
        c, _ = self.connect()
        self.assertIn("(exists)", self.connect()[1].stderr)                                  # unchanged: a no-op
        self.payload_set(self.a, text=A + " with a dead-letter queue")                       # an end changed since the connection was written
        p = self.cli("connect", self.a, self.b, "--how", "new words", "--why", WHYC, ok=False)
        self.assertIn("changed since you read it", p.stderr)                                 # not read again: refused, not "exists"
        self.serve(self.a)
        d, p = self.connect(how="both serialise contenders through one gate, whatever feeds it")
        self.assertEqual(d, c)
        self.assertIn("(refreshed)", p.stderr)
        r = self.payload(c)
        self.assertEqual((r["text"], r["bundle"]), ("both serialise contenders through one gate, whatever feeds it", sorted(f"{i}@{revise.sha_of(self.payload(i))}" for i in (self.a, self.b))))
        self.assertNotIn("an end changed", " ".join(json.loads(self.cli("show", self.b).stdout)["connections"]))             # no longer marked
        self.assertIn("(exists)", self.connect()[1].stderr)                                  # and unchanged again
        self.payload_set(c, status="retired", valid_to="2026-12-14")                         # closed: written again, live again
        e, p = self.connect(how="third wording of the shared gate")
        self.assertEqual((e, "(refreshed)" in p.stderr, self.payload(c)["status"], self.payload(c).get("valid_to")), (c, True, "active", None))
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE json_extract(payload,'$.kind')='connection'"), [(1,)])

    def test_the_basis_is_the_text_the_agent_was_shown(self):
        self.serve(self.a, self.b)
        self.payload_set(self.a, text=A + " with a dead-letter queue")                       # edited between its show and its connect
        c, _ = self.connect()
        shown = revise.sha_of({"text": A})
        self.assertIn(f"{self.a}@{shown}", self.payload(c)["bundle"])
        self.assertIn("an end changed", json.loads(self.cli("show", self.b).stdout)["connections"][0])
        self.assertIn((c, self.a), self.rows())                                              # and its review row is open at once

    def test_the_line_is_built_at_read_time_and_hides_or_marks(self):
        self.serve(self.a, self.b)
        c, _ = self.connect()
        line = f"connection ({min(self.a, self.b)} <-> {max(self.a, self.b)}; by claude-code): {HOW}"
        shown = lambda rid: json.loads(self.cli("show", rid).stdout).get("connections")
        self.assertEqual((shown(self.a), shown(self.b)), ([line], [line]))
        self.assertIn(("connection", c), [(r[0], r[1]) for r in self.sql("SELECT path, item_id FROM exposure WHERE path='connection'")])   # shown lines are logged as served
        self.payload_set(self.b, text=B + " and a ceiling")                                  # an end changed since the basis: marked
        self.assertIn("an end changed", shown(self.a)[0])
        self.payload_set(self.b, status="retired")                                           # an end retired: hidden from both
        self.assertEqual((shown(self.a), self.cli("show", c).returncode), (None, 0))
        edges = json.loads(self.cli("show", self.a).stdout).get("edges", [])
        self.assertFalse([e for e in edges if str(e["id"]).endswith(c)])                    # the rests_on edge does not print the connection's text under an end

    def test_show_of_the_connection_itself_follows_the_same_read_time_rule(self):
        self.serve(self.a, self.b)
        c, _ = self.connect()
        shown = lambda: json.loads(self.cli("show", c).stdout)
        self.assertEqual((shown()["text"], shown().get("connection_note")), (HOW, None))
        self.payload_set(self.b, text=B + " and a ceiling")           # an end changed: marked
        self.assertIn("an end changed", shown()["connection_note"])
        self.payload_set(self.b, status="retired")                     # an end retired: the connection's words are not printed
        out = shown()
        self.assertEqual((out["kind"], "text" not in out, "why" not in out), ("connection", True, True))
        self.assertIn("retired", out["hidden"])

    def test_a_reader_without_access_to_one_end_sees_no_line(self):
        self.serve(self.a, self.b)
        self.connect()
        state = str(self.state)
        self.assertEqual(len(connect.serve(state, [self.a], ok=lambda i: True)), 1)
        self.assertEqual(connect.serve(state, [self.a], ok=lambda i: i != self.b), [])
        self.assertEqual(connect.serve(state, [self.a], ok=lambda i: i not in (self.b, connect.connection_id(self.a, self.b)[1])), [])
        self.assertEqual(len(connect.serve(state, [self.a, self.b])), 1)                     # the pair on one page: one line, not two

    def test_brief_prints_the_line_under_the_decision_records(self):
        import memrove_v3_docsearch as ds
        self.serve(self.a, self.b)
        self.connect()
        recs = [f"{self.a} 2026-12-14 decision | {A}", f"{self.b} 2026-12-14 decision | {B}"]
        with patch.object(ds, "repos", return_value=[]), patch.object(ds, "_scored", return_value=([], ["zebrafish", "queue"])), patch.object(ds, "_records", return_value=recs):
            out = ds.brief(str(self.state), "zebrafish queue")   # the doc search is the real one over no repos; only the record lookup is fixed
        lines = [ln for ln in out.splitlines() if ln.startswith("connection (")]
        self.assertEqual(len(lines), 1)
        self.assertTrue(out.index("decision records:") < out.index(lines[0]))

    def test_at_most_two_lines_per_block(self):
        c2 = self.save("Gate the writer with a lease", "--project", "gamma", "--why", "q", "--rests-on", "none")[0]
        c3 = self.save("Gate the reader with a lease", "--project", "delta", "--why", "r", "--rests-on", "none")[0]
        self.serve(self.a, self.b, c2, c3)
        for other in (self.b, c2, c3):
            self.connect(self.a, other)
        self.assertEqual(len(connect.serve(str(self.state), [self.a])), 2)

    def test_remember_offers_at_most_three_other_project_candidates_and_serves_them(self):
        why = "retry storms amplify when clients backoff in lockstep without jitter"
        cands = [self.save(f"Lesson {i} about thundering herds", "--kind", "lesson", "--project", "beta", "--why", why + f" case{i}", "--rests-on", "none")[0] for i in range(4)]
        same = self.save("Same project lesson", "--kind", "lesson", "--project", "alpha", "--why", why + " again", "--rests-on", "none")[0]
        with sqlite3.connect(self.state / "memory.sqlite3") as db:                                   # a pool the size of a real store, so 5 records are not "common"
            for i in range(120):
                p = {"id": f"obs-fill{i:04d}", "kind": "lesson", "status": "active", "project": "beta", "why": f"unrelated mechanism number{i} for filler{i}", "text": "f"}
                db.execute("INSERT INTO records VALUES (?,?)", (p["id"], json.dumps(p)))
        new, p = self.save("Add jitter to the nightly sync", "--project", "alpha", "--why", "storms amplify because every client backoff stays in lockstep, jitter breaks it", "--rests-on", "none")
        listed = [ln.split()[1] for ln in p.stderr.splitlines() if ln.startswith("- obs-")]
        self.assertEqual(len(listed), 3)
        self.assertTrue(set(listed) <= set(cands))                                                   # other projects only: the same-project lesson is not offered
        self.assertNotIn(same, listed)
        self.assertIn("other project; judge it yourself", p.stderr)
        self.assertIn(f"memrove connect {new} <id>", p.stderr)
        got = {r[0] for r in self.sql("SELECT item_id FROM exposure WHERE path='candidate'")}
        self.assertEqual(got, {new, *listed})                                                        # logged as served, so connect can cite them without a show
        c, _ = self.connect(new, listed[0])
        self.assertEqual(self.payload(c)["kind"], "connection")
        none = self.save("Unrelated gardening note", "--project", "alpha", "--why", "plants need water", "--rests-on", "none")[1]
        self.assertNotIn("connection candidates", none.stderr)

    def test_doctor_line_counts_made_and_opened_in_another_session(self):
        self.serve(self.a, self.b)
        c, _ = self.connect()
        self.assertEqual(connect.doctor(str(self.state)), "connections (14d): made 1, opened or cited in another session 0")
        self.serve(self.a, session="s2")                                   # another session only sees the line under an end: a display, not an open
        self.assertIn("connections", json.loads(self.cli("show", self.a, session="s2").stdout))
        self.assertEqual(connect.doctor(str(self.state)), "connections (14d): made 1, opened or cited in another session 0")
        self.cli("show", c, session="s2")
        self.assertEqual(connect.doctor(str(self.state)), "connections (14d): made 1, opened or cited in another session 1")
        doc = json.loads(self.cli("doctor").stdout)
        self.assertIn("made 1", doc["connections"])
        self.assertTrue(any(line.startswith("G-save (7d)") for line in doc["use_gates"]))


if __name__ == "__main__":
    unittest.main()
