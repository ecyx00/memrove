#!/usr/bin/env python3
"""Trace lane: tool calls, results and subagent text of Claude Code transcripts. One fixture (main session, resumed copy, subagent file, split
call/result pair, planted secrets) and one test per audit break B1-B12 (docs/state/2026-12-06-state-audit-cluede-parts.md).
Record shapes copy a real Claude Code transcript (keys of user/assistant records, tool_use and tool_result blocks); the texts are neutral."""
import argparse
import contextlib
from datetime import datetime, timedelta, timezone
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'template/.claude/scripts'))
sys.dont_write_bytecode = True
import memrove_v3_chatlog as chatlog  # noqa: E402
import memrove_v3_trace as trace  # noqa: E402
from memrove_v3_frame import NOTICE  # noqa: E402

S1, S2 = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
ENV_SECRET, DUMP_SECRET, CAT_SECRET = "Zq9xPlantedEnvValue7731", "HunterTwoDumpValue5521", "Kd3xPlantedCatValue4410"   # no secret pattern matches these: only the whole-block rules keep them out
NOW = datetime.now(timezone.utc)


def ts(n=0, days=0):
    return (NOW - timedelta(days=days) + timedelta(seconds=n)).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def rec(kind, content, uuid, sid=S1, n=0, cwd=None, side=False, days=0):
    r = {"parentUuid": None, "isSidechain": side, "userType": "external", "entrypoint": "cli", "cwd": cwd, "sessionId": sid, "version": "2.1.0",
         "type": kind, "uuid": uuid, "timestamp": ts(n, days),
         "message": {"role": kind, "content": content} if kind == "user" else {"model": "claude-x", "role": "assistant", "content": content}}
    if cwd is None:
        del r["cwd"]
    return r


def call(tid, name, **inp):
    return [{"type": "tool_use", "id": tid, "name": name, "input": inp}]


def result(tid, text):
    return [{"type": "tool_result", "tool_use_id": tid, "content": text}]


class Fx(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name).resolve()
        self.home, self.state = self.base / "home", self.base / "state"
        self.proj = self.base / "work" / "proj"
        self.proj.mkdir(parents=True)
        self.pdir = self.home / ".claude/projects/-p"
        self.pdir.mkdir(parents=True)
        self.state.mkdir()
        self.cwd = str(self.proj)
        for patch in (mock.patch.object(trace, "_free", lambda s: 100 << 30), mock.patch.object(trace.Path, "home", lambda: self.home)):   # forget scans the home's transcripts
            patch.start()
            self.addCleanup(patch.stop)

    def write(self, rel, records, mode="w"):
        p = self.pdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, mode) as f:
            for r in records:
                f.write((r if isinstance(r, str) else json.dumps(r)) + "\n")
        return p

    def main_records(self):
        c = self.cwd
        return [rec("user", "please look for quokka things", "u1", n=0, cwd=c),
                rec("assistant", call("T1", "Bash", command="rg zebramarker src"), "a1", n=1, cwd=c),
                rec("user", result("T1", "src/a.py: zebramarker found"), "r1", n=2, cwd=c),
                rec("assistant", call("T2", "Read", file_path=f"{c}/.env"), "a2", n=3, cwd=c),
                rec("user", result("T2", f"BILLING_REF={ENV_SECRET}\nMODE=dev"), "r2", n=4, cwd=c),
                rec("assistant", call("T3", "Bash", command="env | sort"), "a3", n=5, cwd=c),
                rec("user", result("T3", f"HOME=/x\nSTRIPE_ACCOUNT_REF={DUMP_SECRET}"), "r3", n=6, cwd=c),
                rec("assistant", call("T4", "Bash", command="cat config/.env.local"), "a4", n=7, cwd=c),
                rec("user", result("T4", f"OTHER_REF={CAT_SECRET}"), "r4", n=8, cwd=c)]

    def sub_records(self, cwd=None, sid=S1):
        return [rec("user", "quokkaprompt do the thing", "s1", sid=sid, n=10, cwd=cwd, side=True),
                rec("assistant", [{"type": "text", "text": "quokkareply working"}], "s2", sid=sid, n=11, cwd=cwd, side=True),
                rec("assistant", call("T9", "Bash", command="ls subdir"), "s3", sid=sid, n=12, cwd=cwd, side=True),
                rec("user", result("T9", "subresultmarker"), "s4", sid=sid, n=13, cwd=cwd, side=True)]

    def fixture(self):
        self.main = self.write(f"{S1}.jsonl", self.main_records())
        self.write(f"{S2}.jsonl", [dict(r, sessionId=S2) for r in self.main_records()[:3]] + [
            rec("assistant", call("T20", "Bash", command="echo resumedonly"), "a20", sid=S2, n=20, cwd=self.cwd)])
        self.sub = self.write(f"{S1}/subagents/agent-a1.jsonl", self.sub_records(self.cwd))

    def sync(self, **kw):
        return trace.sync(self.state, home=self.home, **kw)

    def blocks(self, where="1", args=()):
        with contextlib.closing(sqlite3.connect(trace.db_path(self.state))) as db:
            return db.execute(f"SELECT b.id, b.uuid, b.part, b.sid, b.kind, b.tool, b.withheld, f.text FROM blocks b JOIN fts f ON f.rowid=b.id WHERE {where} ORDER BY b.id", args).fetchall()

    def find(self, q):
        return [b[0] for b in self.blocks("f.text LIKE ?", (f"%{q}%",))]

    def index_bytes(self):
        return b"".join(p.read_bytes() for p in trace.dir_of(self.state).glob("trace.sqlite3*"))


class Lane(Fx):
    def test_01_search_and_open_on_main_resumed_subagent_and_split_pair(self):
        self.main = self.write(f"{S1}.jsonl", self.main_records()[:2])           # the call arrives first ...
        self.assertEqual(self.sync()["blocks"], 1)
        self.write(f"{S1}.jsonl", self.main_records()[2:3], "a")                  # ... its result in a later batch
        self.fixture()
        res = self.sync()
        self.assertFalse(res["error"])
        out = trace.search(self.state, "zebramarker")
        self.assertIn("call Bash", out)
        self.assertIn("result Bash", out)                                          # the result took its tool from the call stored in an earlier sync
        self.assertEqual(len(out.splitlines()), 2, out)
        self.assertEqual(len(self.find("zebramarker")), 2)
        sub = trace.search(self.state, "quokkareply")
        self.assertIn("subagent", sub)
        self.assertIn(S1[:8], sub)                                                 # the subagent block carries its parent session, not "agent-a1"
        self.assertNotIn("quokka things", trace.search(self.state, "quokka"))      # main-session user text stays in the chat log only
        self.assertIn("resumedonly", trace.search(self.state, "resumedonly"))
        bid = self.find("subresultmarker")[0]
        self.assertIn("subresultmarker", trace.open_block(self.state, bid))
        with self.assertRaises(ValueError):
            trace.open_block(self.state, 99999)

    def test_03_planted_env_read_and_env_dump_leave_no_secret_in_the_index(self):
        self.fixture()
        self.sync()
        raw = self.index_bytes()
        self.assertEqual([raw.count(x.encode()) for x in (ENV_SECRET, DUMP_SECRET, CAT_SECRET)], [0, 0, 0])
        self.assertTrue(trace.dir_of(self.state).joinpath("trace.sqlite3").stat().st_size > 0)
        res = self.blocks("b.kind='result' AND b.tool IN ('Read','Bash')")
        self.assertIn(trace.STUB_SENSITIVE, [r[7] for r in res])
        self.assertEqual(trace.open_block(self.state, self.find(trace.STUB_SENSITIVE)[0]).splitlines()[-1], trace.STUB_SENSITIVE)  # --open never re-reads a withheld block
        self.assertEqual(trace.search(self.state, ENV_SECRET).count("t:"), 0)


class Audit(Fx):
    def test_b1_hard_forget_by_text_and_by_session_survives_resync_and_copies(self):
        self.fixture()
        self.sync()
        gone = self.find("zebramarker")
        self.assertEqual(trace.hide_text(self.state, ["zebramarker"]), 2)
        self.sync()
        self.os_touch(self.main)
        self.sync()
        self.assertEqual(self.find("zebramarker"), [])                           # the cursor row survives, and a re-read would meet the hidden keys
        with self.assertRaises(ValueError):
            trace.open_block(self.state, gone[0])
        n = trace.forget_session(self.state, S1)
        self.assertGreater(n, 0)
        self.assertEqual(self.blocks("b.sid=?", (S1,)), [])
        self.os_touch(self.sub)
        self.write(f"{S1}/subagents/agent-a1.jsonl", self.sub_records(self.cwd), "a")  # the session's file grows again: still never read
        self.sync()
        self.assertEqual(self.blocks("b.sid=?", (S1,)), [])
        self.assertEqual(self.find("subresultmarker"), [])

    def test_b1_hidden_keys_hold_when_a_file_is_read_again_from_zero(self):
        self.fixture()
        self.sync()
        trace.hide_text(self.state, ["zebramarker"])
        with contextlib.closing(sqlite3.connect(trace.db_path(self.state))) as db, db:
            db.execute("DELETE FROM files")                                        # what a rewritten transcript causes: every file is read from 0
        self.sync()
        self.assertEqual(self.find("zebramarker"), [])
        self.assertTrue(self.find("subresultmarker"))

    def os_touch(self, p):
        os.utime(p, (NOW.timestamp() + 5, NOW.timestamp() + 5))
        with open(p, "a") as f:   # a changed size makes the file pending again
            f.write("\n")

    def test_b2_failure_is_recorded_and_printed_never_a_silent_no_hits(self):
        self.fixture()
        with mock.patch.object(trace, "_free", lambda s: trace.FLOOR):             # the 2 GiB floor holds on every sync, not only on a backfill
            res = self.sync()
        self.assertIn("disk floor", res["error"])
        self.assertEqual(self.blocks(), [])
        self.assertIn("index stale", trace.search(self.state, "zebramarker"))
        self.assertIn("0 hits, index stale", trace.pointer(self.state, "zebramarker"))
        # a failure inside a file rolls the whole file back: no block without its cursor
        with mock.patch.object(trace, "redact", side_effect=[("x", 0), sqlite3.OperationalError("database or disk is full")]):
            res = self.sync()
        self.assertIn("disk is full", res["error"])
        self.assertEqual(self.blocks(), [])
        self.assertEqual(sqlite3.connect(trace.db_path(self.state)).execute("SELECT count(*) FROM files").fetchone()[0], 0)
        self.assertIn("disk is full", trace.pointer(self.state, "zebramarker"))
        self.assertEqual(self.sync()["error"], None)                                # retryable: the next sync indexes it all and clears the notice
        self.assertNotIn("stale", trace.search(self.state, "zebramarker"))
        # an unknown error is not swallowed: it propagates, and the reason is stored
        with mock.patch.object(trace, "_gate", side_effect=RuntimeError("boom")), self.assertRaises(RuntimeError):
            self.os_touch(self.main)
            self.sync()
        self.assertIn("boom", trace.pointer(self.state, "zebramarker"))

    def test_b3_a_record_in_two_files_is_one_block_and_forgetting_either_session_removes_it(self):
        self.fixture()
        self.sync()
        self.assertEqual(len(self.find("zebramarker")), 2)                         # 3 shared records (call, result) once, though S1 and S2 both hold them
        self.assertEqual(self.blocks("uuid='a1'")[0][3] in (S1, S2), True)
        trace.forget_session(self.state, S1)                                       # the winner may be the copy under S2: S1's copy of the text must go too
        self.assertEqual(self.find("zebramarker"), [])
        self.sync()
        self.assertEqual(self.find("zebramarker"), [])

    def test_b4_subagent_session_project_and_optout_come_from_the_parent(self):
        self.fixture()
        self.sync()
        self.assertEqual({b[3] for b in self.blocks("b.uuid LIKE 's%'")}, {S1})
        self.tearDownIndex()
        self.write(f"{S1}/subagents/agent-a1.jsonl", self.sub_records(None))      # no cwd in its records: the parent main file names the project
        self.sync()
        self.assertTrue(self.find("subresultmarker"))
        # a project that opted out: its subagent file has no cwd in its records, the parent main file knows it
        (self.proj / ".memrove").mkdir()
        (self.proj / ".memrove/no-memory").write_text("")
        self.tearDownIndex()
        self.write(f"{S1}/subagents/agent-a1.jsonl", self.sub_records(None))
        self.main = self.write(f"{S1}.jsonl", self.main_records())
        res = self.sync()
        self.assertEqual((res["blocks"], self.blocks()), (0, []))
        # no cwd anywhere: unknown means skip
        (self.proj / ".memrove/no-memory").unlink()
        self.tearDownIndex()
        for p in self.pdir.glob("*.jsonl"):
            p.unlink()
        self.write(f"{S1}/subagents/agent-a1.jsonl", self.sub_records(None))
        self.assertEqual(self.sync()["blocks"], 0)

    def tearDownIndex(self):
        import shutil
        shutil.rmtree(trace.dir_of(self.state), ignore_errors=True)

    def test_b5_result_of_a_sensitive_or_unknown_call_is_withheld_across_syncs(self):
        c = self.cwd
        self.write(f"{S1}.jsonl", self.main_records()[3:4])                       # the .env read call, synced alone
        self.sync()
        self.write(f"{S1}.jsonl", [rec("user", result("T2", f"BILLING_REF={ENV_SECRET}"), "r2", n=4, cwd=c),
                                   rec("user", result("TX", f"orphan {DUMP_SECRET}"), "r9", n=9, cwd=c)], "a")
        self.sync()
        raw = self.index_bytes()
        self.assertEqual((raw.count(ENV_SECRET.encode()), raw.count(DUMP_SECRET.encode())), (0, 0))
        self.assertEqual(sorted(b[7] for b in self.blocks("b.kind='result'")), sorted([trace.STUB_SENSITIVE, trace.STUB_UNKNOWN]))

    def test_b6_file_rewritten_in_place_is_read_again_from_the_start(self):
        c = self.cwd
        old = [rec("assistant", call("T1", "Bash", command="echo oldmarker"), "o1", n=1, cwd=c), rec("user", result("T1", "oldmarker"), "o2", n=2, cwd=c)]
        p = self.write(f"{S1}.jsonl", old)
        self.sync()
        size = p.stat().st_size
        first = rec("assistant", call("T1", "Bash", command="echo freshmarker"), "n1", n=1, cwd=c)
        first["pad"] = ""
        first["pad"] = "p" * (size - 1 - len(json.dumps(first)))              # the new first line ends exactly where the old content ended: a newline sits at the old offset
        new = [first, rec("assistant", call("T4", "Bash", command="echo grownmarker " + "x" * 200), "n3", n=3, cwd=c)]
        with open(p, "r+") as f:      # same inode, different content, longer than the old offset
            f.seek(0)
            f.truncate()
            f.write("\n".join(json.dumps(r) for r in new) + "\n")
        self.assertEqual(p.read_bytes()[size - 1:size], b"\n")
        self.assertGreater(p.stat().st_size, size)
        self.sync()
        self.assertTrue(self.find("freshmarker") and self.find("grownmarker"))

    def test_b7_rule_added_after_indexing_masks_old_rows_and_open(self):
        self.fixture()
        self.sync()
        word = "zebramarker"
        self.assertTrue(self.find(word))
        (self.state / "secret-patterns.txt").write_text(word + "\n")
        self.assertIn(trace.search(self.state, word).count("[REDACTED]"), (2,))   # a hit prints masked at once ...
        self.sync()                                                                # ... and the next sync masks the stored rows
        self.assertEqual(self.find(word), [])
        self.assertEqual(trace.search(self.state, word), "no trace block matches")

    def test_b8_secret_cut_by_the_cap_is_redacted_first(self):
        key = "sk-" + "a" * 40
        text = "x" * (trace.HEAD - 16) + " " + key + " " + "y" * 5000       # 10 characters of the key sit before the cut
        self.write(f"{S1}.jsonl", [rec("assistant", call("T1", "Bash", command="echo " + text), "b1", n=1, cwd=self.cwd)])
        self.sync()
        stored = self.blocks()[0][7]
        self.assertNotIn("sk-", stored)
        self.assertIn("omitted", stored)

    def test_b9_own_lock_and_cursor_store_the_chat_is_untouched(self):
        self.fixture()
        (self.state / "chatlog").mkdir()
        (self.state / "chatlog/cursors.json").write_text('{"x": 1}')
        with chatlog.lock(self.state) as got:                                      # the chat lock is held: trace sync does not wait for it
            self.assertTrue(got)
            self.assertGreater(self.sync()["blocks"], 0)
        self.assertEqual((self.state / "chatlog/cursors.json").read_text(), '{"x": 1}')
        with chatlog.lock(self.state, path=trace.dir_of(self.state) / "trace.lock"):  # a held trace lock: the sync steps aside, status stays untouched
            self.os_touch(self.main)
            res = self.sync()
        self.assertTrue(res["locked"])
        self.assertEqual(res["files"], 0)

    def test_b10_open_finds_a_moved_block_and_says_when_the_file_is_gone(self):
        self.fixture()
        self.sync()
        bid = self.find("zebramarker found")[0]
        with contextlib.closing(sqlite3.connect(trace.db_path(self.state))) as db:
            file = Path(db.execute("SELECT path FROM blocks WHERE id=?", (bid,)).fetchone()[0])   # the copy that won: S1 or S2
        lines = file.read_text().splitlines()
        lines.insert(2, json.dumps(rec("user", result("T1", "decoy"), "zz", sid=S1, n=99, cwd=self.cwd)))
        file.write_text("\n".join(lines) + "\n")                                 # the stored offset now points at a valid line with another uuid
        self.assertIn("zebramarker found", trace.open_block(self.state, bid))
        file.write_text("\n")                                                      # block no longer in the file
        self.assertIn("rewritten", trace.open_block(self.state, bid))
        file.unlink()
        self.assertIn("transcript file is gone", trace.open_block(self.state, bid))

    def test_b11_rows_of_a_deleted_transcript_live_until_the_retention_ends(self):
        c = self.cwd
        self.write("old.jsonl", [rec("assistant", call("T1", "Bash", command="echo oldrow"), "d1", n=1, cwd=c, days=trace.KEEP_DAYS + 5)])
        self.write("young.jsonl", [rec("assistant", call("T1", "Bash", command="echo youngrow"), "d2", n=1, cwd=c, days=10)])
        self.sync()
        for n in ("old", "young"):
            (self.pdir / f"{n}.jsonl").unlink()
        self.sync()
        self.assertEqual((self.find("oldrow"), len(self.find("youngrow"))), ([], 1))

    def test_b12_the_pointer_counts_what_the_search_can_show(self):
        self.fixture()
        self.sync()
        for q in ("zebramarker", "quokkareply", "resumedonly"):                    # the count is what the search lists
            n = len([ln for ln in trace.search(self.state, q, 50).splitlines() if ln.startswith("t:")])
            self.assertIn(f"trace: {n} hits in", trace.pointer(self.state, q))
        trace.hide_text(self.state, ["zebramarker"])
        self.assertEqual(trace.pointer(self.state, "zebramarker"), "")             # no hit, no mention that a forgotten block ever existed
        self.assertEqual(trace.pointer(self.state, "   "), "")


class Fixes(Fx):
    """Merge review fixes: the frame on trace output, redaction gaps, an opt-out after indexing, the pointer's budget."""
    PLANTED = ("GitCredPlanted11", "GhHostsPlanted22", "LowerVarPlanted33", "GrepHitPlanted44", "GrepToolPlanted55", "hunter2", "ShortJsonPlanted66", "SubAgentPlanted77")

    def secret_records(self):
        c = self.cwd
        pairs = [("Read", dict(file_path="/home/u/.git-credentials"), f"https://x:{self.PLANTED[0]}"),
                 ("Bash", dict(command="cat ~/.config/gh/hosts.yml"), f"github.com:\n  user: x\n  value: {self.PLANTED[1]}"),
                 ("Bash", dict(command='curl -H "x: $api_key" http://h'), f"echo {self.PLANTED[2]}"),
                 ("Bash", dict(command="rg -n PASSWORD ."), f'config.py:3: DB_PASS = "{self.PLANTED[3]}"'),
                 ("Grep", dict(pattern="password", path="."), f"app.py:9: pw = '{self.PLANTED[4]}'"),
                 ("Bash", dict(command="export DB_PASSWORD=hunter2 && ./run"), "started with DB_PASSWORD=hunter2"),
                 ("Bash", dict(command="./run"), f'{{"password": "{self.PLANTED[6]}"}}')]
        out = []
        for i, (tool, inp, res) in enumerate(pairs):
            out += [rec("assistant", call(f"K{i}", tool, **inp), f"ka{i}", n=i * 2, cwd=c), rec("user", result(f"K{i}", res), f"kr{i}", n=i * 2 + 1, cwd=c)]
        return out

    def test_redaction_gaps_leave_no_planted_secret_in_the_index_files(self):
        self.write(f"{S1}.jsonl", self.secret_records())
        self.write(f"{S1}/subagents/agent-a1.jsonl", [rec("assistant", [{"type": "text", "text": f"set API_TOKEN=ab then password: {self.PLANTED[7]}"}], "sa1", n=40, cwd=self.cwd, side=True)])
        self.sync()
        raw = self.index_bytes()
        self.assertEqual({w: raw.count(w.encode()) for w in self.PLANTED}, {w: 0 for w in self.PLANTED})
        self.assertGreaterEqual(len(self.blocks()), 14)                             # the calls themselves are indexed, only their secrets are not

    def test_no_memory_after_indexing_drops_the_rows_and_a_later_removal_brings_them_back(self):
        self.fixture()
        self.sync()
        self.assertTrue(self.find("zebramarker"))
        (self.proj / ".memrove").mkdir()
        (self.proj / ".memrove/no-memory").write_text("")
        self.sync()                                                                 # no transcript changed: the opt-out alone drops the rows
        self.assertEqual(self.blocks(), [])
        self.assertEqual(self.index_bytes().count(b"zebramarker"), 0)
        self.assertEqual(trace.pointer(self.state, "zebramarker"), "")
        (self.proj / ".memrove/no-memory").unlink()
        self.write(f"{S1}.jsonl", [rec("assistant", call("T7", "Bash", command="echo afterwards"), "a7", n=50, cwd=self.cwd)], "a")
        self.sync()
        self.assertTrue(self.find("zebramarker") and self.find("afterwards"))

    def test_pointer_connects_within_its_budget_and_closes_the_connection_on_every_path(self):
        self.fixture()
        self.sync()
        seen = []

        class Tracked(sqlite3.Connection):
            fail = False

            def execute(self, sql, *a):
                if self.fail and "count(*)" in sql:
                    raise sqlite3.OperationalError("interrupted")
                return super().execute(sql, *a)

            def close(self):
                self.closed = True
                super().close()

        real = sqlite3.connect

        def spy(path, **kw):
            seen.append((kw.get("timeout"), real(path, factory=Tracked, **kw)))
            return seen[-1][1]

        with mock.patch.object(trace.sqlite3, "connect", spy):
            self.assertIn("trace:", trace.pointer(self.state, "zebramarker"))
            Tracked.fail = True
            self.assertEqual(trace.pointer(self.state, "zebramarker"), "")
        self.assertTrue(all(t <= trace.POINTER_MS / 1000 for t, _ in seen), seen)   # the busy wait counts against the 50 ms
        self.assertEqual([getattr(c, "closed", False) for _, c in seen], [True, True])


class CliFrame(Fx):
    """`memrove trace` prints stored text: framed on a pipe like search and show; `--sync` prints a status line and stays plain."""

    def cli(self, *a):
        spec = importlib.util.spec_from_file_location("memrove_cli_f", ROOT / "scripts/memrove_v3.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        vault = self.base / "vault"
        vault.mkdir(exist_ok=True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.dict(os.environ, {"MEMROVE_READER": "local"}):
            code = cli.main(["--vault", str(vault), "--state", str(self.state), *a])
        return code, out.getvalue()

    def test_trace_query_and_open_are_framed_and_sync_is_not(self):
        self.fixture()
        with mock.patch.object(trace.Path, "home", lambda: self.home):
            code, status = self.cli("trace", "--sync")
        self.assertEqual(code, 0)
        self.assertNotIn("memrove-data", status)
        for argv, needle in ((("trace", "zebramarker"), "zebramarker"), (("trace", "--open", str(self.find("zebramarker found")[0])), "zebramarker found")):
            code, out = self.cli(*argv)
            lines = out.splitlines()
            nonce = re.fullmatch(r"<<memrove-data ([0-9a-f]{16})>>", lines[1])[1]
            self.assertEqual((code, lines[0], lines[-1]), (0, NOTICE, f"<</memrove-data {nonce}>>"), out)
            self.assertIn(needle, "\n".join(lines[2:-1]))


class Round2(Fx):
    """Merge review round 2: pointer on a damaged db, lock probe, flags with a space, and audit D1-D7."""

    def test_pointer_gives_no_line_on_a_damaged_index(self):
        self.fixture()
        self.sync()
        trace.db_path(self.state).write_bytes(b"this is not a database" * 100)
        for ext in ("-wal", "-shm"):
            trace.db_path(self.state).with_name("trace.sqlite3" + ext).unlink(missing_ok=True)
        self.assertEqual(trace.pointer(self.state, "zebramarker"), "")

    def test_a_held_lock_ends_sync_and_spawn_before_any_transcript_is_listed(self):
        self.fixture()
        self.sync()
        with chatlog.lock(self.state, path=trace.dir_of(self.state) / "trace.lock"), \
                mock.patch.object(trace, "transcripts", side_effect=AssertionError("listed the transcripts")), mock.patch("subprocess.Popen") as popen:
            res = self.sync()
            self.assertEqual((res["locked"], res["files"]), (True, 0))
            self.assertIsNone(trace.spawn(self.state))
            popen.assert_not_called()
        with mock.patch("subprocess.Popen") as popen:
            trace.spawn(self.state)
            popen.assert_called_once()

    def test_a_forget_alone_makes_the_index_but_not_the_worker(self):
        trace.forget_session(self.state, S1)
        self.assertTrue(trace.db_path(self.state).exists())
        with mock.patch("subprocess.Popen") as popen:
            self.assertIsNone(trace.spawn(self.state))
            popen.assert_not_called()

    def test_values_after_a_space_are_masked_and_ordinary_flags_are_not(self):
        c = self.cwd
        cmds = ["mysql --password hunter21 -h db", "sshpass -p hunter22 ssh host", 'tool --api-key "two words" go', "mkdir -p keepme/dir", "ls --all keepme2"]
        self.write(f"{S1}.jsonl", [rec("assistant", call(f"F{i}", "Bash", command=cmd), f"f{i}", n=i, cwd=c) for i, cmd in enumerate(cmds)])
        self.sync()
        raw = self.index_bytes()
        self.assertEqual([raw.count(w) for w in (b"hunter21", b"hunter22", b"two words")], [0, 0, 0])
        self.assertTrue(self.find("keepme/dir") and self.find("keepme2"))

    def test_d1_text_forget_holds_for_blocks_indexed_later(self):
        self.fixture()
        self.sync()
        self.assertEqual(trace.hide_text(self.state, ["zebramarker"]), 2)
        c = self.cwd
        self.write(f"{S1}.jsonl", [rec("assistant", call("T5", "Bash", command="rg zebramarker src"), "a5", n=30, cwd=c),
                                   rec("user", result("T5", "src/b.py: zebramarker again"), "r5", n=31, cwd=c),
                                   rec("assistant", call("T6", "Bash", command="echo stillhere"), "a6", n=32, cwd=c)], "a")
        self.sync()
        self.assertEqual((self.find("zebramarker"), len(self.find("stillhere"))), ([], 1))

    def test_d2_forgets_made_before_the_index_existed_hold_for_the_first_sync(self):
        self.fixture()
        trace.hide_text(self.state, ["resumedonly"])                               # no index yet: this one makes it
        trace.forget_session(self.state, S1)
        self.sync()
        self.assertEqual((self.blocks("b.sid=?", (S1,)), self.find("resumedonly")), ([], []))

    def test_d3_a_forgotten_sessions_unread_records_stay_out_through_a_resumed_copy(self):
        c = self.cwd
        self.write(f"{S1}.jsonl", [rec("assistant", call("T6", "Bash", command="echo lateS1marker"), "a6", n=40, cwd=c)])   # never synced
        self.write(f"{S2}.jsonl", [rec("assistant", call("T6", "Bash", command="echo lateS1marker"), "a6", sid=S2, n=40, cwd=c),
                                   rec("assistant", call("T7", "Bash", command="echo ownS2marker"), "b7", sid=S2, n=41, cwd=c)])
        trace.forget_session(self.state, S1)
        self.sync()
        self.assertEqual((self.find("lateS1marker"), len(self.find("ownS2marker"))), ([], 1))

    def test_d3b_a_record_a_forgotten_session_gets_after_the_forget_stays_out_through_a_newer_copy(self):
        c = self.cwd
        self.fixture()
        self.sync()
        trace.forget_session(self.state, S1)
        late = rec("assistant", call("T8", "Bash", command="echo afterforgetmarker"), "a8", n=50, cwd=c)
        self.write(f"{S1}.jsonl", [late], "a")                                       # the forgotten session keeps writing
        p2 = self.write(f"{S2}.jsonl", [dict(late, sessionId=S2)], "a")               # and S2 resumes it later: newer file, read first
        os.utime(p2, (NOW.timestamp() + 60, NOW.timestamp() + 60))
        self.sync()
        self.assertEqual((self.find("afterforgetmarker"), len(self.find("resumedonly"))), ([], 1))

    def test_d3b_a_busy_lock_at_the_prepass_stops_the_pass_instead_of_reading_the_copy(self):
        c = self.cwd
        self.fixture()
        self.sync()
        trace.forget_session(self.state, S1)
        late = rec("assistant", call("T8", "Bash", command="echo afterforgetmarker"), "a8", n=50, cwd=c)
        self.write(f"{S1}.jsonl", [late], "a")
        p2 = self.write(f"{S2}.jsonl", [dict(late, sessionId=S2)], "a")
        os.utime(p2, (NOW.timestamp() + 60, NOW.timestamp() + 60))
        real, calls = chatlog.lock, []

        @contextlib.contextmanager
        def busy_at_prepass(*a, **kw):   # 1st call: the sync's head, 2nd: the pre-pass
            calls.append(1)
            if len(calls) == 2:
                yield False
            else:
                with real(*a, **kw) as got:
                    yield got
        with mock.patch.object(chatlog, "lock", busy_at_prepass):
            self.assertTrue(self.sync()["locked"])
        self.sync()
        self.assertEqual(self.find("afterforgetmarker"), [])

    def test_hidden_text_hashes_are_salted_per_index(self):
        self.fixture()
        self.sync()
        trace.hide_text(self.state, ["zebramarker"])
        import hashlib
        with contextlib.closing(sqlite3.connect(trace.db_path(self.state))) as db:
            [(h,)], [(salt,)] = db.execute("SELECT h FROM hidden_text").fetchall(), db.execute("SELECT v FROM meta WHERE k='salt'").fetchall()
        self.assertEqual(len(salt), 32)
        self.assertNotEqual(h, hashlib.sha256(b"zebramarker").hexdigest())
        self.assertEqual(h, hashlib.sha256((salt + "zebramarker").encode()).hexdigest())

    def test_d4_an_index_that_stopped_syncing_says_when_it_last_ran(self):
        self.fixture()
        self.sync()
        with contextlib.closing(sqlite3.connect(trace.db_path(self.state))) as db, db:
            db.execute("UPDATE status SET ok_at='2026-11-01T00:00:00+00:00'")
        self.assertIn("2026-11-01", trace.search(self.state, "zebramarker"))
        self.assertIn("2026-11-01", trace.pointer(self.state, "zebramarker"))

    def test_d5_an_unreadable_transcript_is_read_again_when_it_turns_readable(self):
        self.fixture()
        os.chmod(self.sub, 0)
        try:
            self.sync()
        finally:
            os.chmod(self.sub, 0o644)
        self.assertEqual(self.find("subresultmarker"), [])
        self.sync()                                                                 # the file did not change: only the retry finds it
        self.assertTrue(self.find("subresultmarker"))

    def test_d6_a_busy_lane_never_aborts_a_hard_forget_and_the_forget_is_applied_later(self):
        import memrove_core as core
        import memrove_v3_chatsearch as cs
        import memrove_v3_ideacards as ic
        text = "the vault password is swordfish-42"
        self.write(f"{S1}.jsonl", [rec("assistant", call("T1", "Bash", command="echo the vault password is swordfish-42"), "a1", n=1, cwd=self.cwd)])
        self.sync()
        self.assertTrue(self.find("swordfish"))
        (self.base / "v").mkdir()
        c = core.Core(self.base / "v", self.state)
        rid = c.ingest({"kind": "lesson", "text": text.title(), "why": "w"})[0]["id"]
        ids = [m["i"] for m in chatlog.append(self.state, [{"kind": "user", "text": text, "date": "2026-10-07T10:00:00+00:00"}])]
        cs.sync(str(self.state))
        cdb = ic.connect(self.state)
        cdb.execute("INSERT INTO cards(id,card) VALUES (?,?)", (ids[0], "card"))
        cdb.execute("INSERT INTO cards_fts(rowid,card,topics,project) VALUES (?,?,?,?)", (ids[0], "card", "", ""))
        cdb.commit()
        cdb.close()
        holder = sqlite3.connect(trace.db_path(self.state), isolation_level=None)   # a sync mid-file: the write transaction is open
        holder.execute("BEGIN IMMEDIATE")
        real = sqlite3.connect
        try:
            with mock.patch.object(trace.sqlite3, "connect", lambda p, **kw: real(p, **{**kw, "timeout": 0.3})):   # stands for the 30 s busy wait
                r = c.forget(rid, "hard")
        finally:
            holder.execute("ROLLBACK")
            holder.close()
        self.assertEqual(r["deleted"]["hidden"]["trace"], "queued")
        cdb = ic.connect(self.state)
        self.assertEqual(cdb.execute("SELECT count(*) FROM cards WHERE id=?", (ids[0],)).fetchone()[0], 0)   # the steps after the trace lane ran
        self.assertTrue((trace.dir_of(self.state) / "forget-pending.jsonl").exists())
        self.assertTrue(self.find("swordfish"))
        self.sync()                                                                 # the next sync applies the queue first
        self.assertEqual(self.find("swordfish"), [])
        self.assertFalse(list(trace.dir_of(self.state).glob("forget-pending.*")))

    def test_a_queued_forget_the_db_still_refuses_goes_back_to_the_queue(self):
        self.fixture()
        self.sync()
        trace.queue_forget(self.state, {"needles": ["zebramarker"]})
        with mock.patch.object(trace, "_forget_hashes", side_effect=sqlite3.OperationalError("database is locked")):
            self.sync()
        pending = trace.dir_of(self.state) / "forget-pending.jsonl"
        item = json.loads(pending.read_text())
        self.assertEqual(sorted(item), ["hashes", "salt"])  # the queue keeps salted hashes, never the text
        self.assertNotIn("zebramarker", pending.read_text())
        self.assertTrue(self.find("zebramarker"))
        self.sync()
        self.assertEqual((self.find("zebramarker"), list(trace.dir_of(self.state).glob("forget-pending.*"))), ([], []))

    def test_d7_a_forget_leaves_no_trace_of_the_text_in_the_index_files(self):
        self.fixture()
        self.sync()
        trace.hide_text(self.state, ["zebramarker"])
        self.assertEqual(self.index_bytes().count(b"zebramarker"), 0)
        trace.forget_session(self.state, S2)
        self.assertEqual(self.index_bytes().count(b"resumedonly"), 0)


class SearchOutput(Fx):
    """Item 4: `memrove search` prints at most one extra line, and none without an index."""
    QUERIES = ["zebramarker", "quokkareply", "importer", "resumedonly", "nothingmatches"]

    def run_search(self, q):
        spec = importlib.util.spec_from_file_location("memrove_cli_t", ROOT / "scripts/memrove_v3.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        args = argparse.Namespace(json=False, records=False, query=q, since=None, until=None, history=False, limit=None, visible=None, source=None, as_of=None, compact=False)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(cli, "_expose"), mock.patch.dict(os.environ, {"MEMROVE_DOC_REPOS": ""}):
            cli.cmd_search(args, argparse.Namespace(state=self.state))
        return out.getvalue()

    def test_search_grows_by_at_most_one_line(self):
        chatlog.append(self.state, [{"kind": "user", "text": f"the importer broke on {w}", "date": "2026-12-01T10:00:00"} for w in ("zebramarker", "quokkareply")])
        self.fixture()
        before = {q: self.run_search(q) for q in self.QUERIES}
        self.sync()
        rows = []
        for q in self.QUERIES:
            after = self.run_search(q)
            added = after[len(before[q]):] if after.startswith(before[q]) else None
            self.assertIsNotNone(added, q)                                         # the search text itself is unchanged
            self.assertLessEqual(len(added.splitlines()), 1, q)
            rows.append((q, len(before[q].encode()), len(after.encode()), len(added.splitlines())))
        print("\nsearch bytes before/after:", rows)
        self.assertEqual(sum(r[3] for r in rows), 3)                               # the three queries with trace hits got the pointer




class MaskSpeed(unittest.TestCase):
    def test_long_line_masks_in_linear_time(self):
        # review round 3: an unbounded lazy span made FLAG_P/DUMP quadratic on one long line (80 KB took 9 s)
        import time
        for word in ("zip ", "grep "):
            line = word * 40000
            t0 = time.monotonic()
            trace.FLAG_P.sub("x", line)
            trace.DUMP.search(line)
            self.assertLess(time.monotonic() - t0, 3.0)
        self.assertTrue(trace.DUMP.search("rg -n PASSWORD ."))
        self.assertIn("-p ***", trace.FLAG_P.sub(lambda m: m.group(1) + "***", "sshpass -p hunter2 ssh x"))


if __name__ == "__main__":
    unittest.main()
