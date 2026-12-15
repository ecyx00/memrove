#!/usr/bin/env python3
"""Parts D and E of the model-written-memory design: the catch-up night (stamp, lock, entry), the launchd plist the installer writes, and the
code-only first-install history import (marker, per-source status, no model call)."""
import importlib.util
import io
import json
import os
import plistlib
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "template/.claude/scripts"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(SCRIPTS))
sys.dont_write_bytecode = True
os.environ.setdefault("MEMROVE_NO_LLM", "1")
import install_v3  # noqa: E402
import memrove_core as core  # noqa: E402
import memrove_v3_chatlog as chatlog  # noqa: E402
import memrove_v3_chattree as chattree  # noqa: E402
import memrove_v3_history as history  # noqa: E402
import memrove_v3_llm as llm  # noqa: E402
import memrove_v3_night as night  # noqa: E402

DAY = "2026-10-07"
TODAY = date(2026, 12, 14)


def cli_module():
    spec = importlib.util.spec_from_file_location("memrove_cli_night", ROOT / "scripts/memrove_v3.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="v3-night-")
        self.addCleanup(tmp.cleanup)
        self.t = Path(tmp.name).resolve()
        self.vault, self.state, self.home = self.t / "vault", self.t / "state", self.t / "home"
        for p in (self.vault, self.state, self.home):
            p.mkdir()


class CatchUpEntryTest(Base):
    def entry(self, **kw):
        return night.catch_up(self.vault, self.state, now=kw.pop("now", time.time()), today=TODAY, run=kw.pop("run"), **kw)

    def stamp(self, day, age_h):
        night._write(self.state / "night-done.json", {"day": day, "at": time.time() - age_h * 3600})

    def test_fresh_stamp_exits_without_running(self):
        self.stamp("2026-12-10", 5)   # days are missed, but the last night is only 5 hours old
        ran = []
        self.assertEqual(self.entry(run=lambda d: ran.append(d) or True), [])
        self.assertEqual(ran, [])

    def test_a_hook_event_under_30_minutes_old_exits(self):
        self.stamp("2026-12-01", 30)
        (self.state / "hook-queue").mkdir()
        (self.state / "hook-queue/e.json").write_text("{}")
        ran = []
        self.assertEqual(self.entry(run=lambda d: ran.append(d) or True), [])
        old = time.time() - 31 * 60
        os.utime(self.state / "hook-queue/e.json", (old, old))
        self.assertEqual(self.entry(run=lambda d: ran.append(d) or True), [("2026-12-02", True), ("2026-12-03", True), ("2026-12-04", True)])

    def test_missed_days_are_at_most_three_oldest_first_and_stop_at_a_failure(self):
        self.stamp("2026-12-01", 30)   # 12 days missed: the three after the stamp (the stamp only ever moves to the next day)
        ran = []
        self.assertEqual([d for d, _ in self.entry(run=lambda d: ran.append(d) or True)], ["2026-12-02", "2026-12-03", "2026-12-04"])
        self.assertEqual(self.entry(run=lambda d: False), [("2026-12-02", False)])   # a failed day: the later ones are not tried
        self.stamp("2026-12-12", 30)
        self.assertEqual([d for d, _ in self.entry(run=lambda d: True)], ["2026-12-13"])
        self.stamp("2026-12-13", 30)   # nothing missed although the stamp is old
        self.assertEqual(self.entry(run=lambda d: True), [])

    def test_a_day_that_keeps_failing_is_retried_every_six_hours_not_every_hour(self):
        self.stamp("2026-12-10", 30)
        now, calls = time.time(), []
        fail = lambda d: calls.append(d) or False
        for i in range(3):   # three failures of the same day, an hour apart
            self.assertEqual(self.entry(run=fail, now=now + i * 3600), [("2026-12-11", False)])
        self.assertEqual(self.entry(run=fail, now=now + 3 * 3600 + 60), [])   # the fourth hour: backed off
        self.assertEqual(len(calls), 3)
        self.assertEqual(self.entry(run=fail, now=now + 2 * 3600 + 6 * 3600 + 60), [("2026-12-11", False)])   # six hours after the last failure
        self.assertEqual(len(calls), 4)
        self.assertEqual(self.entry(run=lambda d: True, now=now + 20 * 3600), [("2026-12-11", True), ("2026-12-12", True), ("2026-12-13", True)])
        self.assertFalse((self.state / "night-retry.json").exists())   # a success clears it

    def test_a_timeout_is_a_failed_night_not_a_traceback(self):
        with mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired("x", 1)), redirect_stderr(io.StringIO()):
            self.assertFalse(night._reflect(self.vault, self.state, "2026-12-13"))

    def test_no_stamp_audits_yesterday_only(self):
        self.assertEqual(self.entry(run=lambda d: True), [("2026-12-13", True)])

    def test_main_runs_nothing_on_a_fresh_stamp(self):
        night.write_stamp(self.state, "2026-01-01")
        with mock.patch.object(night, "_reflect") as r, redirect_stdout(io.StringIO()):
            self.assertEqual(night.main(["--vault", str(self.vault), "--state", str(self.state)]), 0)
        r.assert_not_called()


class ReflectStampTest(Base):
    """cmd_reflect is the stamp's writer and the lock's taker (a manual run and the entry both go through it)."""
    def setUp(self):
        super().setUp()
        (self.t / "v").mkdir()
        chatlog.append(self.state, [{"kind": "user", "text": "ok. keep the store in sqlite thanks", "date": DAY + "T10:00:00+00:00", "src": "claude", "k": "c:1"}])
        c = core.Core(self.t / "v", self.state)
        rid = c.ingest({"kind": "decision", "text": "store is sqlite", "why": "w", "valid_from": DAY})[0]["id"]
        c._patch(rid, "test", egress="external_ok")
        self.cli = cli_module()
        self.argv = ["--vault", str(self.t / "v"), "--state", str(self.state), "reflect", "--apply", "--day", DAY]

    def run_reflect(self, runner, argv=None):
        (self.state / "reflect-usage.json").unlink(missing_ok=True)
        with mock.patch.dict(os.environ, {"MEMROVE_READER": "local"}), mock.patch.object(llm, "disabled", return_value=False), \
                mock.patch.object(llm, "RUNNER", runner), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return self.cli.main(argv or self.argv)

    def test_a_failed_night_writes_no_stamp_and_a_completed_one_does(self):
        self.assertEqual(self.run_reflect(lambda s, p, vault=None: (None, 0.0, "claude-cli-missing")), 0)   # exit 0, every call failed
        self.assertIsNone(night.read_stamp(self.state))
        self.assertEqual(self.run_reflect(lambda s, p, vault=None: ('{"duplicates":[],"stale":[]}', 0.0, None)), 0)
        self.assertEqual(night.read_stamp(self.state)["day"], DAY)

    def test_a_project_scoped_or_dry_run_is_not_a_night(self):
        ok = lambda s, p, vault=None: ('{"duplicates":[],"stale":[]}', 0.0, None)
        self.run_reflect(ok, self.argv + ["--project", "alpha"])
        self.run_reflect(ok, [a for a in self.argv if a != "--apply"])
        self.assertIsNone(night.read_stamp(self.state))

    def test_a_manual_reflect_is_refused_while_the_entry_holds_the_lock(self):
        ran = []
        with night.lock(self.state) as got:
            self.assertTrue(got)
            with self.assertRaises(SystemExit) as e:
                self.run_reflect(lambda s, p, vault=None: ran.append(1) or ('{"duplicates":[],"stale":[]}', 0.0, None))
            self.assertIn("another night is running", str(e.exception))
            with night.lock(self.state) as second:
                self.assertFalse(second)
        self.assertEqual((ran, night.read_stamp(self.state)), ([], None))
        self.assertEqual(self.run_reflect(lambda s, p, vault=None: ('{"duplicates":[],"stale":[]}', 0.0, None)), 0)   # released: the next run goes

    def test_a_run_of_today_writes_no_stamp(self):   # diff-review-31: a manual run of today never ends the day's catch-up
        self.assertFalse(night.write_stamp(self.state, time.strftime("%Y-%m-%d")))
        self.assertIsNone(night.read_stamp(self.state))

    def test_the_stamp_only_moves_to_the_next_day(self):
        self.assertTrue(night.write_stamp(self.state, "2026-12-05"))   # no stamp yet: any finished day
        self.assertFalse(night.write_stamp(self.state, "2026-12-12"))   # a manual run of a later day must not mark 06..11 done
        self.assertFalse(night.write_stamp(self.state, "2026-12-03"))
        self.assertEqual(night.read_stamp(self.state)["day"], "2026-12-05")
        self.assertTrue(night.write_stamp(self.state, "2026-12-06"))
        self.assertTrue(night.write_stamp(self.state, "2026-12-09", "2026-12-07"))   # `--day 12-07 --until 12-09` is the next three days
        self.assertEqual(night.read_stamp(self.state)["day"], "2026-12-09")

    def test_a_partial_night_is_not_stamped(self):
        calls = []

        def partial(s, p, vault=None):   # the first model call answers, every later one fails
            calls.append(1)
            return ('{"duplicates":[],"stale":[]}', 0.0, None) if len(calls) == 1 else (None, 0.0, "claude-cli-missing")
        self.run_reflect(partial)
        self.assertGreater(len(calls), 1)
        self.assertIsNone(night.read_stamp(self.state))

    def test_a_t3_or_revise_error_is_not_a_completed_night(self):
        import memrove_v3_propose as propose
        import memrove_v3_revise as revise
        ok = lambda s, p, vault=None: ('{"duplicates":[],"stale":[]}', 0.0, None)
        with mock.patch.object(propose, "night", side_effect=RuntimeError("t3 broke")):
            self.run_reflect(ok)
        self.assertIsNone(night.read_stamp(self.state))
        with mock.patch.object(revise, "scan", side_effect=RuntimeError("revise broke")):
            self.run_reflect(ok)
        self.assertIsNone(night.read_stamp(self.state))

    def test_an_empty_day_counts_only_once_the_chat_log_holds_a_later_day(self):   # an ingest that lags must retry the day
        ok = lambda s, p, vault=None: ('{"duplicates":[],"stale":[]}', 0.0, None)
        argv = self.argv[:-1] + ["2026-10-08"]
        self.run_reflect(ok, argv)
        self.assertIsNone(night.read_stamp(self.state))   # newest chat log day is 10-07: nothing newer than 10-08 yet
        chatlog.append(self.state, [{"kind": "user", "text": "a later day", "date": "2026-10-09T10:00:00+00:00", "src": "claude", "k": "c:9"}])
        self.run_reflect(ok, argv)
        self.assertEqual(night.read_stamp(self.state)["day"], "2026-10-08")


class FirstInstallOnlyTest(Base):
    def test_an_upgrade_install_queues_no_history_import(self):   # diff-review-31: an upgrade never starts a full import
        env = dict(os.environ, HOME=str(self.home), MEMROVE_NO_LLM="1")
        cmd = [sys.executable, str(ROOT / "scripts/install_v3.py"), "--vault", str(self.vault), "--state", str(self.state)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        req = self.state / history.REQUEST
        self.assertTrue(req.exists())
        req.unlink()
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(req.exists())


class EntryOnInstalledVaultTest(Base):
    def test_the_installed_entry_runs_reflect_and_stamps_a_completed_night(self):   # real path: install, then the file launchd runs, a subprocess CLI
        env = dict(os.environ, HOME=str(self.home), MEMROVE_NO_LLM="1", MEMROVE_READER="local")
        r = subprocess.run([sys.executable, str(ROOT / "scripts/install_v3.py"), "--vault", str(self.vault), "--state", str(self.state)], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        chatlog.append(self.state, [{"kind": "user", "text": "today", "date": date.today().isoformat() + "T01:00:00+00:00", "src": "claude", "k": "c:1"}])   # the ingest has caught up past yesterday
        r = subprocess.run([sys.executable, str(self.vault / ".claude/scripts/memrove_v3_night.py"), "--vault", str(self.vault), "--state", str(self.state)],
                           env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        yesterday = (date.today() - timedelta(days=1)).isoformat()
        self.assertEqual((json.loads(r.stdout)["ran"], night.read_stamp(self.state)["day"]), ([{"day": yesterday, "ok": True}], yesterday))   # yesterday has no messages but today has: nothing to audit is a completed night
        again = subprocess.run([sys.executable, str(self.vault / ".claude/scripts/memrove_v3_night.py"), "--vault", str(self.vault), "--state", str(self.state)],
                               env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(json.loads(again.stdout)["ran"], [])   # the stamp is fresh now


class LaunchAgentTest(Base):
    def test_plist_has_label_interval_runatload_reader_and_backs_up_an_existing_file(self):
        agents = self.home / "Library/LaunchAgents"
        agents.mkdir(parents=True)
        mine = agents / "com.memrove.reflect.plist"
        mine.write_bytes(b"hand made")
        out = install_v3.install_launch_agent(self.vault, self.state, agents, today="2026-12-14")
        self.assertEqual((out["status"], Path(out["backup"]).read_bytes()), ("written", b"hand made"))
        self.assertEqual(Path(out["backup"]).name, "com.memrove.reflect.plist.bak-2026-12-14")
        p = plistlib.loads(mine.read_bytes())
        self.assertEqual((p["Label"], p["StartInterval"], p["RunAtLoad"], p["EnvironmentVariables"]["MEMROVE_READER"]), ("com.memrove.reflect", 3600, True, "local"))
        self.assertEqual(p["ProgramArguments"][1:], [str(self.vault.resolve() / ".claude/scripts/memrove_v3_night.py"), "--vault", str(self.vault.resolve()), "--state", str(self.state.resolve())])
        again = install_v3.install_launch_agent(self.vault, self.state, agents, today="2026-12-14")   # same file: no new backup, the first one survives
        self.assertEqual((again["status"], "backup" in again, Path(out["backup"]).read_bytes()), ("unchanged", False, b"hand made"))

    @unittest.skipUnless(sys.platform == "darwin", "the flag is macOS only")
    def test_the_flag_writes_into_the_home_it_runs_under_and_nothing_without_it(self):
        env = dict(os.environ, HOME=str(self.home))
        plist = self.home / "Library/LaunchAgents/com.memrove.reflect.plist"
        args = [sys.executable, str(ROOT / "scripts/install_v3.py"), "--vault", str(self.vault), "--state", str(self.state)]
        self.assertEqual(subprocess.run(args, env=env, capture_output=True, text=True).returncode, 0)
        self.assertFalse(plist.exists())
        r = subprocess.run(args + ["--launch-agent"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(plistlib.loads(plist.read_bytes())["StartInterval"], 3600)
        self.assertIn("launchctl bootstrap", json.loads(r.stdout)["launch_agent"]["load_with"])   # printed for the owner, never run


def claude_line(kind, minute, text, cwd):
    t0 = datetime(2026, 10, 7, 10, 0, 0).astimezone()
    return json.dumps({"type": kind, "uuid": f"u{minute}{kind}", "timestamp": (t0 + timedelta(minutes=minute)).isoformat(), "cwd": cwd,
                       "message": {"role": kind, "content": text}})


class HistoryImportTest(Base):
    def setUp(self):
        super().setUp()
        proj = self.home / ".claude/projects/-x"
        proj.mkdir(parents=True)
        (proj / "s1.jsonl").write_text("\n".join([
            claude_line("user", 0, "Always keep the memrove store in SQLite, never postgres.", str(self.t)),
            claude_line("assistant", 1, [{"type": "text", "text": "OK, doing it."}], str(self.t))]) + "\n", encoding="utf-8")
        codex = self.home / ".codex/sessions/2026"
        codex.mkdir(parents=True)
        (codex / "rollout-a.jsonl").write_text("\n".join([
            json.dumps({"type": "session_meta", "payload": {"id": "sess-1", "cwd": str(self.t), "timestamp": "2026-05-02T09:00:00Z", "source": "cli"}}),
            json.dumps({"type": "response_item", "timestamp": "2026-05-02T10:00:00Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Bundan sonra testleri her zaman önce çalıştır."}]}})]) + "\n", encoding="utf-8")
        self.model_calls = []
        for target, name in ((llm, "call"), (llm, "RUNNER")):   # the model path: any use fails the test
            p = mock.patch.object(target, name, side_effect=lambda *a, **k: self.model_calls.append(a) or (_ for _ in ()).throw(AssertionError("model call")))
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.dict(os.environ, {"HOME": str(self.home)})
        p.start()
        self.addCleanup(p.stop)

    def worker(self):
        """What the hook worker does each drain (chattree.spawn is its chat-memory step); the tree process itself is not started."""
        with mock.patch("subprocess.Popen") as popen:
            chattree.spawn(self.state, self.vault)
        return popen

    def marker(self):
        return history.load(self.state)

    def test_a_fresh_install_imports_by_code_with_no_model_call(self):
        history.request(self.state)
        self.worker()
        m = self.marker()
        self.assertTrue(m["done"])
        self.assertEqual({k: v["status"] for k, v in m["sources"].items()}, {k: "complete" for k in history.SOURCES})
        self.assertGreater(m["sources"]["chatlog"]["counts"]["new"], 0)
        self.assertEqual((m["sources"]["quotes"]["counts"]["files"], m["sources"]["quotes"]["counts"]["written"]), (1, 1))
        self.assertTrue(list(chatlog._files(chatlog.root(self.state))))
        quotes = " ".join(p.read_text(encoding="utf-8") for p in (self.vault / "notes/captured").glob("q-*.md"))
        self.assertTrue("store in SQLite" in quotes and "testleri" in quotes, quotes)   # the Claude quote (capture) and the Codex quote (import-sessions)
        self.assertFalse((self.state / history.REQUEST).exists())
        self.assertEqual(self.model_calls, [])
        before = json.dumps(m, sort_keys=True)
        self.worker()   # the next drain: done is permanent
        self.assertEqual(json.dumps(self.marker(), sort_keys=True), before)

    def test_done_only_after_every_source_completes_and_a_failed_source_reruns(self):
        calls = {"chatlog": 0}
        real = dict(history.STEPS)

        def counted(*a):
            calls["chatlog"] += 1
            return real["chatlog"](*a)
        flaky = {"n": 0}

        def codex(*a):
            flaky["n"] += 1
            if flaky["n"] == 1:
                raise OSError("disk hiccup")
            return real["sessions:codex"](*a)
        history.request(self.state)
        with mock.patch.dict(history.STEPS, {"chatlog": counted, "sessions:codex": codex}):
            self.worker()   # the failure is logged by the worker, never raised into the drain
            m = self.marker()
            self.assertFalse(m["done"])
            self.assertEqual((m["sources"]["sessions:codex"]["status"], m["sources"]["chatlog"]["status"], m["sources"]["quotes"]["status"]), ("error", "complete", "complete"))
            self.assertIn("disk hiccup", m["sources"]["sessions:codex"]["error"])
            self.worker()
        m = self.marker()
        self.assertTrue(m["done"])
        self.assertEqual((calls["chatlog"], flaky["n"]), (1, 2))   # the complete sources are not run again, the failed one is
        self.assertEqual(self.model_calls, [])

    def test_an_incomplete_source_keeps_the_marker_open(self):
        history.request(self.state)
        with mock.patch.dict(history.STEPS, {"quotes": lambda *a: {"status": "incomplete", "cursor": None, "counts": {}}}):
            self.worker()
            self.assertFalse(self.marker()["done"])
            self.assertTrue((self.state / history.REQUEST).exists())
        self.worker()
        self.assertTrue(self.marker()["done"])

    def test_a_store_that_already_holds_chat_log_data_is_marked_done_and_imports_nothing(self):
        chatlog.append(self.state, [{"kind": "user", "text": "an older message", "date": DAY + "T10:00:00+00:00", "src": "claude", "k": "c:1"}])
        history.request(self.state)
        self.worker()
        m = self.marker()
        self.assertEqual((m["done"], m["sources"], "chat log data" in m["skipped"]), (True, {}, True))
        self.assertEqual(sum(1 for f in chatlog._files(chatlog.root(self.state)) for _ in chatlog.read_file(f)), 1)   # no transcript was read
        self.assertFalse((self.vault / "notes/captured").exists())
        self.assertFalse((self.state / history.REQUEST).exists())

    def test_without_a_request_the_worker_does_nothing(self):
        self.worker()
        self.assertIsNone(self.marker())
        self.assertFalse((self.state / "chatlog").exists())

    def test_one_bad_transcript_does_not_block_the_rest(self):
        proj = self.home / ".claude/projects/-y"
        proj.mkdir(parents=True)
        (proj / "s2.jsonl").write_text(claude_line("user", 5, "Always run the tests before commit.", str(self.t)) + "\n", encoding="utf-8")
        import memrove_v3_capture as capture
        real = capture.run

        def boom(engine, event):
            if event["transcript_path"].endswith("s1.jsonl"):
                raise ValueError("bad transcript")
            return real(engine, event)
        history.request(self.state)
        with mock.patch.object(capture, "run", boom):
            self.worker()
        m = self.marker()
        q = m["sources"]["quotes"]
        self.assertEqual((m["done"], q["status"], q["counts"]["files"], q["counts"]["failed"]), (True, "complete", 2, 1))
        self.assertIn("s1.jsonl", q["counts"]["failed_files"][0])
        self.assertIn("run the tests before commit", " ".join(p.read_text(encoding="utf-8") for p in (self.vault / "notes/captured").glob("q-*.md")))

    def test_the_request_is_written_before_the_install_marker(self):   # a crash between them must not leave a first install without its import
        real = install_v3.write

        def crash(path, data):
            if Path(path).name == "v3-install.json":
                raise OSError("disk full")
            return real(path, data)
        with mock.patch.object(install_v3, "write", crash), self.assertRaises(OSError):
            install_v3.install(self.vault, self.state)
        self.assertTrue((self.state / history.REQUEST).exists())
        self.assertFalse((self.state / "v3-install.json").exists())   # so the retry is still a first install and asks again

    def test_reimport_history_is_the_way_to_run_it_again(self):
        install_v3.install(self.vault, self.state)
        self.worker()
        self.assertTrue(self.marker()["done"])
        (self.state / history.MARKER).unlink()   # deleting the marker alone re-queues nothing: an upgrade never starts an import
        install_v3.install(self.vault, self.state)
        self.worker()
        self.assertIsNone(self.marker())
        out = install_v3.install(self.vault, self.state, reimport_history=True)   # `install_v3 --reimport-history`
        self.assertEqual(out["history_import"], "queued")
        self.worker()   # the chat log holds data from the first run, and the forced request still imports
        m = self.marker()
        self.assertEqual((m["done"], "skipped" in m, sorted(m["sources"])), (True, False, sorted(history.SOURCES)))

    def test_install_queues_the_request_and_never_after_done(self):
        install_v3.install(self.vault, self.state)
        self.assertTrue((self.state / history.REQUEST).exists())
        (self.state / history.REQUEST).unlink()
        history._save(self.state, {"done": True, "sources": {}})
        install_v3.install(self.vault, self.state)
        self.assertFalse((self.state / history.REQUEST).exists())


if __name__ == "__main__":
    unittest.main()
