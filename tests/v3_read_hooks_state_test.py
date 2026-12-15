#!/usr/bin/env python3
"""State-audit fixes, read and hook side (docs/state/2026-11-27-state-audit-read-hooks.md D1-D9): each test names the wrong behaviour it catches."""
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "template/.claude/scripts"
sys.path.insert(0, str(SCRIPTS))
sys.dont_write_bytecode = True
import memrove_v3 as v3
import memrove_v3_card as card
import memrove_v3_health as health
import memrove_v3_hook as hook
import memrove_v3_jit as jit
import memrove_v3_llm as llm
import memrove_v3_preferences as prefs
import memrove_v3_push as push
import memrove_v3_recall as recall
from memrove_v3_sync import SyncEngine

SID = "abcdef123456789"
PROMPT = "how should I handle stripe webhook retries and idempotency keys here"
LESSON = dict(kind="lesson", project="other", title="Stripe webhook retries", topics=["idempotency", "webhook"], approach="dedupe by event id", result="unnecessary",
              why="stripe already retries safely", session="sess-9", text="Stripe webhook retries idempotency keys", origin_type="user_explicit", confidence=0.9,
              updated_at="2026-10-01T00:00:00Z")


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="v3-readstate-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.vault, self.state, self.repo = self.root / "vault", self.root / "state", self.root / "here"
        for p in (self.vault, self.state, self.repo / ".git"):
            p.mkdir(parents=True)
        patcher = patch.dict(os.environ, {"MEMROVE_RECALL_MODE": "gate"})
        patcher.start()
        self.addCleanup(patcher.stop)
        for k in ("MEMROVE_NO_RECALL", "MEMROVE_CARD", "MEMROVE_RULES"):
            os.environ.pop(k, None)

    def engine(self):
        return SyncEngine(self.vault, self.state)

    def start(self, source="startup", sid="s1", **extra):
        return hook.session_start(str(self.state), {"source": source, "cwd": str(self.repo), "session_id": sid, **extra}, self.vault, "claude")


class HandoffCardTest(Base):
    def draft(self, event):
        tp = self.root / "t.jsonl"
        with open(tp, "w", encoding="utf-8") as f:
            for t in ("merhaba", "karar verdim, kuyruk için sqlite kullanalım"):
                f.write(json.dumps({"type": "user", "message": {"content": t}}, ensure_ascii=False) + "\n")
                f.write(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "ok"}]}}) + "\n")
        llm.RUNNER = lambda system, payload, vault=None: (json.dumps({"did": ["Chose sqlite"], "why": [], "open": [], "next": "go"}), 0.001, None)
        self.addCleanup(setattr, llm, "RUNNER", llm._claude)
        env = patch.dict(os.environ)   # another test module sets MEMROVE_NO_LLM=1 at import; the runner above is fake, so the gate may open here
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MEMROVE_NO_LLM", None)
        (Path(self.state) / "llm-config.json").write_text('{"card_job": true}', encoding="utf-8")   # the Haiku card job is off by default
        return card.draft_all(self.engine(), self.vault, self.state, [dict(event, event="SessionEnd", session=SID, transcript_path=str(tp), project="here", at=1)])

    def test_queued_capture_event_carries_the_day(self):
        """Wrong behaviour caught: SessionEnd events carried no `day`, so every drafted card had valid_from ''."""
        key = hook.enqueue_event(self.vault, self.state, {"hook_event_name": "SessionEnd", "session_id": "s9", "transcript_path": "/tmp/x.jsonl", "cwd": str(self.repo)}, "claude")
        self.assertEqual(json.loads((self.state / "hook-queue" / f"{key}.json").read_text())["day"], time.strftime("%Y-%m-%d"))

    def test_a_drafted_card_beats_an_older_agent_card_even_from_an_old_event_without_day(self):
        """Wrong behaviour caught: a blank-dated llm card never outranked a dated agent card at SessionStart."""
        card.upsert(self.engine(), "c-agentold0000", {"project": "here", "session": "old", "origin": "agent", "valid_from": "2026-11-20", "did": ["older work"]})
        self.assertEqual(self.draft({}), {"drafted": 1})   # a queued event from before the fix: no day
        self.assertIn("handoff card c-abcdef123456", card.block(self.state, "here"))

    def test_repair_dates_gives_blank_cards_their_draft_day(self):
        """Wrong behaviour caught: the 24 live cards with valid_from '' had no repair step."""
        eng = self.engine()
        card.upsert(eng, "c-blank0000000", {"project": "here", "session": "x", "origin": "llm", "valid_from": "", "did": ["a"]})
        os.utime(self.vault / "notes/cards/c-blank0000000.md", (1730764800, 1730764800))   # 2024-11-05
        self.assertEqual(card.blank_count(self.state), 1)
        self.assertEqual(card.repair_dates(eng), {"repaired": 1, "undated": 0})
        self.assertEqual((card.blank_count(self.state), card.repair_dates(eng)), (0, {"repaired": 0, "undated": 0}))
        self.assertIn("(2024-11-05)", card.block(self.state, "here"))


class OpeningLogTest(Base):
    def test_session_start_writes_the_inject_log_row_the_doctor_and_outcomes_read(self):
        """Wrong behaviour caught: nothing wrote inject-log.jsonl, so the doctor's last opening and the session-start outcome rows froze."""
        card.upsert(self.engine(), "c-aaaaaaaaaaaa", {"project": "here", "session": "x", "origin": "agent", "valid_from": "2026-11-20", "did": ["work"]})
        self.start()
        row = json.loads((self.state / "inject-log.jsonl").read_text().splitlines()[-1])
        self.assertEqual((row["session"], row["epoch"], row["source"], row["project"]), (hook.session_key({"session_id": "s1"}), 0, "startup", "here"))
        self.assertIn(["c-aaaaaaaaaaaa", "card"], row["blocks"])
        self.assertIn("card", row["sections"])
        self.assertIn("rules_total", row)
        self.assertGreater(row["ts"], time.time() - 60)

    def test_doctor_does_not_report_a_verdict_from_an_old_opening(self):
        """Wrong behaviour caught: a row from weeks ago kept reporting 'rules not fully visible (11/18)'."""
        row = {"ts": time.time() - 40 * 86400, "session": "s", "epoch": 0, "source": "startup", "sections": {"rules": 100}, "rules_total": 18, "rules_shown": 11}
        (self.state / "inject-log.jsonl").write_text(json.dumps(row) + "\n")
        rep = health.report(self.state)
        self.assertFalse([s for s in rep["signals"] if "rules not fully visible" in s])
        self.assertEqual(rep["last_opening_stale_days"], 40)
        row["ts"] = time.time()
        (self.state / "inject-log.jsonl").write_text(json.dumps(row) + "\n")
        self.assertTrue([s for s in health.report(self.state)["signals"] if "11/18" in s])   # a fresh row still counts
        self.assertNotIn("last_opening_stale_days", health.report(self.state))


class RecallEpochTest(Base):
    def test_a_compaction_lets_recall_offer_its_memories_again(self):
        """Wrong behaviour caught: inject_epoch was never written, so `injected` kept blocking cards the compaction had dropped."""
        store = v3.MemoryStore(self.state, self.vault)
        (self.vault / "l1.md").write_text("l1", encoding="utf-8")
        store.ingest({"id": "l1", "source": "l1.md", "status": "active", **LESSON})
        sess = hook.session_key({"session_id": "s1"})
        ask = lambda: recall.recall(store, PROMPT, str(self.repo), sess)
        self.assertIn("Stripe webhook", ask())
        self.assertEqual(ask(), "")   # dedupe inside one context
        self.start("compact")
        self.assertIn("Stripe webhook", ask())
        self.assertEqual(recall.epoch(self.state, sess), 1)


class DrainHealthTest(Base):
    def test_a_failed_drain_is_visible_in_hook_health(self):
        """Wrong behaviour caught: an exception in drain left hook-health.json at ok, SessionStart's status line stayed silent."""
        hook.atomic(self.state / "hook-health.json", {"at": time.time() - 86400, "sync": {"status": "succeeded"}})
        hook.enqueue_event(self.vault, self.state, {"hook_event_name": "Stop", "session_id": "s1"}, "claude")

        class Boom:
            def __init__(self, *a, **k):
                raise OSError("disk full")
        with patch("memrove_v3_sync.SyncEngine", Boom):
            out = hook.drain_queue(self.vault, self.state)
        self.assertEqual(out["failed"], 1)
        self.assertIn("needs attention", hook.health_warning(self.state))

    def test_a_read_side_error_does_not_lift_the_write_cadence(self):
        """Wrong behaviour caught: a failing recall wrote hook-error.json, so every Stop started a worker."""
        settings = prefs.save(self.vault, {}, "economical")
        prefs.claim_check(self.state, settings, "Stop", now=1000)
        push.save(self.state, {"recall_cards": True})
        self.engine()   # creates memory.sqlite3: the hook only recalls from an existing store
        with patch.object(recall, "recall", side_effect=RuntimeError("boom")):
            self.assertEqual(hook.recall_hook(self.state, {"prompt": PROMPT, "cwd": str(self.repo)}), "{}")
        self.assertFalse(prefs.claim_check(self.state, settings, "Stop", now=1010))
        self.assertEqual(json.loads((self.state / "hook-read-error.json").read_text())["event"], "UserPromptSubmit")
        self.assertTrue([s for s in health.signals(self.state) if "read-side" in s])   # the doctor still sees it
        self.assertTrue(prefs.claim_check(self.state, settings, "SessionStart", now=1020))

    def test_a_clean_drain_keeps_the_read_side_trace_and_prunes_old_done_files(self):
        """Wrong behaviour caught: the next clean drain deleted the read-side trace; hook-done grew without end."""
        hook.note_error(self.state, RuntimeError("x"), read=True, event="UserPromptSubmit")
        done = self.state / "hook-done"
        done.mkdir()
        old, new = done / "old.json", done / "new.json"
        for p in (old, new):
            p.write_text("{}")
        os.utime(old, (time.time() - 40 * 86400,) * 2)
        self.assertEqual(hook.drain_queue(self.vault, self.state)["failed"], 0)
        self.assertTrue((self.state / "hook-read-error.json").exists())
        self.assertEqual((old.exists(), new.exists()), (False, True))


class RankTimeoutTest(Base):
    def test_compact_ranking_timeout_leaves_a_trace_the_doctor_sees(self):
        """Wrong behaviour caught: a timed-out ranking printed to stderr only, with no file for the doctor."""
        self.engine()   # creates memory.sqlite3
        with patch.object(card, "_within", side_effect=TimeoutError), patch("sys.stderr"):
            _text, slots = self.start("compact")
        self.assertEqual(slots.get("rank_timeout"), 1)
        self.assertEqual(json.loads((self.state / "hook-read-error.json").read_text())["slot"], "decisions.rank")
        self.assertTrue([s for s in health.signals(self.state) if "decisions.rank" in s])
        self.assertFalse((self.state / "hook-error.json").exists())


class JitStateTest(Base):
    def test_subagent_fallback_reads_the_state_it_was_given(self):
        """Wrong behaviour caught: the fallback ignored --state and read the newest store under HOME."""
        home = self.root / "home"
        base = home / ("Library/Application Support/memrove-v3" if sys.platform == "darwin" else ".local/share/memrove-v3")
        own, other = base / "own", base / "other"
        for d in (own, other):
            d.mkdir(parents=True)
            (d / "memory.sqlite3").write_bytes(b"")
        os.utime(own / "memory.sqlite3", (1, 1))
        seen = []
        env = {"MEMROVE_SUBRECALL": "0"}   # forces the fallback
        with patch.dict(os.environ, env), patch.object(Path, "home", classmethod(lambda cls: home)), \
                patch("memrove_v3_rules.block", lambda state, project, **k: (seen.append(Path(state).name), "x")[1]):
            os.environ.pop("MEMROVE_STATE", None)
            jit.handle({"hook_event_name": "SubagentStart", "agent_type": "coder", "cwd": str(self.repo), "session_id": "s"}, str(own))
            jit.handle({"hook_event_name": "SubagentStart", "agent_type": "coder", "cwd": str(self.repo), "session_id": "s"}, None)
        self.assertEqual(seen, ["own", "other"])   # --state first; the newest store only when none is given


class RulesCapTest(Base):
    def test_two_session_starts_keep_both_projects(self):
        """Wrong behaviour caught: read-modify-write of rules-cap.json lost the key of a start that interleaved."""
        real, fired = hook.json, []

        class Proxy:
            def __getattr__(self, name):
                return getattr(real, name)

            def loads(self, *a, **k):   # the first writer is between its read and its write
                if not fired:
                    fired.append(1)
                    t = threading.Thread(target=hook.set_rules_cap, args=(self.state, "projB", 2))
                    t.start()
                    t.join(0.3)   # unlocked: B finishes here and A overwrites it; locked: B waits for A
                    self.thread = t
                return real.loads(*a, **k)
        proxy = Proxy()
        proxy.state = str(self.state)
        hook.set_rules_cap(str(self.state), "projZ", 9)   # the file exists: the first writer's read succeeds
        with patch.object(hook, "json", proxy):
            hook.set_rules_cap(str(self.state), "projA", 1)
        proxy.thread.join(5)
        self.assertEqual(json.loads((self.state / "rules-cap.json").read_text()), {"projZ": 9, "projA": 1, "projB": 2})
        self.assertEqual([p.name for p in self.state.glob("rules-cap.json.*")], [])   # no temp file left


class WiringTest(Base):
    def test_doctor_finds_double_wiring_and_missing_jit_entries(self):
        """Wrong behaviour caught: the live settings fire the hooks twice in the vault and lack two JIT entries; nothing reported either."""
        home = self.root / "home"
        hooks = lambda cmd, extra=(): {"hooks": {e: [{"hooks": [{"type": "command", "command": cmd}]}] for e in ("SessionStart", "Stop")}
                                       | {"PreToolUse": [{"matcher": "Agent", "hooks": [{"type": "command", "command": "python3 /x/memrove_v3_jit.py"}]}]}}
        for path, data in ((home / ".claude/settings.json", hooks("python3 /x/memrove_v3_hook.py --global")),
                           (self.vault / ".claude/settings.local.json", hooks("python3 /x/memrove_v3_hook.py"))):
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(data))
        rep = health.wiring(self.vault, home)
        self.assertEqual(sorted(rep["double"]), ["SessionStart", "Stop"])
        self.assertEqual(len(rep["double"]["Stop"]), 2)
        self.assertIn({"event": "PreToolUse", "matcher": "AskUserQuestion"}, rep["missing_jit"])
        self.assertNotIn({"event": "PreToolUse", "matcher": "Agent"}, rep["missing_jit"])
        self.assertEqual(health.wiring(self.root / "nowhere", self.root / "nohome")["double"], {})

    def test_expected_jit_entries_match_the_installer(self):
        spec = importlib.util.spec_from_file_location("install_v3", ROOT / "scripts/install_v3.py")   # scripts/ also holds a CLI named memrove_v3.py: no sys.path entry
        install_v3 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(install_v3)
        self.assertEqual(health.JIT_WIRED, tuple((e, m) for e, m, _ in install_v3.JIT_EVENTS))


if __name__ == "__main__":
    unittest.main()
