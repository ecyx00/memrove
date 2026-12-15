#!/usr/bin/env python3
"""Doll fixes on the real CLI, temporary store, no model: `remember --user` finds the owner's turn in the live transcript (T1); `rule-scope --audience` stores the audience (T2)."""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAID = "bu kuralı henüz kayda geçmemiş bir mesajda söyledim"


class DollCli(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp = Path(tmp.name).resolve()
        self.vault, self.state, self.proj = tmp / "Vault", tmp / "state", tmp / "work" / "myproj"
        self.vault.mkdir()
        (self.proj / ".git").mkdir(parents=True)
        (tmp / ".claude/projects/-x").mkdir(parents=True)   # the live transcript: the chat log (state/chatlog) has not seen this turn
        (tmp / ".claude/projects/-x/s1.jsonl").write_text(json.dumps({"type": "user", "uuid": "u1", "timestamp": "2026-11-23T10:00:00Z", "message": {"content": SAID}}) + "\n")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "MEMROVE"))}
        self.env.update(HOME=str(tmp), CLAUDE_CODE_SESSION_ID="s1", MEMROVE_NO_LLM="1")

    def cli(self, cmd, *a):
        extra = ["--cwd", str(self.proj)] if cmd == "remember" else []
        return subprocess.run([sys.executable, str(ROOT / "scripts/memrove_v3.py"), "--vault", str(self.vault), "--state", str(self.state), cmd, *a, *extra],
                              env=self.env, capture_output=True, text=True)

    def test_t1_user_quote_from_the_live_transcript_and_t2_audience(self):
        bad = self.cli("remember", "Replies stay short", "--kind", "preference", "--user", "--quote", "bu kuralı henüz kayda geçmemiş bir mesajda sanırım söyledim")
        self.assertNotEqual(bad.returncode, 0)   # a paraphrase is refused
        self.assertIn("were not found", bad.stderr)
        ok = self.cli("remember", "Replies stay short", "--kind", "preference", "--user", "--quote", SAID)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        rid = ok.stdout.split()[0].strip()
        r = self.cli("rule-scope", rid, "global", "--audience", "main")
        self.assertEqual(r.returncode, 0, r.stderr)
        with sqlite3.connect(self.state / "memory.sqlite3") as db:
            rec = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])
        self.assertEqual((rec["rule_scope"], rec["rule_audience"]), ("global", "main"))


if __name__ == "__main__":
    unittest.main()
