#!/usr/bin/env python3
"""A vault-local Claude hook yields the events a user-level (--global) install of the same vault already runs, so a session in the vault cwd runs each once."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.dont_write_bytecode = True
import memrove_v3_hook as hook  # noqa: E402


class GlobalDedupe(unittest.TestCase):
    def settings(self, cmd):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = Path(d.name) / "settings.json"
        p.write_text(json.dumps({"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": cmd}]}]}}))
        return p

    def test_global_install_of_this_vault_only(self):
        v = Path("/tmp/vault-a")
        self.assertTrue(hook.global_installed(v, self.settings("py /tmp/vault-a/.claude/scripts/memrove_v3_hook.py --vault /tmp/vault-a --state /s --harness claude --global")))
        self.assertFalse(hook.global_installed(v, self.settings("py /tmp/vault-b/.claude/scripts/memrove_v3_hook.py --vault /tmp/vault-b --state /s --harness claude --global")))
        self.assertFalse(hook.global_installed(Path("/tmp/vault"), self.settings("py x/memrove_v3_hook.py --vault /tmp/vault-a --state /s --global")))   # a prefix is not the vault
        self.assertFalse(hook.global_installed(v, self.settings("py /tmp/vault-a/.claude/scripts/memrove_v3_hook.py --vault /tmp/vault-a --state /s --harness claude")))
        bad = self.settings("x")
        bad.write_text("{not json")
        self.assertFalse(hook.global_installed(v, bad))

    def test_state_disabled_and_late_settings_do_not_count(self):
        v, cmd = Path("/tmp/vault-a"), "py /tmp/vault-a/.claude/scripts/memrove_v3_hook.py --vault '/tmp/vault-a' --state /s1 --harness claude --global"
        p = self.settings(cmd)
        self.assertTrue(hook.global_installed(v, p, state=Path("/s1")))
        self.assertFalse(hook.global_installed(v, p, state=Path("/s2")))   # the global one writes another store
        self.assertFalse(hook.global_installed(v, p, since=p.stat().st_mtime - 10))   # changed after the session began: not loaded by it
        self.assertTrue(hook.global_installed(v, p, since=p.stat().st_mtime + 10))
        data = json.loads(p.read_text()); data["disableAllHooks"] = True; p.write_text(json.dumps(data))
        self.assertFalse(hook.global_installed(v, p))

    def test_events_match_the_installer(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import install_v3
        self.assertEqual(set(hook.GLOBAL_EVENTS), set(install_v3.GLOBAL_EVENTS))
        self.assertNotIn("UserPromptSubmit", hook.YIELD_EVENTS)   # the global one recalls only, the vault-local one queues the prompt


if __name__ == "__main__":
    unittest.main()
