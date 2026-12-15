#!/usr/bin/env python3
"""scripts/infer_judge.py on a fixture store: the blind export and its brief, the 28-day and no-inference skips, the Wilson bound, scoring a judge file, the fallback flag and its reader
(infer.arrange). Codex is never run: the judge files here are written by hand."""
import getpass
import json
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
sys.dont_write_bytecode = True
from v3_infer_test import A, B, C, CLAIM, WHY, Base  # noqa: E402
import infer_judge as J  # noqa: E402
import memrove_v3_infer as infer  # noqa: E402
import memrove_v3_servegate as servegate  # noqa: E402

D0 = date(2026, 12, 20)


class Fixture(Base):
    def setUp(self):
        super().setUp()
        out = tempfile.TemporaryDirectory()
        self.addCleanup(out.cleanup)
        self.out, self.reports = Path(out.name), Path(out.name) / "reports"
        self.reports.mkdir()

    def two(self):
        a, b, c = self.three()
        return [self.infer(CLAIM, a, b)[0], self.infer(CLAIM + " again", b, c)[0]]

    def judge(self, folder, verdicts):
        items = [json.loads(line)["item"] for line in (folder / "items.jsonl").read_text().splitlines()]
        (folder / "judge.jsonl").write_text("done\n" + "".join(json.dumps({"item": i, "verdict": v, "reason": "ok" if v == "supported" else "adds a number"}) + "\n" for i, v in zip(items, verdicts)))


class Export(Fixture):
    def test_no_served_inference_is_a_skip_with_no_folder_and_no_marker(self):
        self.three()                                                                       # a store with records and no inference
        msg, folder = J.export(self.state, self.out, D0)
        self.assertTrue(msg.startswith("skip: no served inference"))
        self.assertIsNone(folder)
        self.assertEqual(list(self.out.glob("infer-judge*")), [])
        self.assertFalse(servegate.path(self.state).exists())

    def test_the_export_is_blind_scrubbed_and_prints_the_xrun_command_without_running_it(self):
        user = getpass.getuser()
        a = self.prem(f"Use zebrafish queue; contact {user}@example.com about it, {user} owns it")
        b = self.prem(B)
        c = self.prem("Read ~/.claude/settings.json before the zebrafish run")   # a private path: its inference is left out
        i, _ = self.infer(CLAIM, a, b)
        self.infer(CLAIM + " other", b, c)
        msg, folder = J.export(self.state, self.out, D0)
        text = (folder / "items.jsonl").read_text()
        rows = [json.loads(line) for line in text.splitlines()]
        self.assertEqual(len(rows), 1)                                                      # the one with a private path is left out, said in the message
        self.assertIn("'private path': 1", msg)
        self.assertEqual(set(rows[0]), {"item", "claim", "premises"})                      # no author, session, project, producer or id
        self.assertEqual(rows[0]["item"], "i01")
        self.assertIn("<email>", text)
        self.assertNotIn(user + "@", text)
        self.assertNotRegex(text, rf"\b{user}\b")
        brief = (folder / "brief.md").read_text()
        self.assertIn("exactly 1", brief)
        self.assertIn("supported", brief)
        for banned in (".claude", "memory.sqlite", "memrove-v3", "claude-code", i):
            self.assertNotIn(banned, text + brief)
        self.assertIn(f"xrun codex -m gpt-6.1-sol -d {folder}", msg)
        self.assertEqual(json.loads((self.out / f"infer-judge-{D0}.key.json").read_text()), {"i01": i})   # the key stays outside the judge's folder
        self.assertNotIn(i, "".join(f.read_text() for f in folder.iterdir()))
        self.assertEqual(servegate.read(self.state)["pending"], True)

    def test_a_pending_export_is_reprinted_and_the_next_one_waits_28_days_after_scoring(self):
        self.two()
        _, folder = J.export(self.state, self.out, D0)
        msg, again = J.export(self.state, self.out, D0 + timedelta(days=1))
        self.assertIsNone(again)
        self.assertIn("pending", msg)
        self.assertEqual(len(list(self.out.glob("infer-judge-*"))), 2)                      # the folder and its key file, no second export
        self.judge(folder, ["supported", "supported"])
        J.score(self.state, folder, None, False, self.reports, D0)
        msg, again = J.export(self.state, self.out, D0 + timedelta(days=27))
        self.assertTrue(msg.startswith("skip: the last check") and again is None)
        msg, again = J.export(self.state, self.out, D0 + timedelta(days=28))
        self.assertIsNotNone(again)                                                         # day 28: due


class Score(Fixture):
    def test_wilson_lower_bound(self):
        z = 1.6448536269514722
        for k, n in ((45, 50), (50, 50), (8, 10), (1, 1)):
            low = J.wilson_lower(k, n)
            if k < n:
                self.assertAlmostEqual((k / n - low) / (low * (1 - low) / n) ** 0.5, z, places=6)   # Wilson's bound solves (p - L) / sqrt(L (1 - L) / n) = z
        self.assertAlmostEqual(J.wilson_lower(45, 50), 0.8085, places=3)
        self.assertAlmostEqual(J.wilson_lower(50, 50), 0.9487, places=3)
        self.assertEqual(J.wilson_lower(0, 0), 0.0)

    def fake_run(self, n):
        """A pending export of n items, without a store (score reads the folder and the marker only)."""
        self.runs = getattr(self, "runs", 0) + 1
        folder = self.out / f"run{self.runs}"
        folder.mkdir()
        (folder / "items.jsonl").write_text("".join(json.dumps({"item": f"i{k:02d}", "claim": "c", "premises": []}) + "\n" for k in range(1, n + 1)))
        key = self.out / f"run{self.runs}.key.json"
        key.write_text(json.dumps({f"i{k:02d}": f"obs-{k}" for k in range(1, n + 1)}))
        self.state.mkdir(exist_ok=True)
        servegate.write(self.state, {"last_export": D0.isoformat(), "folder": str(folder), "key": str(key), "n_items": n, "pending": True})
        return folder

    def run_score(self, folder, supported, strict=False):
        self.judge(folder, ["supported"] * supported + ["not_supported"] * (50 - supported))
        return J.score(self.state, folder, None, strict, self.reports, D0)

    def test_fifty_items_at_the_bar_and_below_it(self):
        folder = self.fake_run(50)
        msg = self.run_score(folder, 45)                                                   # 0.90 exactly: not below; the bound (0.797) is reported
        self.assertIn("45/50 supported, agreement 0.900, 95% lower bound 0.808", msg)
        marker = servegate.read(self.state)
        self.assertEqual((marker["serve"], marker["pending"], marker["agreement"], marker["lower95"]), (True, False, 0.9, 0.8085))
        self.assertTrue(servegate.serving(self.state))
        report = (self.reports / f"{D0}-inference-judge.md").read_text()
        self.assertTrue(report.startswith("---\ntopic: cognitive-os"))
        self.assertIn("cannot show above 0.9 yet", report)
        self.assertIn("i46 = obs-46", report)                                              # the not supported ones, by inference id
        folder = self.fake_run(50)
        self.run_score(folder, 45, strict=True)                                            # strict: the bound decides
        self.assertFalse(servegate.serving(self.state))
        folder = self.fake_run(50)
        self.run_score(folder, 44)                                                         # 0.88: below the bar
        self.assertFalse(servegate.serving(self.state))
        self.assertIn("on request only", servegate.status(self.state))
        folder = self.fake_run(50)
        self.run_score(folder, 49)                                                         # a later pass serves again
        self.assertTrue(servegate.serving(self.state))

    def test_a_bad_judge_file_changes_nothing(self):
        folder = self.fake_run(3)
        before = servegate.read(self.state)
        self.judge(folder, ["supported", "supported"])                                     # 2 of 3 items
        with self.assertRaisesRegex(ValueError, "exactly the 3 exported items"):
            J.score(self.state, folder, None, False, self.reports, D0)
        (folder / "judge.jsonl").write_text('{"item": "i01", "verdict": "maybe"}\n')
        with self.assertRaisesRegex(ValueError, "neither supported"):
            J.score(self.state, folder, None, False, self.reports, D0)
        self.assertEqual(servegate.read(self.state), before)
        self.assertEqual(list(self.reports.iterdir()), [])
        other = self.out / "other"
        other.mkdir()
        with self.assertRaisesRegex(ValueError, "not the pending export"):
            J.score(self.state, other, None, False, self.reports, D0)


class Flag(Fixture):
    def test_a_fallback_hides_inferences_from_the_unasked_read_paths_and_a_pass_brings_them_back(self):
        a, b, c = self.three()
        i, _ = self.infer(CLAIM, a, b)
        items = [i, a, b]
        self.assertEqual(infer.arrange(self.state, items, lambda x: x), [a, b, i])   # the premise above its inference
        _, folder = J.export(self.state, self.out, D0)
        self.judge(folder, ["not_supported"])
        J.score(self.state, folder, None, False, self.reports, D0)
        self.assertEqual(infer.arrange(self.state, items, lambda x: x), [a, b])            # on request only: the premises stay, the inference goes
        self.assertIn(CLAIM, self.cli("show", i).stdout)                                    # and it is still there on request
        _, folder = J.export(self.state, self.out, D0 + timedelta(days=28))
        self.judge(folder, ["supported"])
        J.score(self.state, folder, None, False, self.reports, D0 + timedelta(days=28))
        self.assertIn(i, infer.arrange(self.state, items, lambda x: x))

    def test_an_unreadable_flag_fails_closed_and_says_so(self):
        self.three()
        servegate.path(self.state).write_text("{not json")
        self.assertFalse(servegate.serving(self.state))
        self.assertIn("unreadable", servegate.status(self.state))
        servegate.path(self.state).unlink()
        self.assertTrue(servegate.serving(self.state))


class OwnerWords(unittest.TestCase):
    def test_a_real_name_from_the_env_is_scrubbed(self):   # diff-review-28: a real name inside a premise text
        from unittest import mock
        with mock.patch.dict("os.environ", {"MEMROVE_OWNER_NAMES": "Zelda Quuxley"}):
            words = J.owner_words()
        self.assertTrue({"Zelda", "Quuxley"} <= words)
        self.assertEqual(J.scrub("Zelda Quuxley said so", words), "<user> <user> said so")


if __name__ == "__main__":
    unittest.main()
