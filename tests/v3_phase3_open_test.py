#!/usr/bin/env python3
"""Phase 3 open items: `reason` lists an opened record again when its text changed since the open (the open logs the sha), the reason call log keys on the session reason resolved,
the seeds come from the search ranking behind the relevance gate, and the row 3 gate line of `memrove doctor`. CLI tests run the real command on a temporary store. No model."""
import json
import sqlite3
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.path.insert(0, str(ROOT / "tests"))
sys.dont_write_bytecode = True
from v3_infer_test import A, B, C, CLAIM, Base  # noqa: E402
import memrove_v3_exposure as ex  # noqa: E402
import memrove_v3_infer as infer  # noqa: E402
import memrove_v3_row3 as row3  # noqa: E402


class Opened(Base):
    def setUp(self):
        super().setUp()
        self.a = self.prem(A)
        self.b = self.save(B, "--rests-on", self.a, "--why-link", "caches the queue results")[0]
        self.c = self.save(C, "--rests-on", self.b, "--why-link", "warms that cache")[0]

    def reason(self, q, session="s2"):
        return self.cli("reason", q, session=session).stdout

    def test_an_open_logs_the_sha_it_showed(self):
        self.cli("show", self.a, session="s2")
        self.assertEqual(self.sql("SELECT sha FROM exposure WHERE path='show' AND item_id=?", self.a), [(self.sha(self.a),)])
        self.cli("zoom", "1", session="s2", ok=False)                     # a chat message number is no record: no sha row appears for it
        self.assertEqual(self.sql("SELECT count(*) FROM exposure WHERE path='zoom' AND sha IS NOT NULL"), [(0,)])

    def test_an_opened_record_comes_back_when_its_text_changed_since_the_open(self):
        self.cli("show", self.a, session="s2")
        self.assertNotIn(self.a, self.reason(self.b))                      # unchanged: still left out
        self.payload_set(self.a, text=A + " with the dead-letter queue")
        out = self.reason(self.b)
        self.assertIn(f"{self.a}@{self.sha(self.a)}", out)                  # the new sha, so infer --from accepts it
        self.assertIn("changed since you opened it (it rests on this)", out)
        self.cli("show", self.a, session="s2")                              # opened again: the new text is what the session read
        self.assertNotIn(self.a, self.reason(self.b))

    def test_an_old_row_without_a_sha_stays_excluded(self):
        self.cli("show", self.a, session="s2")
        self.sql("UPDATE exposure SET sha=NULL")
        self.payload_set(self.a, text=A + " with the dead-letter queue")
        self.assertNotIn(self.a, self.reason(self.b))

    def test_a_table_made_before_the_sha_column_is_upgraded_in_place_and_read(self):
        self.cli("show", self.a, session="s2")
        self.sql("ALTER TABLE exposure DROP COLUMN sha")
        self.assertNotIn(self.a, self.reason(self.b))                      # the reader copes with the old shape (reason's own log row then adds the column)
        self.cli("show", self.c, session="s2")
        self.assertIn("sha", [r[1] for r in self.sql("PRAGMA table_info(exposure)")])
        self.assertEqual(self.sql("SELECT sha FROM exposure WHERE path='show' AND item_id=?", self.c), [(self.sha(self.c),)])

    def test_a_stray_question_still_abstains_and_a_matching_one_seeds(self):
        self.assertIn("abstain", self.reason("xylophone unrelated wording entirely"))
        out = self.reason("quokkafoo cache nightly run")
        self.assertIn("picked: matches the question", out)
        self.assertIn(self.c, out)

    def test_the_reason_call_log_and_the_opens_use_the_session_reason_resolved(self):
        s = "explicit-session"
        ex.log(self.state, "show", [self.a], None, ex.key(s), {self.a: self.sha(self.a)})   # an open logged under the key of the session reason is asked about
        out = infer.reason(self.state, self.b, s)
        self.assertNotIn(self.a, out)
        self.assertEqual(self.sql("SELECT DISTINCT session FROM exposure WHERE path='reason'"), [(ex.key(s),)])   # not env_session (s1 in the test env)
        self.assertEqual(self.sql("SELECT count(*) FROM exposure WHERE path='reason' AND session=?", ex.key("s1")), [(0,)])
        p = self.cli("reason", self.b, "--session", s, session="s1")        # the CLI flag: env says s1, the flag says s
        self.assertNotIn(self.a, p.stdout)


class Row3(Base):
    def chain(self):
        """A (s1) <- B (s2) <- C (s1): reason on B lists A and C, premises of two sessions."""
        a = self.prem(A, session="s1")
        b = self.save(B, "--rests-on", a, "--why-link", "caches the queue results", session="s2")[0]
        c = self.save(C, "--rests-on", b, "--why-link", "warms that cache", session="s1")[0]
        return a, b, c

    def test_cross_session_inferences_and_the_reason_call_share(self):
        a, b, c = self.chain()
        self.assertEqual(row3.report(self.state)["cross_session"], 0)
        self.cli("reason", b, session="s3")                                 # a reason call, then an infer in the same session
        i, _ = self.infer(CLAIM, a, b, session="s3")                         # premises from s1 and s2
        j, _ = self.infer(CLAIM + " again", a, c, session="s3")             # both from s1: a restatement
        self.cli("reason", b, session="s4")                                 # a call with no infer after it
        r = row3.report(self.state)
        self.assertEqual((r["inferences"], r["cross_session"]), (2, 1))
        self.assertEqual((r["reason_calls"], r["reason_calls_followed_by_infer"]), (2, 1))
        self.assertEqual(r["gate"], "met")
        self.assertIn("1 of 2 inferences rest on premises from 2+ sessions", r["line"])
        self.assertIn("50% followed by an infer in the same session", r["line"])
        self.assertEqual(r["window_ends"], "2027-01-10")

    def test_the_window_and_the_miss(self):
        a, b, _ = self.three()
        self.infer(CLAIM, a, b)                                             # same session: not cross-session
        late = time.mktime((2027, 1, 11, 12, 0, 0, 0, 0, 0))
        r = row3.report(self.state, now=late)
        self.assertEqual((r["gate"], r["cross_session"]), ("missed", 0))
        self.assertIn("(passed)", r["line"])

    def test_doctor_carries_the_line(self):
        a, b, _ = self.chain()
        self.infer(CLAIM, a, b, session="s3")
        out = json.loads(self.cli("doctor").stdout)
        self.assertIn("1 of 1 inferences rest on premises from 2+ sessions", out["row3_gate"]["line"])


if __name__ == "__main__":
    unittest.main()
