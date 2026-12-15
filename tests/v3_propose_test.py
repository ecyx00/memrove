#!/usr/bin/env python3
"""T3, the nightly proposer (phase 3): a night with clusters stores code-checked proposals through a fake model within the 100k t3 counter, a stop reason is logged, an unreadable usage file
stops the pass; accept writes the same inference `memrove infer` writes (stale premise, empty or copied why and a second accept refused), reject keeps a tombstone; expiry, void, forget, the
G4 caps and the SessionStart line; G3 turns the flag off after 14 completed nights below 30% and the pass then makes no call. The model is a fake runner: no real call is made."""
import json
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.path.insert(0, str(ROOT / "tests"))
sys.dont_write_bytecode = True
from v3_infer_test import A, B, C, CLAIM, WHY, Base  # noqa: E402
import memrove_v3_graph as G  # noqa: E402
import memrove_v3_llm as llm  # noqa: E402
import memrove_v3_propose as propose  # noqa: E402
import memrove_v3_revise as revise  # noqa: E402

PCLAIM = "Zebrafish ingestion is cheap because the queue result is cached for an hour"


class T3(Base):
    def setUp(self):
        super().setUp()
        self.calls, self.answer = [], None
        self.env_patch = mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if k not in ("MEMROVE_NO_LLM", "MEMROVE_INVOKED_BY")}, clear=True)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.run_patch = mock.patch.object(llm, "RUNNER", self.runner)
        self.run_patch.start()
        self.addCleanup(self.run_patch.stop)

    def runner(self, system, payload, vault=None):
        self.calls.append(payload)
        cluster = json.loads(payload)["CLUSTER"]
        if self.answer is not None:
            return self.answer(cluster), 0.0, None
        a, b = cluster[0], cluster[1]
        span = lambda r: " ".join(r["text"].split()[:3])
        return json.dumps({"proposals": [{"claim": PCLAIM, "rule": "the queue feeds one cached result", "premises": [{"id": a["id"], "span": span(a)}, {"id": b["id"], "span": span(b)}]}]}), 0.0, None

    def core(self):
        from memrove_core import Core
        return Core(self.vault, self.state)

    def chain(self):   # a, b, c in one project with rests_on edges: one cluster of three
        a = self.prem(A)
        b = self.save(B, "--rests-on", a, "--why-link", "caches the queue results")[0]
        c = self.save(C, "--rests-on", a, "--why-link", "warms what the queue feeds")[0]
        return a, b, c

    def night(self, today=None, **kw):
        return propose.night(self.core(), today=today or datetime.now().date().isoformat(), **kw)

    def new_night(self):   # forget tonight's log row so the same day can run again
        if self.sql("SELECT name FROM sqlite_master WHERE name='t3_night'"):
            self.sql("DELETE FROM t3_night")

    def proposals(self, state="proposed"):
        return self.sql("SELECT id, claim, producer FROM proposal WHERE state=?", state)

    def accept(self, pid, why="I read both premises and the single cached queue means no second read", ok=True):
        return self.cli("proposals", "accept", pid, "--why", why, ok=ok)


class Night(T3):
    def test_a_night_stores_proposals_within_the_t3_counter_and_logs_the_stop(self):
        a, b, c = self.chain()
        out = self.night()
        self.assertEqual((out["clusters"], out["answers"], out["proposed"], out["stop"]), (1, 1, 1, None))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(sorted(i["id"] for i in json.loads(self.calls[0])["CLUSTER"]), sorted([a, b, c]))   # code chose the premises: the whole connected set
        row = self.proposals()[0]
        self.assertEqual(row[2], "reflect:haiku")
        usage = json.loads((self.state / "reflect-usage.json").read_text())
        self.assertEqual((usage["t3"], usage["tokens"]), (out["tokens"], out["tokens"]))
        self.assertTrue(0 < usage["t3"] <= propose.NIGHT_TOKENS)
        night = self.sql("SELECT completed, stop, tokens, clusters, proposed FROM t3_night")[0]
        self.assertEqual(night, (1, None, out["tokens"], 1, 1))
        self.assertEqual(self.night()["stop"], "done-today")                                              # one completed pass a night
        self.assertEqual(len(self.calls), 1)

    def test_the_code_check_drops_what_the_text_does_not_say(self):
        a, b, _ = self.chain()
        for name, answer, why in (
                ("fake span", lambda cl: {"proposals": [{"claim": PCLAIM, "rule": "r", "premises": [{"id": cl[0]["id"], "span": "words nobody wrote at all"}, {"id": cl[1]["id"], "span": cl[1]["text"][:20]}]}]}, "span-not-verbatim"),
                ("one premise", lambda cl: {"proposals": [{"claim": PCLAIM, "rule": "r", "premises": [{"id": cl[0]["id"], "span": cl[0]["text"][:20]}]}]}, "one-premise"),
                ("foreign id", lambda cl: {"proposals": [{"claim": PCLAIM, "rule": "r", "premises": [{"id": "obs-nope", "span": "x" * 20}, {"id": cl[1]["id"], "span": cl[1]["text"][:20]}]}]}, "premise-not-in-cluster"),
                ("shape", lambda cl: {"proposals": ["junk"]}, "malformed")):
            self.answer = lambda cl, f=answer: json.dumps(f(cl))
            self.new_night()
            out = self.night()
            self.assertEqual((out["proposed"], out["dropped"]), (0, {why: 1}), name)
        self.assertEqual(self.proposals(), [])

    def test_an_unreadable_usage_file_stops_the_pass(self):
        self.chain()
        (self.state / "reflect-usage.json").write_text("{torn", encoding="utf-8")
        out = self.night()
        self.assertEqual((out["stop"], self.calls, out["tokens"]), ("usage-unreadable", [], 0))
        self.assertEqual((self.state / "reflect-usage.json").read_text(), "{torn")                       # not reset, not overwritten
        self.assertEqual(self.sql("SELECT completed, stop FROM t3_night"), [(0, "usage-unreadable")])

    def test_the_t3_budget_and_the_day_cap_stop_the_pass_before_a_call(self):
        self.chain()
        today = datetime.now().date().isoformat()
        for use, tokens in ((propose.NIGHT_TOKENS - 10, 5), (0, propose.DAY_TOKENS - 10)):
            (self.state / "reflect-usage.json").write_text(json.dumps({"day": today, "tokens": tokens, "t3": use}), encoding="utf-8")
            self.new_night()
            out = self.night()
            self.assertEqual((out["stop"], self.calls), ("t3-budget", []))
        self.assertEqual(self.sql("SELECT completed FROM t3_night"), [(0,)])                              # a stopped night is not evidence about the proposer

    def test_a_paraphrase_of_a_live_record_and_a_tombstone_are_not_proposed(self):
        a, b, _ = self.chain()
        self.answer = lambda cl: json.dumps({"proposals": [{"claim": A + " again", "rule": "r", "premises": [{"id": cl[0]["id"], "span": cl[0]["text"][:20]}, {"id": cl[1]["id"], "span": cl[1]["text"][:20]}]}]})
        self.assertEqual(self.night()["dropped"], {"near-duplicate": 1})


class Cli(T3):
    def test_reflect_apply_runs_t3_after_the_audit_and_reports_counts_only(self):
        self.chain()
        p = self.cli("reflect", "--apply")                                                                # the CLI env has MEMROVE_NO_LLM=1: the pass runs, makes no call, says why
        res = json.loads(p.stdout)
        self.assertEqual((res["t3"]["stop"], res["t3"]["calls"]), ("disabled", 0))
        self.assertIn("revise", res)
        self.assertEqual(self.sql("SELECT completed, stop FROM t3_night"), [(0, "disabled")])
        dry = json.loads(self.cli("proposals", "candidates").stdout)                                      # the dry run: clusters, size, premise ids, no call
        self.assertEqual((dry["clusters"], len(dry["list"][0]["premises"]), self.calls), (1, 3, []))
        self.assertEqual(json.loads(self.cli("proposals", "status").stdout)["flag"]["on"], True)          # on by default after install
        self.assertIn("0 open proposal(s)", self.cli("proposals").stdout)


class Answer(T3):
    def made(self):
        a, b, c = self.chain()
        self.night()
        return a, b, c, self.proposals()[0][0]

    def test_accept_writes_the_inference_infer_writes(self):
        a, b, c, pid = self.made()
        p = self.accept(pid)
        i = p.stdout.strip()
        r = self.payload(i)
        by_hand, _ = self.infer("A hand-made claim about queue results", *sorted(json.loads(self.sql("SELECT premises FROM proposal")[0][0])))
        h = self.payload(by_hand)
        self.assertEqual(set(r) - {"producer"}, set(h))                                                  # the same shape; the only extra key is the producer
        self.assertEqual((r["kind"], r["text"], r["producer"], r["agent"], r["bundle"], r["derived_from"]),
                         ("inference", PCLAIM, "reflect:haiku", "claude-code", h["bundle"], h["derived_from"]))
        self.assertEqual(self.edges(i), self.edges(by_hand))                                             # B1: origin agent, in revise.ORIGINS
        self.assertTrue({o for _, o in self.edges(i)} <= set(revise.ORIGINS))
        self.assertEqual(self.sql("SELECT root, sha FROM review_basis WHERE rid=?", i), self.sql("SELECT root, sha FROM review_basis WHERE rid=?", by_hand))
        self.assertEqual(self.sql("SELECT state, answered_by, inference FROM proposal"), [("accepted", "claude-code", i)])
        self.assertEqual(r["why"], "I read both premises and the single cached queue means no second read")
        self.assertIn("reflect:haiku, accepted by claude-code", self.cli("show", i).stdout)              # served labelled, producer and accepter named
        self.assertEqual(propose.start_line(self.state, "myproj"), "")                                    # answered: no line any more

    def test_accept_refusals_each_save_nothing(self):
        a, b, c, pid = self.made()
        n = lambda: self.sql("SELECT count(*) FROM records WHERE json_extract(payload,'$.kind')='inference'")
        self.assertIn("own words", self.cli("proposals", "accept", pid, "--why", " ", ok=False).stderr)    # empty why
        self.assertIn("copies the proposal", self.cli("proposals", "accept", pid, "--why", "the queue feeds one cached result", ok=False).stderr)
        self.assertEqual(n(), [(0,)])
        self.payload_set(a, text=A + " with a dead-letter queue")                                        # a premise changed since the proposal
        self.assertIn("is void", self.accept(pid, ok=False).stderr)
        self.assertEqual((n(), self.proposals()), ([(0,)], []))                                           # nothing saved, the void proposal is deleted

    def test_a_second_accept_is_refused_by_the_conditional_update(self):
        a, b, c, pid = self.made()
        self.accept(pid)
        self.assertIn("already accepted", self.accept(pid, why="another reason of my own entirely", ok=False).stderr)
        self.sql("UPDATE proposal SET state='proposed', inference=NULL WHERE id=?", pid)                  # the race: the loser read 'proposed', then another agent answered first
        self.sql("DELETE FROM records WHERE json_extract(payload,'$.kind')='inference'")
        for f in (self.vault / "notes/observed/inference").glob("*"):
            f.unlink()
        real = propose._get

        def stale(db, x):
            row = real(db, x)
            self.sql("UPDATE proposal SET state='rejected' WHERE id=?", pid)
            return row
        with mock.patch.object(propose, "_get", stale), self.assertRaisesRegex(ValueError, "answered meanwhile"):
            propose.accept(self.engine(), pid, "a third wording of my own for the record", "claude-code", "s1")
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE json_extract(payload,'$.kind')='inference'"), [(0,)])   # the whole save rolled back with the failed UPDATE
        self.assertEqual(self.sql("SELECT state FROM proposal"), [("rejected",)])

    def test_reject_keeps_a_tombstone_that_blocks_the_same_premise_set(self):
        a, b, c, pid = self.made()
        self.assertNotEqual(self.cli("proposals", "reject", pid, "--why", "", ok=False).returncode, 0)    # a reject needs a reason
        self.cli("proposals", "reject", pid, "--why", "the cache is per project here, so this does not follow")
        self.assertEqual(self.sql("SELECT state, why FROM proposal"), [("rejected", "the cache is per project here, so this does not follow")])
        self.new_night()
        self.answer = lambda cl: json.dumps({"proposals": [{"claim": "Another wording of the very same conclusion about queues", "rule": "r",
                                                             "premises": [{"id": cl[0]["id"], "span": cl[0]["text"][:20]}, {"id": cl[1]["id"], "span": cl[1]["text"][:20]}]}]})
        out = self.night()
        self.assertEqual((out["proposed"], out["dropped"]), (0, {"tombstone": 1}))                      # a paraphrase of the claim over the same premises is the same proposal


class Lifecycle(T3):
    def made(self):
        a, b, c = self.chain()
        self.night()
        return a, b, c, self.proposals()[0][0]

    def test_expiry_after_14_days_keeps_a_tombstone_and_the_line_goes(self):
        a, b, c, pid = self.made()
        self.assertEqual(propose.start_line(self.state, "myproj"), "1 proposed inferences: memrove proposals\n")
        old = (datetime.now(timezone.utc) - timedelta(days=propose.EXPIRY_DAYS + 1)).isoformat(timespec="seconds")
        self.sql("UPDATE proposal SET made_at=?", old)
        self.assertEqual(propose.start_line(self.state, "myproj"), "")                                    # read time: expired is not counted even before the scan runs
        revise.scan(self.engine(), self.state, force=True)
        self.assertEqual(self.sql("SELECT state, answered_by FROM proposal"), [("expired", "expiry")])
        self.assertIn("already expired", self.accept(pid, ok=False).stderr)

    def test_a_premise_change_voids_at_once_and_a_scan_voids_what_it_missed(self):
        a, b, c, pid = self.made()
        from memrove_v3_projections import update_record
        update_record(self.engine(), a, {"text": A + " with a dead-letter queue"})                       # the hook voids it in the same step
        self.assertEqual(self.proposals(), [])
        self.new_night()
        self.night()
        self.assertEqual(len(self.proposals()), 1)
        self.payload_set(b, status="retired")                                                              # a close that reached the store another way: the scan reaps it
        self.assertEqual(propose.start_line(self.state, "myproj"), "")
        revise.scan(self.engine(), self.state, force=True)
        self.assertEqual(self.sql("SELECT count(*) FROM proposal"), [(0,)])

    def test_hard_forget_of_a_premise_deletes_the_proposals_built_on_it(self):
        a, b, c, pid = self.made()
        self.core().forget(a, "hard")
        self.assertEqual(self.sql("SELECT count(*) FROM proposal"), [(0,)])
        self.assertNotIn("zebrafish queue for", json.dumps(self.sql("SELECT * FROM proposal")))

    def test_the_forget_check_of_a_backup_and_the_backup_itself_know_the_table(self):
        a, b, c, pid = self.made()
        import memrove_v3_backup as backup
        import memrove_v3_forgetscan as forgetscan
        import sqlite3
        dest = self.state.parent / "bk"
        backup.backup(self.vault, self.state, dest)
        with sqlite3.connect(dest / "state" / "memory.sqlite3") as db:
            self.assertEqual(db.execute("SELECT count(*) FROM proposal").fetchone(), (1,))                # the only copy of the spans travels with every backup
            db.execute("INSERT INTO forgotten(hash, id, ts) VALUES (?,?,?)", (f"id:{a}", a, "2026-12-13"))
        self.assertIn(f"memory.sqlite3:proposal:{pid}", forgetscan.derived_left(dest / "state"))        # a snapshot that kept a proposal on a forgotten premise is caught

    def test_g4_at_most_five_open_per_project_and_one_line(self):
        a, b, c = self.chain()
        d = self.prem("Pin the gamma queue client version")
        ids = [a, b, c, d]
        cluster = {"project": "myproj", "records": {i: self.payload(i) for i in ids}, "ids": ids}
        pairs = [sorted((x, y)) for k, x in enumerate(ids) for y in ids[k + 1:]]   # six distinct premise sets
        with self.core().store._connect() as db:
            propose.ensure(db)
            made = [propose.store(db, {"claim": f"Distinct conclusion about unrelated {w} matters", "rule": "r", "ids": pair, "spans": {}}, cluster, "reflect:haiku", [])
                    for pair, w in zip(pairs, ("gamma", "delta", "sigma", "kappa", "omega", "lambda"))]
        self.assertEqual(made, [None] * 5 + ["open-cap"])
        self.assertEqual(self.sql("SELECT count(*) FROM proposal"), [(5,)])
        self.sql("UPDATE proposal SET premises=?", json.dumps({i: revise.sha_of(self.payload(i)) for i in ids}))
        self.assertEqual(propose.start_line(self.state, "myproj"), "5 proposed inferences: memrove proposals\n")   # one line, however many
        import memrove_v3_hook as hook
        _, slots = hook.session_start(self.state, {"source": "startup", "cwd": str(self.proj)}, self.vault)
        self.assertEqual(slots["proposals"].count("\n"), 1)
        self.assertEqual(propose.start_line(self.state, "other"), "")
        out = self.night()                                                                                  # a project at its cap costs no call
        self.assertEqual((out["stop"], out["dropped"], self.calls), ("open-cap", {"open-cap": 1}, []))


class Gate(T3):
    def touch(self, day):   # the day's records are "of the day": every date field of the premises moves to it
        for (i, p) in self.sql("SELECT id, payload FROM records"):
            r = json.loads(p)
            self.payload_set(i, **{f: day for f in G.DATE_FIELDS if r.get(f)})

    def test_14_completed_nights_below_30_percent_turn_the_flag_off_and_the_pass_makes_no_call(self):
        self.chain()
        first = datetime.now().date()
        for n in range(propose.NIGHTS):
            day = (first + timedelta(days=n)).isoformat()
            self.touch(day)
            out = self.night(today=day)
            self.assertEqual((out["completed"], out["gate"]["verdict"]), (1, "off" if n == propose.NIGHTS - 1 else "pending"), n)
            for pid, in self.sql("SELECT id FROM proposal WHERE state='proposed'"):
                self.cli("proposals", "reject", pid, "--why", f"does not follow, night {n}")
        self.assertEqual((out["gate"]["share"], out["gate"]["flag"]), (0.0, "turned off by g3"))
        f = json.loads((self.state / "t3-flag.json").read_text())
        self.assertEqual((f["on"], f["writer"]), (False, "g3"))
        calls = len(self.calls)
        day = (first + timedelta(days=propose.NIGHTS)).isoformat()
        self.touch(day)
        out = self.night(today=day)
        self.assertEqual((out["stop"], len(self.calls)), ("flag-off", calls))                            # off: no call, and the night is logged with its stop reason
        self.assertEqual(self.sql("SELECT completed, stop FROM t3_night WHERE day=?", day), [(0, "flag-off")])
        refused = self.cli("proposals", "on", ok=False)                                                   # only the owner turns it on, with their own words
        self.assertIn("only the owner", refused.stderr)
        self.assertFalse(json.loads((self.state / "t3-flag.json").read_text())["on"])
        propose.set_flag(self.state, True, "owner", "owner said so")                                      # the CLI hands this to a verified quote
        self.assertTrue(propose.flag(self.state)["on"])

    def test_a_good_share_keeps_t3_on_and_outage_nights_do_not_count(self):
        self.chain()
        with self.core().store._connect() as db:
            propose.ensure(db)
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for n in range(propose.NIGHTS):
                db.execute("INSERT INTO t3_night VALUES (?,?,?,?,?,?,?,?,?)", (f"2026-01-{n + 1:02d}", 1, None, 1000, 1, 1, 1, "{}", now))
            for n in range(5):   # nights with no answer: the model did not run
                db.execute("INSERT INTO t3_night VALUES (?,?,?,?,?,?,?,?,?)", (f"2026-02-{n + 1:02d}", 0, "usage-unreadable", 0, 0, 0, 0, "{}", now))
            for k, st in enumerate(("accepted", "accepted", "rejected", "expired", "expired")):   # the last expiry was never shown to anybody
                db.execute("INSERT INTO proposal(id,pkey,project,claim,rule,premises,spans,producer,state,made_at,inputs,shown_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                           (f"p{k}", f"k{k}", "myproj", "c", "r", "{}", "{}", "reflect:haiku", st, now, "[]", None if k == 4 else now))
            g = propose.gate(db, self.state)
        self.assertEqual((g["nights"], g["share"], g["verdict"], g["tokens_per_accepted"]), (14, 0.5, "ok", 7000))
        self.assertEqual(g["expired_unseen"], 1)


class Audit(T3):
    """State-audit fixes (docs/state/2026-12-13-state-audit-t3-build.md bugs 1-6)."""
    def usage(self):
        return json.loads((self.state / "reflect-usage.json").read_text())

    def test_1_an_unreadable_flag_is_a_logged_stop_not_an_exception(self):
        self.chain()
        (self.state / "t3-flag.json").write_text("{torn")
        out = self.night()
        self.assertEqual((out["stop"], self.calls), ("flag-unreadable", []))
        self.assertEqual(self.sql("SELECT completed, stop FROM t3_night"), [(0, "flag-unreadable")])
        self.assertEqual(out["gate"]["verdict"], "pending")

    def test_2_an_exception_in_the_pass_logs_stop_error_and_gives_back_the_call_in_flight(self):
        self.chain()
        with mock.patch.object(propose, "store", side_effect=sqlite3.OperationalError("database is locked")):
            out = self.night()
        self.assertEqual((out["stop"], out["error"]), ("error", "OperationalError: database is locked"))
        self.assertEqual(self.sql("SELECT completed, stop FROM t3_night"), [(0, "error")])
        booked = self.usage()["t3"]
        self.assertEqual(booked, out["tokens"])                                                           # the call ran: its tokens stay booked
        self.new_night()
        with mock.patch.object(llm, "call", side_effect=RuntimeError("boom")):                            # the call itself broke: nothing was spent
            out = self.night()
        self.assertEqual((out["stop"], out["tokens"], out["clusters"]), ("error", 0, 0))
        self.assertEqual(self.usage()["t3"], booked)                                                      # given back

    def test_2b_trouble_before_the_pass_still_logs_the_night(self):   # diff-review-29 I1
        self.chain()
        with mock.patch.object(propose, "reap", side_effect=sqlite3.OperationalError("database is locked")):
            out = self.night()
        self.assertEqual((out["stop"], self.calls), ("error", []))
        self.assertEqual(self.sql("SELECT completed, stop FROM t3_night"), [(0, "error")])

    def test_2c_the_owner_on_replaces_an_unreadable_flag(self):
        self.state.mkdir(parents=True, exist_ok=True)
        (self.state / "t3-flag.json").write_text("{torn")
        self.assertFalse(propose.set_flag(self.state, False, "g3", "late", expect={"on": True}))
        self.assertTrue(propose.set_flag(self.state, True, "owner", "fix the flag"))
        self.assertEqual((propose.flag(self.state)["on"], propose.flag(self.state)["writer"]), (True, "owner"))

    def test_3_a_rewritten_premise_allows_a_new_proposal_and_a_void_one_cannot_be_answered(self):
        a, b, c = self.chain()
        self.night()
        pid = self.proposals()[0][0]
        self.payload_set(a, text=A + " plus the dead letter queue")                                       # void, the scan has not run
        self.assertIn("is void", self.cli("proposals", "reject", pid, "--why", "premise changed so this is stale", ok=False).stderr)
        self.assertEqual(self.sql("SELECT count(*) FROM proposal"), [(0,)])                               # deleted, no tombstone over the new text
        self.new_night()
        self.assertEqual(self.night()["proposed"], 1)
        old = (datetime.now(timezone.utc) - timedelta(days=propose.EXPIRY_DAYS + 6)).isoformat(timespec="seconds")
        self.sql("UPDATE proposal SET made_at=?", old)                                                    # expired: a tombstone for these texts ...
        with self.core().store._connect() as db:
            propose.reap(db)
        self.assertEqual(self.sql("SELECT state FROM proposal"), [("expired",)])
        self.new_night()
        self.assertEqual(self.night()["dropped"], {"tombstone": 1})
        self.payload_set(a, text=A + " plus a second rewrite")                                            # ... until a premise is rewritten again
        self.new_night()
        o = self.night()
        self.assertEqual(o["proposed"], 1, o)

    def test_4_an_expiry_counts_in_the_share_only_when_a_session_start_line_showed_it(self):
        a, b, c = self.chain()
        self.night()
        old = (datetime.now(timezone.utc) - timedelta(days=propose.EXPIRY_DAYS + 6)).isoformat(timespec="seconds")
        self.sql("UPDATE proposal SET made_at=?", old)
        with self.core().store._connect() as db:
            propose.reap(db)
            g = propose.gate(db, self.state)
        self.assertEqual((g["expired"], g["expired_unseen"], g["share"]), (0, 1, None))                   # nobody saw it: not a verdict
        self.sql("DELETE FROM proposal")
        self.new_night()
        self.night()
        self.assertEqual(self.sql("SELECT shown_at FROM proposal"), [(None,)])
        self.assertTrue(propose.start_line(self.state, "myproj"))
        shown = self.sql("SELECT shown_at FROM proposal")[0][0]
        self.assertTrue(shown)
        propose.start_line(self.state, "myproj")
        self.assertEqual(self.sql("SELECT shown_at FROM proposal"), [(shown,)])                           # the first showing is kept
        self.sql("UPDATE proposal SET made_at=?", old)
        with self.core().store._connect() as db:
            propose.reap(db)
            g = propose.gate(db, self.state)
        self.assertEqual((g["expired"], g["expired_unseen"], g["share"]), (1, 0, 0.0))

    def test_5_two_writers_lose_no_tokens_and_an_unreadable_file_stops_both_lanes(self):
        import memrove_v3_reflect as reflect
        from concurrent.futures import ThreadPoolExecutor
        today = datetime.now().date().isoformat()
        self.state.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(4) as ex:   # reflect's lane and T3's lane book into the same file
            list(ex.map(lambda n: [reflect.book(self.state, today, 1, t3=bool(n % 2)) for _ in range(25)], range(4)))
        self.assertEqual((self.usage()["tokens"], self.usage()["t3"]), (100, 50))
        (self.state / "reflect-usage.json").write_text(json.dumps({"day": today, "tokens": 50000}))        # a writer that is not ours lands between two bookings
        self.assertEqual(reflect.book(self.state, today, 300, t3=True)["tokens"], 50300)
        (self.state / "reflect-usage.json").write_text("{torn")
        for lane in (lambda: reflect.book(self.state, today, 1), lambda: propose.night(self.core(), today=today)):
            try:
                out = lane()
            except reflect.UsageUnreadable:
                continue
            self.assertEqual(out["stop"], "usage-unreadable")
        self.assertEqual((self.state / "reflect-usage.json").read_text(), "{torn")                        # never reset

    def test_6_g3_off_never_overwrites_a_newer_owner_on_and_an_agent_cannot_turn_it_on(self):
        self.chain()
        propose.set_flag(self.state, True, "owner", "first window")
        seen = propose.flag(self.state)
        propose.set_flag(self.state, True, "owner", "second window")                                      # the owner turns it on again after the window G3 judged
        self.assertFalse(propose.set_flag(self.state, False, "g3", "late verdict", expect=seen))
        self.assertEqual((propose.flag(self.state)["on"], propose.flag(self.state)["writer"]), (True, "owner"))
        self.assertTrue(propose.set_flag(self.state, False, "g3", "share 0.1", expect=propose.flag(self.state)))
        self.cli("proposals", "off", "--why", "an agent says so")
        self.assertEqual(propose.flag(self.state)["writer"], "g3")                                        # an off over an off keeps the first writer
        with self.assertRaisesRegex(ValueError, "only the owner"):
            propose.set_flag(self.state, True, "claude-code", "x")
        self.assertFalse(propose.flag(self.state)["on"])
        propose.set_flag(self.state, True, "owner", "again")
        self.cli("proposals", "off", "--why", "the agent turns it off")
        self.assertEqual(propose.flag(self.state)["writer"], "claude-code")                               # an agent may turn it off, and it is recorded
        # in a night: the owner's on lands during the pass, G3's verdict is off
        propose.set_flag(self.state, True, "owner", "window")
        off = {"nights": 14, "share": 0.0, "verdict": "off"}

        def owner_on(system, payload, vault=None):
            propose.set_flag(self.state, True, "owner", "window two")
            return json.dumps({"proposals": []}), 0.0, None
        with mock.patch.object(llm, "RUNNER", owner_on), mock.patch.object(propose, "gate", return_value=off):
            out = self.night()
        self.assertIn("left alone", out["gate"]["flag"])
        self.assertTrue(propose.flag(self.state)["on"])

    def test_7_the_start_line_and_reject_take_the_reader_filter_and_get_escapes_like(self):
        a, b, c, = self.chain()
        self.night()
        pid = self.proposals()[0][0]
        self.assertEqual(propose.start_line(self.state, "myproj", ok=lambda i: i != a), "")               # a premise the reader may not see: not counted
        self.assertTrue(propose.start_line(self.state, "myproj", ok=lambda i: True))
        with self.assertRaisesRegex(ValueError, "not visible"):
            propose.reject(self.engine(), pid, "my own reason for it", "claude-code", ok=lambda i: i != a)
        self.assertEqual(self.sql("SELECT state FROM proposal"), [("proposed",)])
        with self.core().store._connect() as db:
            for bad in ("%", "prop-%", "p_op", "_"):
                with self.assertRaisesRegex(ValueError, "no such proposal"):
                    propose._get(db, bad)
            self.assertEqual(propose._get(db, pid[:8])["id"], pid)
