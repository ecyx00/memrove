#!/usr/bin/env python3
"""`memrove dashboard`: the real server on a fixture store, through HTTP (token, loopback, three views, tombstone/undo/erase, chat delete, personal-data counts) and the real CLI."""
import contextlib
import zipfile
import http.client
import json
import os
import signal
import subprocess
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
sys.path.insert(0, str(ROOT / "tests"))
sys.dont_write_bytecode = True
import memrove_core  # noqa: E402
import memrove_v3_chatlog as chatlog  # noqa: E402
import memrove_v3_chatsearch as chatsearch  # noqa: E402
import memrove_v3_dashboard as dash  # noqa: E402
import memrove_v3_delete as delete  # noqa: E402
import memrove_v3_imports as imports  # noqa: E402
from v3_revise_test import A_TEXT, B_TEXT, Cli  # noqa: E402

MAIL, PHONE, CARD, TCNO = "ayse.demir@gmail.com", "0532 123 45 67", "4111 1111 1111 1111", "10000000146"   # passes the Turkish id checksum


class Dashboard(Cli):
    def setUp(self):
        super().setUp()
        self.a, _ = self.save(A_TEXT, "--rests-on", "none")
        self.b, _ = self.save(B_TEXT + f" Contact {MAIL}.", "--rests-on", "none")
        chatlog.append(self.state, [{"kind": "user", "text": f"call me on {PHONE} about the zebrafish thing", "date": "2026-10-07T10:00:00+00:00", "src": "claude", "sid": "sess-a", "k": "c:1"},
                                    {"kind": "assistant", "text": "noted, the zebrafish thing is kept private", "date": "2026-10-07T10:01:00+00:00", "src": "claude", "sid": "sess-a", "k": "c:2"},
                                    {"kind": "user", "text": "an unrelated chat about kayaking routes", "date": "2026-10-08T10:00:00+00:00", "src": "claude", "sid": "sess-b", "k": "c:3"}])
        chatsearch.sync(self.state)
        db = imports._db(self.state)
        db.executemany("INSERT INTO x(id,src,session,project,date,kind,text) VALUES (?,?,?,?,?,?,?)", [
            ("g1", "chatgpt", "gpt-1", None, "2025-01-01T10:00:00", "user", f"my card is {CARD} and my id is {TCNO}, mail {MAIL}"),
            ("g2", "chatgpt", "gpt-1", None, "2025-01-01T10:01:00", "assistant", "please do not share a card number like that"),
            ("g3", "chatgpt", "gpt-2", None, "2025-01-02T10:00:00", "user", "a recipe for lentil soup, ts 1700000000000, and 4111 1111 1111 1112"),
            ("c1", "cursor", "cur-1", None, "2025-02-01T10:00:00", "user", "refactor the parser module please")])
        db.commit()
        db.close()
        self.srv = dash.make_server(self.state, lambda: memrove_core.Core(self.vault, self.state))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

    def call(self, method, path, body=None, token=True, host=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=60)
        sep = "&" if "?" in path else "?"
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if host:
            headers["Host"] = host
        conn.request(method, path + (f"{sep}t={self.srv.token}" if token else ""), json.dumps(body) if body is not None else None, headers)
        r = conn.getresponse()
        data = r.read().decode()
        conn.close()
        return r.status, (json.loads(data) if r.getheader("Content-Type", "").startswith("application/json") else data)

    def audit(self):
        return delete.rows(self.state)

    def export(self, mail="bob@gmail.com"):
        """A ChatGPT export zip under the fake home, imported for real (imports.run): conv-1 holds an email, conv-2 does not."""
        home = Path(self.env["HOME"])
        node = lambda i, parent, role, t, text: {"id": i, "parent": parent, "message": {"author": {"role": role}, "create_time": t, "content": {"content_type": "text", "parts": [text]}}}
        convs = [{"conversation_id": "conv-1", "current_node": "b", "mapping": {"a": node("a", None, "user", 1700000000.0, f"my mail is {mail} please keep it"), "b": node("b", "a", "assistant", 1700000010.0, "noted, I will keep it")}},
                 {"conversation_id": "conv-2", "current_node": "d", "mapping": {"c": node("c", None, "user", 1700000100.0, "tell me about kayaking"), "d": node("d", "c", "assistant", 1700000110.0, "kayaks are boats")}}]
        (home / "Desktop/web-chats").mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(home / "Desktop/web-chats/e.zip", "w") as z:
            z.writestr("conversations.json", json.dumps(convs))
        self.srv.home = home
        return imports.run(self.state, home, only="chatgpt")["chatgpt"]

    def xrows(self, where="1", *a):
        with contextlib.closing(__import__("sqlite3").connect(self.state / "chatlog/imports.db")) as db:
            return db.execute(f"SELECT id, session FROM x WHERE {where}", a).fetchall(), db.execute("SELECT count(*) FROM xfts").fetchone()[0]

    def test_no_token_is_403_and_the_server_is_loopback_only(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")
        self.assertEqual(self.srv.socket.getsockname()[0], "127.0.0.1")
        for method, path in (("GET", "/"), ("GET", "/api/records"), ("GET", "/api/pii"), ("POST", "/api/record/delete")):
            self.assertEqual(self.call(method, path, {} if method == "POST" else None, token=False)[0], 403, path)
        conn = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1])
        conn.request("GET", "/api/records?t=wrong")
        self.assertEqual(conn.getresponse().status, 403)
        self.assertEqual(self.call("GET", "/api/records", host="evil.example:80")[0], 403)   # DNS rebinding: a right token with another Host
        self.assertEqual(self.call("GET", "/")[0], 200)
        self.assertEqual(self.sql("SELECT json_extract(payload,'$.status') FROM records WHERE id=?", self.a), [("active",)])

    def test_page_has_no_outside_request(self):
        _, page = self.call("GET", "/")
        for needle in ("http://", "https://", " src=", "@import", "<link", "url("):
            self.assertNotIn(needle, page)

    def test_cli_serves_with_a_token_and_stops_on_sigint(self):
        p = subprocess.Popen([sys.executable, str(ROOT / "scripts/memrove_v3.py"), "--vault", str(self.vault), "--state", str(self.state), "dashboard", "--no-open"],
                             env=self.env, stdout=subprocess.PIPE, text=True)
        try:
            line = p.stdout.readline()
            url = line.split(": ", 1)[1].strip()
            host, rest = url.removeprefix("http://").split("/", 1)
            self.assertTrue(host.startswith("127.0.0.1:"))
            for path, want in ((rest, 200), ("?t=nope", 403), ("", 403)):
                c = http.client.HTTPConnection(host)
                c.request("GET", "/" + path)
                self.assertEqual(c.getresponse().status, want, path)
        finally:
            p.send_signal(signal.SIGINT)
            self.assertEqual(p.wait(30), 0)
            p.stdout.close()

    def test_records_view_filters_and_opens_one(self):
        _, d = self.call("GET", "/api/records")
        self.assertEqual({r["id"] for r in d["rows"]}, {self.a, self.b})
        self.assertEqual(d["facets"]["kind"], {"decision": 2})
        _, d = self.call("GET", "/api/records?q=kayak")
        self.assertEqual(d["total"], 0)
        _, d = self.call("GET", f"/api/records?q={MAIL}&kind=decision&status=active")
        self.assertEqual([r["id"] for r in d["rows"]], [self.b])
        self.assertEqual(self.call("GET", "/api/records?status=deleted_by_user")[1]["total"], 0)
        _, one = self.call("GET", f"/api/record?id={self.b}")
        self.assertIn(MAIL, one["payload"]["text"])
        self.assertEqual(self.call("GET", "/api/record?id=nope")[0], 400)

    def test_tombstone_undo_and_erase_through_http_show_in_the_store_and_the_audit(self):
        code, r = self.call("POST", "/api/record/delete", {"id": self.a, "mode": "tombstone", "why": "wrong"})
        self.assertEqual(code, 200, r)
        self.assertEqual(self.payload(self.a)["status"], "deleted_by_user")
        self.assertNotIn(self.a, self.cli("search", "zebrafish").stdout)
        self.assertEqual(self.call("GET", "/api/records?status=deleted_by_user")[1]["total"], 1)
        code, r = self.call("POST", "/api/record/delete", {"id": self.a, "mode": "undo"})
        self.assertEqual(code, 200, r)
        self.assertEqual(self.payload(self.a)["status"], "active")
        for body in ({"id": self.a, "mode": "hard"}, {"id": self.a, "mode": "hard", "confirm": "yes"}):   # refused without the typed word
            code, r = self.call("POST", "/api/record/delete", body)
            self.assertEqual(code, 400, r)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE id=?", self.a), [(1,)])
        code, r = self.call("POST", "/api/record/delete", {"id": self.a, "mode": "hard", "confirm": "erase", "why": "the owner chose it"})
        self.assertEqual(code, 200, r)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE id=?", self.a), [(0,)])
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE id=?", self.b), [(1,)])
        rows = self.audit()
        self.assertEqual([(x["mode"], x["actor"], x["state"]) for x in rows], [("tombstone", "owner-dashboard", "done"), ("undo", "owner-dashboard", "done"), ("hard", "owner-dashboard", "done")])
        self.assertEqual([x["why"] for x in rows][0], "wrong")
        self.assertEqual(len(self.call("GET", "/api/audit")[1]), 3)

    def test_chat_views_group_by_source_and_session(self):
        _, src = self.call("GET", "/api/chat/sources")
        self.assertEqual({(s["store"], s["src"]): (s["messages"], s["sessions"]) for s in src},
                         {("imports", "chatgpt"): (3, 2), ("imports", "cursor"): (1, 1), ("chatlog", "claude"): (3, 2)})
        _, ses = self.call("GET", "/api/chat/sessions?store=imports&src=chatgpt")
        self.assertEqual({s["session"]: s["n"] for s in ses}, {"gpt-1": 2, "gpt-2": 1})
        _, msgs = self.call("GET", "/api/chat/session?store=imports&src=chatgpt&session=gpt-1")
        self.assertEqual([m["id"] for m in msgs], ["g1", "g2"])

    def test_erasing_one_chat_log_message_does_not_forget_its_whole_session(self):   # diff-review-35
        import memrove_v3_trace as trace
        from unittest import mock
        with mock.patch.object(trace, "forget_session") as fs, mock.patch.object(trace, "hide_text", return_value=1) as ht:
            code, r = self.call("POST", "/api/chat/delete", {"store": "chatlog", "src": "claude", "session": "sess-a", "ids": [0], "mode": "erase", "confirm": "erase", "why": "one message"})
            self.assertEqual(code, 200, r)
            fs.assert_not_called()
            self.assertTrue(any(c.args[1] for c in ht.call_args_list))   # the chosen message's text left the trace lane
            code, r = self.call("POST", "/api/chat/delete", {"store": "chatlog", "src": "claude", "session": "sess-a", "mode": "erase", "confirm": "erase", "why": "whole session"})
            self.assertEqual(code, 200, r)
            fs.assert_called_once()

    def test_deleting_chat_sessions_hides_them_and_audits_with_the_actor(self):
        body = {"store": "imports", "src": "chatgpt", "session": "gpt-1"}
        self.assertEqual(self.call("POST", "/api/chat/delete", body)[0], 400)   # no typed word
        self.assertEqual(len(imports.rows(self.state)), 4)
        code, r = self.call("POST", "/api/chat/delete", {**body, "confirm": "erase", "why": "personal data"})
        self.assertEqual((code, r["hidden"]), (200, 2), r)
        self.assertEqual(sorted(i for i, *_ in imports.rows(self.state)), ["c1", "g3"])   # readers no longer return them; gpt-2 and cursor stay
        self.assertEqual(self.call("GET", "/api/chat/sessions?store=imports&src=chatgpt")[1][0]["session"], "gpt-2")
        # the chat log: one message, then the whole session
        code, r = self.call("POST", "/api/chat/delete", {"store": "chatlog", "src": "claude", "session": "sess-a", "ids": [0], "confirm": "erase"})
        self.assertEqual((code, r["hidden"]), (200, 1), r)
        self.assertEqual(chatlog.hidden(self.state), {0})
        self.assertEqual(self.sql("SELECT 1"), [(1,)])
        code, r = self.call("POST", "/api/chat/delete", {"store": "chatlog", "src": "claude", "session": "sess-a", "confirm": "erase"})
        self.assertEqual((code, r["hidden"]), (200, 2), r)
        self.assertEqual(chatlog.hidden(self.state), {0, 1})
        with contextlib.closing(__import__("sqlite3").connect(self.state / "chatlog/search.db")) as db:
            self.assertEqual([i for i, in db.execute("SELECT id FROM m")], [2])   # the search row of the hidden session is gone, sess-b stays
        self.assertEqual([(x["mode"], x["actor"], x["state"], x["count"]) for x in self.audit()], [("hide", "owner-dashboard", "done", 2), ("hide", "owner-dashboard", "done", 1), ("hide", "owner-dashboard", "done", 2)])
        self.assertEqual(self.call("POST", "/api/chat/delete", {"store": "imports", "src": "chatgpt", "session": "nope", "confirm": "erase"})[0], 400)   # nothing matches

    def test_personal_data_counts_by_source_and_hits(self):
        _, d = self.call("GET", "/api/pii")
        n = {(c["store"], c["source"], c["pattern"]): c["n"] for c in d["counts"]}
        self.assertEqual(n, {("records", "memrove-cli", "email"): 1, ("chatlog", "claude", "phone"): 1,
                             ("imports", "chatgpt", "card"): 1, ("imports", "chatgpt", "email"): 1, ("imports", "chatgpt", "id11"): 1})   # the 13-digit timestamp and the card failing Luhn are no hit
        hit = [x for x in d["hits"] if x["pattern"] == "phone"][0]
        self.assertEqual((hit["match"], hit["store"], hit["session"]), (PHONE, "chatlog", "sess-a"))
        _, only = self.call("GET", "/api/pii?store=imports&pattern=card")
        self.assertEqual([(x["id"], x["match"]) for x in only["hits"]], [("g1", CARD)])
        self.call("POST", "/api/chat/delete", {"store": "imports", "src": "chatgpt", "session": "gpt-1", "confirm": "erase"})
        _, d = self.call("GET", "/api/pii")
        self.assertNotIn("imports", {c["store"] for c in d["counts"]})   # the deleted session no longer counts

    def erase(self, body):
        return self.call("POST", "/api/chat/delete", {"mode": "erase", "confirm": "erase", **body})

    def test_erasing_an_imported_session_removes_the_rows_and_a_reimport_skips_them(self):
        self.assertEqual(self.export()["added"], 4)
        rows, fts = self.xrows("src='chatgpt'")
        self.assertEqual((len(rows), fts), (7, 4))   # 3 fixture rows + 4 imported; the fixture rows have no FTS entry
        self.assertEqual(self.call("POST", "/api/chat/delete", {"mode": "erase", "store": "imports", "src": "chatgpt", "session": "conv-1"})[0], 400)   # no typed word
        self.assertEqual(len(self.xrows("session='conv-1'")[0]), 2)
        code, r = self.erase({"store": "imports", "src": "chatgpt", "session": "conv-1"})
        self.assertEqual((code, r["hidden"], r["erased"]), (200, 2, 2), r)
        rows, fts = self.xrows()
        self.assertEqual(sorted(s for _, s in rows if s.startswith("conv")), ["conv-2", "conv-2"])
        self.assertEqual(fts, 2)   # its FTS entries went with the rows
        raw = (self.state / "chatlog/imports.db").read_bytes() + (self.state / "chatlog/imports.db-wal").read_bytes() if (self.state / "chatlog/imports.db-wal").exists() else (self.state / "chatlog/imports.db").read_bytes()
        self.assertNotIn(b"bob@gmail.com", raw)   # the text is not left in freed pages
        again = self.export()   # a rerun of the import: the erased rows are skipped, not read in again
        self.assertEqual((again["added"], again["skipped"]), (0, 2))   # the two erased messages are skipped; conv-2 is already there
        self.assertEqual(self.xrows("session='conv-1'")[0], [])
        self.assertEqual(imports.rows(self.state, ids=[i for i, _ in self.xrows("session='conv-1'")[0]]), [])
        self.assertNotIn("conv-1", {s["session"] for s in self.call("GET", "/api/chat/sessions?store=imports&src=chatgpt")[1]})
        last = self.audit()[-1]
        self.assertEqual((last["mode"], last["actor"], last["state"], last["count"]), ("erase", "owner-dashboard", "done", 2))
        self.assertNotIn("bob@gmail.com", json.dumps(self.audit()))

    def test_erasing_one_imported_message_and_a_whole_source(self):
        self.export()
        code, r = self.erase({"store": "imports", "src": "chatgpt", "session": "conv-2", "ids": [self.xrows("session='conv-2' AND kind='user'")[0][0][0]]})
        self.assertEqual((code, r["erased"]), (200, 1), r)
        self.assertEqual(len(self.xrows("session='conv-2'")[0]), 1)
        self.assertEqual(self.call("POST", "/api/chat/delete", {"mode": "erase", "confirm": "erase", "store": "imports", "src": "cursor"})[0], 400)   # a source needs all: true
        code, r = self.erase({"store": "imports", "src": "chatgpt", "all": True})
        self.assertEqual((code, r["erased"]), (200, 6), r)
        self.assertEqual(self.xrows("src='chatgpt'")[0], [])
        self.assertEqual(len(self.xrows("src='cursor'")[0]), 1)   # another source is untouched
        self.assertEqual((self.export()["added"]), 0)
        self.assertEqual([x["mode"] for x in self.audit()], ["erase", "erase"])

    def test_erasing_chat_log_messages_blanks_memroves_copy_and_leaves_transcripts(self):
        home = Path(self.env["HOME"])
        transcript = home / ".claude/projects/p/sess-a.jsonl"
        transcript.parent.mkdir(parents=True)
        transcript.write_text(json.dumps({"type": "user", "message": {"content": f"call me on {PHONE}"}}) + "\n")
        before = transcript.read_bytes()
        self.srv.home = home
        day = self.state / "chatlog/main/2026-12-15.jsonl"
        files = sorted((self.state / "chatlog/main").glob("*.jsonl"))
        self.assertIn(PHONE, "".join(f.read_text() for f in files))
        code, r = self.erase({"store": "chatlog", "src": "claude", "session": "sess-a", "ids": [0]})
        self.assertEqual((code, r["hidden"], r["erased"]), (200, 1, 1), r)
        self.assertNotIn(PHONE, "".join(f.read_text() for f in files))   # the text is gone from the day file
        self.assertIn("kept private", "".join(f.read_text() for f in files))   # the other message of the session is not
        with contextlib.closing(__import__("sqlite3").connect(self.state / "chatlog/search.db")) as db:
            self.assertEqual(sorted(i for i, in db.execute("SELECT id FROM m")), [1, 2])
            self.assertEqual(db.execute("SELECT count(*) FROM fts").fetchone()[0], 2)
        lines = [json.loads(x) for f in files for x in f.read_text().splitlines()]
        self.assertEqual([x["i"] for x in lines], [0, 1, 2])   # ids stay positions
        self.assertEqual(lines[0]["k"], "c:1")   # its dedupe key stays: an ingest does not add it again
        code, r = self.erase({"store": "chatlog", "src": "claude", "all": True})
        self.assertEqual((code, r["hidden"]), (200, 3), r)
        self.assertNotIn("kayaking", "".join(f.read_text() for f in files))
        self.assertEqual(self.call("GET", "/api/chat/sources")[1] and [s for s in self.call("GET", "/api/chat/sources")[1] if s["store"] == "chatlog" and s["src"] == "claude"], [])
        self.assertEqual(transcript.read_bytes(), before)   # the owner's transcript is never touched
        self.assertEqual([(x["mode"], x["actor"], x["state"]) for x in self.audit()], [("erase", "owner-dashboard", "done")] * 2)

    def test_personal_data_drill_down_and_select_all_erase(self):
        self.export()
        _, d = self.call("GET", "/api/pii?store=imports&source=chatgpt&pattern=email")
        self.assertEqual(sorted(x["session"] for x in d["hits"]), ["conv-1", "gpt-1"])
        self.assertTrue(all("@" in x["match"] and x["pre"] is not None for x in d["hits"]))
        items = [{k: x[k] for k in ("store", "source", "id", "session")} for x in d["hits"]]
        self.assertEqual(self.call("POST", "/api/bulk", {"items": items, "action": "erase"})[0], 400)   # no typed word
        code, r = self.call("POST", "/api/bulk", {"items": items, "action": "erase", "confirm": "erase"})
        self.assertEqual((code, r["messages"], r["errors"]), (200, 2, []), r)
        self.assertEqual(self.xrows("id IN (?,?)", *[x["id"] for x in d["hits"]])[0], [])
        _, d = self.call("GET", "/api/pii?store=imports&source=chatgpt&pattern=email")
        self.assertEqual(d["hits"], [])
        # records: the row of the email record, then a chat-log hit hidden (not erased)
        _, rec = self.call("GET", "/api/pii?store=records&source=memrove-cli&pattern=email")
        self.assertEqual([x["id"] for x in rec["hits"]], [self.b])
        code, r = self.call("POST", "/api/bulk", {"items": [{"store": "records", "source": "memrove-cli", "id": self.b, "session": None}], "action": "erase", "confirm": "erase"})
        self.assertEqual((code, r["records"]), (200, 1), r)
        self.assertEqual(self.sql("SELECT count(*) FROM records WHERE id=?", self.b), [(0,)])
        code, r = self.call("POST", "/api/bulk", {"items": [{"store": "chatlog", "source": "claude", "id": 0, "session": "sess-a"}], "action": "delete", "confirm": "erase"})
        self.assertEqual((code, r["messages"]), (200, 1), r)
        self.assertEqual(chatlog.hidden(self.state), {0})
        self.assertEqual({(x["mode"], x["actor"]) for x in self.audit()}, {("erase", "owner-dashboard"), ("hard", "owner-dashboard"), ("hide", "owner-dashboard")})

    def test_the_command_line_erase_uses_the_pages_code(self):
        q = ("--user", "--quote", "unrelated chat about kayaking routes")   # the owner's words, in the chat log (message 2)
        run = lambda *a, ok=True: self.cli("delete", "--chat-message", *a, ok=ok)
        self.assertNotEqual(run("g1", "--hard", "--why", "pii", ok=False).returncode, 0)   # --hard needs the owner quote
        self.assertNotEqual(run("g1", "imports:nope", "--hard", "--why", "pii", *q, ok=False).returncode, 0)   # an unknown ref changes nothing
        self.assertEqual(len(self.xrows("id='g1'")[0]), 1)
        dry = json.loads(run("g1", "g2", "chatlog:0", "--dry").stdout)
        self.assertEqual(sorted((g["store"], g["src"], g["session"], g["n"]) for g in dry["groups"]), [("chatlog", "claude", "sess-a", 1), ("imports", "chatgpt", "gpt-1", 2)])
        self.assertEqual(len(self.xrows("id='g1'")[0]), 1)
        out = json.loads(run("imports:g1", "chatlog:0", "--hard", "--why", "turkish id", *q).stdout)
        self.assertEqual([r["erased"] for r in out["results"]], [1, 1])
        self.assertEqual(self.xrows("id='g1'")[0], [])
        self.assertEqual(len(self.xrows("id='g2'")[0]), 1)   # the same session's other message stays
        self.assertNotIn(PHONE, "".join(f.read_text() for f in (self.state / "chatlog/main").glob("*.jsonl")))
        self.assertEqual([(x["mode"], x["state"], x["count"]) for x in self.audit()], [("erase", "done", 1)] * 2)

    def test_the_command_line_hide_needs_no_quote_and_keeps_the_rows(self):
        self.assertEqual(json.loads(self.cli("delete", "--chat-message", "g2", "--why", "noise").stdout)["mode"], "hide")
        self.assertEqual(len(self.xrows("id='g2'")[0]), 1)
        self.assertEqual(sorted(i for i, *_ in imports.rows(self.state)), ["c1", "g1", "g3"])


class Detectors(unittest.TestCase):
    """One case per false positive measured on the live copy, and the true positives next to it."""
    CASES = {
        "email": ("write to ayse.demir@gmail.com now", ["email"]),
        "ssh login is no email": ("ssh ubuntu@203.0.113.7 and root@10.0.0.9", []),
        "version is no email": ("npm i pkg@1.9.0 and lib@2.0.0-rc.1", []),
        "placeholder domains": ("a@example.com b@test.com c@company.com d@mail.example.org e@example.net", []),
        "visa": ("card 4111 1111 1111 1111 exp", ["card"]),
        "amex 15 digits": ("amex 378282246310005", ["card"]),
        "unknown card prefix": ("1234 5678 9012 3452", []),
        "fails Luhn": ("4111 1111 1111 1112", []),
        "card number in a URL": ("https://x.io/item/4111111111111111/view", []),
        "card number in a path": ("/tmp/4111111111111111.png", []),
        "after code=": ("code=4111111111111111", []),
        "after MERSIS": ("MERSIS no: 4111111111111111", []),
        "13 digits is no card": ("4111111111111", []),
        "valid Turkish id": ("tc 10000000146 var", ["id11"]),
        "11 digits failing the checksum": ("number 12345678901 here", []),
        "phone": ("call 0532 123 45 67 today", ["phone"]),
        "phone with +90": ("call +90 532 123 45 67 today", ["phone"]),
        "option argument": ("chrome --field-trial-handle=0532 123 45 67 x", []),
        "option argument with commas": ("--field-trial-handle=1,i,1234567890123,5 --foo", []),
        "glued to a word": ("id12-0532 123 45 67", []),
    }

    def test_each_case(self):
        for name, (text, want) in self.CASES.items():
            with self.subTest(name):
                self.assertEqual(sorted({f[0] for f in dash.find(text)}), want)


if __name__ == "__main__":
    unittest.main()
