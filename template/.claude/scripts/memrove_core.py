"""The 7-verb core: ingest, recall, expand, reflect, update, forget, feedback. One facade over existing code; every adapter (CLI, MCP, hooks) calls this.
Stdlib only, no LLM call. Design: personal-intelligence/docs/design/2026-11-07-memrove-engine.md sections 5, 6, 12.
scope = {space, project, agent, session, tags}. Hit = {id, text, score, arm, evidence:[{kind, ref}], valid_from, valid_to, origin}.
Evidence is a list but only kind "msg" (a chat-log message id) is built: memrove stores no code and links no code (owner, 2026-11-07)."""
import contextlib
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memrove_v3_access as access  # noqa: E402
import memrove_v3_backup as backup  # noqa: E402
import memrove_v3_chatlog as chatlog  # noqa: E402
import memrove_v3_capture as capture  # noqa: E402
import memrove_v3_chatsearch as cs  # noqa: E402
import memrove_v3_evidence as evidence  # noqa: E402
import memrove_v3_forgetscan as forgetscan  # noqa: E402
import memrove_v3_graph as graph  # noqa: E402
import memrove_v3_outcomes as outcomes  # noqa: E402
import memrove_v3_relate as relate  # noqa: E402
import memrove_v3_secrets as secrets  # noqa: E402
import memrove_v3_topics as topics  # noqa: E402
from memrove_v3 import is_forgotten, keep_forgotten, text_hash  # noqa: E402
from memrove_v3_kinds import NON_SERVABLE  # noqa: E402
from memrove_v3_sync import SyncEngine  # noqa: E402

DEFAULT_AGENT = "claude-code"  # design 12.6: hook-captured records with no source


def agent_of(r):
    """Which agent wrote a record: its own field, else the reader that imported it ("codex-session" -> codex), else the hook default."""
    return r.get("agent") or (str(r.get("imported_from") or "").removesuffix("-session") or DEFAULT_AGENT)


FILE_FIELDS = {"close": ("valid_to", "superseded_by", "invalid_recorded_at"), "reflect": ("unverified", "reflect")}  # _patch event -> payload fields kept in the vault file
SRC_AGENT = {"claude": "claude-code"}  # chat-log `src` -> agent name; codex, antigravity, ... are their own names


def _today():
    return datetime.now(timezone.utc).date().isoformat()


def _del(db, sql, args):
    try:
        return db.execute(sql, args).rowcount
    except sqlite3.OperationalError:  # table not created in this store
        return 0


_LIVE_BAD = NON_SERVABLE
_PRIVATE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+|https?://\S*\?\S|/(?:Users|home)/\w|~/")


def _private(text, state):
    """True if text must not leave the machine: redaction changes it, or it holds an email, a URL with a query or a home path."""
    return secrets.redact(text, state)[0] != text or bool(_PRIVATE.search(text))


def relate_new(core, rec, agent=None, skip=()):
    """Typed edges from a just-written live record to its 3 nearest older live ones (lexical overlap). Off unless MEMROVE_RELATE=1;
    decider "none" (nothing sent) unless MEMROVE_RELATE_REMOTE=1 too, then pairs with secrets/emails/query URLs/home paths are skipped. Never raises.
    -> supersedes proposals [{src, dst, why}], also appended to state/reflect-proposals.jsonl. core.relate_decider: name or callable.
    skip: record ids or prefixes the same save names in --replaces / --rests-on; the save writes those links itself, so relate never proposes them."""
    if os.environ.get("MEMROVE_RELATE") != "1" or not rec.get("id"):
        return []
    remote = os.environ.get("MEMROVE_RELATE_REMOTE") == "1"
    if remote and not access.can_remote(access.load(core.state), agent or DEFAULT_AGENT):
        return []  # the owner asked for remote relate, the policy forbids this agent's text to leave: skip the pass, no decider runs
    live = lambda r: not r.get("valid_to") and r.get("status") not in _LIVE_BAD
    try:
        with core.store._connect() as db:  # read only: no write transaction may be open while a decider does network calls
            rows = [json.loads(p) for _, p in db.execute("SELECT id, payload FROM records WHERE id != ?", (rec["id"],))]
            me = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rec["id"],)).fetchone()[0])
        if not live(me):
            return []
        new = {"id": me["id"], "text": me["text"], "valid_from": me.get("valid_from")}
        older = [{"id": r["id"], "text": r["text"], "valid_from": r.get("valid_from")} for r in rows if live(r) and str(r.get("valid_from") or "") <= str(new["valid_from"] or "") and not any(s and r["id"].startswith(s.removeprefix("rec:")) for s in skip)]
        top = sorted(older, key=lambda o: relate.overlap(o["text"], new["text"])[0], reverse=True)[:3]  # shortcut: full scan, upgrade to FTS at ~10k records
        if remote:
            top = [o for o in top if not (_private(o["text"], core.state) or _private(new["text"], core.state))]
        decider = getattr(core, "relate_decider", None) or ("jev" if remote else "none")
        res = relate.relate(None, [(o, new) for o in top], decider=decider, remote_ok=remote, write=False)
        edges = [r for r in res if r["status"] == "edge"]
        if edges:  # one short write transaction, after all decisions
            name = decider if isinstance(decider, str) else getattr(decider, "__name__", "custom")
            with core.store._connect() as db:
                for r in edges:
                    relate.write_edge(db, r, new["valid_from"], name)
        props = [{"src": r["src"], "dst": r["dst"], "why": r["why"]} for r in res if r["status"] == "proposed"]
        if props:
            ts = datetime.now(timezone.utc).isoformat()
            with forgetscan.scrub_lock(core.state), (Path(core.state) / "reflect-proposals.jsonl").open("a", encoding="utf-8") as f:  # the lock forget's rewrite takes
                for p in props:  # line shape of memrove_v3_reflect._propose: day, verdict, id (+ extras)
                    f.write(json.dumps({"day": ts[:10], "verdict": "supersedes", "id": p["src"], **p, "by": "relate", "ts": ts,
                                        "inputs": json.loads(forgetscan.rec_inputs(core.store, [p["src"], p["dst"]]))}, ensure_ascii=False) + "\n")
        return props
    except Exception as e:  # never raises; class name only, the text may hold a key
        print(f"memrove: relate failed: {type(e).__name__}", file=sys.stderr)
        return []


def _id_match(have, want):
    """A forget target is an id or a prefix of one (6+ characters); a conflict row holds the full id."""
    return bool(have) and (have == want or len(want) >= 6 and str(have).startswith(want))


class Core:
    """Core(vault, state): the engine bound to one vault and one state dir (memory.sqlite3 lives in state)."""

    def __init__(self, vault, state):
        self.sync = SyncEngine(vault, state)
        self.store, self.state = self.sync.store, str(self.sync.state)
        with self.store._connect() as db:
            graph.ensure(db)  # idempotent bi-temporal migration
            self._backfill_agent(db)

    @staticmethod
    def _backfill_agent(db):
        """Write `agent` into records that lack it (derived by agent_of). Idempotent; no row is added or removed; no event (derived metadata, agent_of covers a rebuilt record)."""
        for rid, p in db.execute("SELECT id, payload FROM records WHERE json_extract(payload,'$.agent') IS NULL").fetchall():
            r = json.loads(p)
            r["agent"] = agent_of(r)
            db.execute("UPDATE records SET payload=? WHERE id=?", (json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")), rid))

    # ---- write
    def ingest(self, items, scope=None):
        """items: [str | {text, kind, why, topic, project, source, valid_from}] -> [{id, status}]. kind defaults to note."""
        from memrove_v3_context import remember
        scope = scope or {}
        agent = scope.get("agent") or DEFAULT_AGENT
        if not access.can_write(access.load(self.state), agent):
            return [{"id": None, "status": "denied"} for _ in ([items] if isinstance(items, (str, dict)) else items)]
        out = []
        for it in ([items] if isinstance(items, (str, dict)) else items):
            it = {"text": it} if isinstance(it, str) else dict(it)
            with self.store._connect() as db:
                if is_forgotten(db, {"text": it["text"]}):
                    out.append({"id": None, "status": "forgotten"})
                    continue
            out.append(remember(self.sync, it.get("kind", "note"), it["text"], why=it.get("why"), project=it.get("project") or scope.get("project"),
                                session=scope.get("session"), source=it.get("source", "memrove-core"), topic=it.get("topic"),
                                valid_from=it.get("valid_from"), agent=scope.get("agent") or DEFAULT_AGENT, user=bool(it.get("user")),
                                supersedes=it.get("supersedes") or (), check=it.get("check"), measured=it.get("measured"), provenance=it.get("provenance"), quote=it.get("quote"), rests_on_none=bool(it.get("rests_on_none"))))
            if out[-1].get("id"):
                try:
                    evidence.mark(self, out[-1]["id"])  # shortcut: loads the whole chat log per call, pass a cached log= if ingest gets hot
                except Exception as e:  # a failed verdict must never fail the write; class name only
                    print(f"memrove: evidence mark failed: {type(e).__name__}", file=sys.stderr)
            out[-1]["proposals"] = relate_new(self, out[-1], agent, scope.get("skip") or ())
        return out

    def _one(self, db, rid):
        rid = rid.removeprefix("rec:")
        rows = db.execute("SELECT id, payload FROM records WHERE id=? OR id LIKE ? LIMIT 2", (rid, rid + "%")).fetchall()
        exact = [r for r in rows if r[0] == rid]
        if len(rows) != 1 and not exact:
            raise ValueError(f"no unique record for {rid!r}")
        return (exact or rows)[0]

    def update(self, rid, new, supersedes=True):
        """Write `new` (str | dict as in ingest) and close the old record: old.valid_to = new.valid_from. Nothing is deleted."""
        from memrove_v3_context import remember
        new = {"text": new} if isinstance(new, str) else dict(new)
        with self.store._connect() as db:
            oid, payload = self._one(db, rid)
        old = json.loads(payload)
        start = new.get("valid_from") or _today()
        res = remember(self.sync, new.get("kind", old.get("kind", "note")), new["text"], why=new.get("why"), project=new.get("project") or old.get("project"),
                       source=new.get("source", "memrove-core"), topic=new.get("topic") or old.get("topic"), valid_from=start,
                       agent=new.get("agent") or old.get("agent") or DEFAULT_AGENT, supersedes=[oid] if supersedes else (), close=False)
        closes = supersedes and not old.get("valid_to") and res["id"] != oid and res.get("status") != "exists"  # same text = same record: never close what was just written
        with self.store._connect() as db:
            still_open = not json.loads(db.execute("SELECT payload FROM records WHERE id=?", (oid,)).fetchone()[0]).get("valid_to")
        if closes and still_open:  # the new record's own sync closes the old one already (sync._close_superseded)
            self._patch(oid, "close", valid_to=start, superseded_by=[res["id"]])
        return {**res, "closed": oid if closes else None, "proposals": relate_new(self, res)}

    def _patch(self, rid, event, **fields):
        """Set payload fields on a stored record and log one event; a change of status or validity bumps the revision, and a close goes through graph.close_record. Returns the new payload; nothing is deleted."""
        fields = {k: v for k, v in fields.items() if k != "first_seen"}  # first_seen is write once
        with self.store._connect() as db:
            db.execute("BEGIN IMMEDIATE")  # the read sits inside the write lock: a concurrent writer's fields and revision are not overwritten
            old = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])

            def to_file(rec):
                if event in FILE_FIELDS:
                    self._fields_to_file(rec, FILE_FIELDS[event])
                return rec
            if "superseded_by" in fields:  # a second supersede adds to the list (the sync close unions the same way), never replaces it
                fields["superseded_by"] = list(dict.fromkeys([*graph.as_list(old.get("superseded_by")), *graph.as_list(fields["superseded_by"])]))
            if event == "close" and fields.get("valid_to"):
                return graph.close_record(db, rid, old, fields.pop("valid_to"), event, prepare=to_file, **fields)
            old.update(fields)
            if fields.keys() & {"status", "valid_to"}:  # a write that changes status or validity moves the revision (compare-and-set readers); a mark or an evidence verdict does not
                old["revision"] = old.get("revision", 1) + 1
            body = json.dumps(to_file(old), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            db.execute("UPDATE records SET payload=? WHERE id=?", (body, rid))
            db.execute("INSERT INTO events(event_type,record_id,revision,record) VALUES (?,?,?,?)", (event, rid, old.get("revision", 1), body))
        return old

    def _fields_to_file(self, rec, keys):
        """A close or a reflect mark is also written into the source file's front matter, so a store rebuilt from the vault keeps it."""
        self.sync.fields_to_file(rec, keys)

    def _hide_text(self, texts):
        """Hard forget: hide every copy of the text that stays on disk (chat log, imports.db) from all readers by id; drop the derived rows
        (chat search index, idea cards). Nothing in the chat log, the imports or the vault is deleted. Text shorter than 8 characters is not matched."""
        want = [" ".join(t.split()).casefold() for t in texts if len(" ".join(t.split())) >= 8]
        hit = lambda t: any(w in " ".join(str(t).split()).casefold() for w in want)
        out = {"chat": 0, "imports": 0, "search": 0, "cards": 0, "conflicts": 0, "proposals": 0, "t3": 0}
        if not want:
            return out
        d = chatlog.root(self.state)
        chat = [r["i"] for f in chatlog._files(d) for r in chatlog._read_all(f) if hit(r.get("text"))]  # unfiltered: a rerun after a failed scrub still finds the ids hide() already wrote
        imp = []
        if (d / "imports.db").exists():
            with contextlib.closing(sqlite3.connect(d / "imports.db", timeout=30)) as db:
                imp = [i for i, t in db.execute("SELECT id, text FROM x") if hit(t)]
        chatlog.hide(self.state, chat, imp)
        out["chat"], out["imports"] = len(chat), len(imp)
        out["conflicts"] = capture.forget_conflicts(self.state, lambda r: hit(r.get("text")))  # capture-conflicts.jsonl keeps owner text too
        out["proposals"] = forgetscan.scrub_proposals(self.state, set(), hit)  # reflect-proposals.jsonl quotes records and owner text
        with self.store._connect() as db:
            out["t3"] = forgetscan.scrub_t3(db, set(), hit)   # the proposal table quotes premises too
        out.update(self._scrub_chat(chat, want))
        return out

    def _scrub_chat(self, chat, want=()):
        """The derived copies of hidden chat-log messages (chat ids): search rows, idea cards, and the trace lane for the needles `want` (casefolded texts). Idempotent; also what the dashboard runs after `chatlog.hide`."""
        d, out = chatlog.root(self.state), {"search": 0}
        if chat and (d / "search.db").exists():  # a locked store raises OperationalError (retryable): the rerun finds the same ids
            with contextlib.closing(sqlite3.connect(d / "search.db", timeout=forgetscan.TIMEOUT)) as db:
                db.execute("PRAGMA secure_delete=ON")
                for i in chat:
                    out["search"] += db.execute("DELETE FROM m WHERE id=?", (i,)).rowcount
                    db.execute("DELETE FROM fts WHERE rowid=?", (i,))
                db.commit()
                db.execute("INSERT INTO fts(fts) VALUES('optimize')")  # deleted rows' terms stay in old FTS segments until merged
                db.commit()
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        out["cards"] = forgetscan.scrub_cards(self.state, {f"msg:{i}" for i in chat})
        import memrove_v3_trace as trace  # the trace lane holds tool output that may echo the same text; last, so a busy lane never costs the steps above
        try:
            out["trace"] = trace.hide_text(self.state, want)
        except sqlite3.OperationalError:  # retryable (the lane is locked): the next trace sync applies it
            trace.queue_forget(self.state, {"needles": [" ".join(w.split()).casefold() for w in want]})
            out["trace"] = "queued"
        return out

    @staticmethod
    def _merged_from(db, rows):
        """A record a reflect merge wrote stands for the records it merged: forgetting it forgets those too (their text is the same fact)."""
        have, todo = {r[0] for r in rows}, list(rows)
        while todo:
            ref = json.loads(todo.pop()[1]).get("reflect")
            for i in (ref.get("from") or ()) if isinstance(ref, dict) else ():
                if i not in have and (row := db.execute("SELECT id, payload FROM records WHERE id=?", (i,)).fetchone()):
                    have.add(i)
                    rows.append(row)
                    todo.append(row)
        return rows

    def _scan_derived(self):
        """Remove every derived row whose inputs name a forgotten key (forgetscan), then hard-forget every record derived from one (cards, reflect merges)."""
        with self.store._connect() as db:
            forgotten = forgetscan.keys(self.state, db)
            out = forgetscan.scrub(self.state, self.sync.root, forgotten)
            out["entities"] = forgetscan.scrub_entities(db, forgotten)
            out["t3"] = forgetscan.scrub_t3(db, forgotten)   # T3 proposals built on a forgotten premise
            derived = [(i, r.get("source")) for i, p in db.execute("SELECT id, payload FROM records WHERE json_extract(payload,'$.inputs') IS NOT NULL "
                                                                   "OR json_extract(payload,'$.kind')='card' OR json_extract(payload,'$.reflect.verdict')='merged'")
                       if forgetscan.hits(forgetscan.record_inputs(r := json.loads(p)), forgotten)]
        for rid, src in derived:
            self.forget(rid, "hard", rotate=False)
            if src and str(src).startswith("notes/"):  # the note file is our own output
                (Path(self.sync.root) / src).unlink(missing_ok=True)
        out["records"] = len(derived)
        return out

    def _checkpoint(self):
        with contextlib.closing(sqlite3.connect(self.store.database, timeout=forgetscan.TIMEOUT)) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # old pages of deleted rows live in the WAL until it is folded in

    def forget(self, target, mode="tombstone", rotate=True):
        """target: record id (prefix ok) or a scope dict (project/session/agent, at least one). tombstone keeps the row (status deleted_by_user, valid_to set).
        hard deletes the row, its events, graph edges/node, links, vectors and lists id + text hash in `forgotten`. -> {mode, ids, deleted: {table: n}}."""
        if mode not in ("tombstone", "hard"):
            raise ValueError("mode must be tombstone or hard")
        with self.store._connect() as db:
            if isinstance(target, dict):
                keys = [k for k in ("project", "session", "agent") if target.get(k)]
                if not keys:
                    raise ValueError("a forget scope needs project, session or agent")
                where = " AND ".join(f"json_extract(payload,'$.{k}')=?" for k in keys)
                rows = db.execute(f"SELECT id, payload FROM records WHERE {where}", [target[k] for k in keys]).fetchall()
            else:
                try:
                    rows = [self._one(db, target)]
                except ValueError:
                    t = target.removeprefix("rec:")
                    if mode == "hard" and (gone := capture.forget_conflicts(self.state, lambda r: _id_match(r.get("id"), t))):  # a capture that never entered the store: only its conflict row holds the text
                        return {"mode": mode, "ids": [], "deleted": {"conflicts": gone}}
                    done = [r[0] for r in db.execute("SELECT DISTINCT id FROM forgotten WHERE id=? OR id LIKE ?", (t, t + "%"))]
                    if mode != "hard" or len(done) != 1 or db.execute("SELECT 1 FROM records WHERE id LIKE ?", (t + "%",)).fetchone():
                        raise  # not a hard forget that already committed: a missing or ambiguous id stays an error
                    if rotate:
                        backup.owe(self.state, done)  # first: a crash anywhere below still owes the rotation; the one after the scan covers a snapshot taken meanwhile
                    out = {"mode": mode, "ids": done, "deleted": {"vectors": self._drop_vectors(self._forgotten_ids(db)), "derived": self._scan_derived()}, "resumed": True}
                    self._checkpoint()  # a rerun after a crash finishes the whole job, backups included (the text is gone from the store: the snapshot check has no needle to look for)
                    if rotate:
                        backup.owe(self.state, done)
                        out["deleted"]["backups"] = {"rotated": False, "owed": True}
                    return out
            n, listed, seen = {}, [], set()
            if mode == "hard":
                rows = self._merged_from(db, rows)
                n["hidden"] = self._hide_text([json.loads(p).get("text") or "" for _, p in rows])  # first, and idempotent: a failure here or below is finished by running forget again
                have, keys = {r[0] for r in rows}, [k for k in ("project", "session", "agent") if isinstance(target, dict) and target.get(k)]
                n["hidden"]["conflicts"] += capture.forget_conflicts(self.state, lambda r: r.get("id") in have or bool(keys) and all(r.get(k) == target[k] for k in keys))
                db.execute("PRAGMA secure_delete=ON")  # freed pages are zeroed, not left with the text
            for rid, payload in rows:
                if mode == "tombstone":
                    self.sync._tombstone(db, rid, payload)
                    continue
                rec = json.loads(payload)
                now = datetime.now(timezone.utc).isoformat(timespec="seconds")
                inputs = ([f"session:{rec['session']}"] if rec.get("session") else []) + [f"msg:{p}" for p in topics.evidence_ptrs(rec)]  # the derived rows of its session and content message go too (B4)
                for h in ("id:" + rid, text_hash(rec.get("text")), *("in:" + k for k in inputs)):
                    db.execute("INSERT OR IGNORE INTO forgotten VALUES (?,?,?,?)", (h, rid, rec.get("source"), now))
                    if h not in seen:
                        seen.add(h)
                        listed.append([h, rid, rec.get("source"), now])
                for t, sql, a in (("events", "DELETE FROM events WHERE record_id=?", (rid,)), ("records", "DELETE FROM records WHERE id=?", (rid,)),
                                  ("markdown_sources", "DELETE FROM markdown_sources WHERE id=?", (rid,)),
                                  ("links", "DELETE FROM links WHERE src=? OR dst=?", (rid, rid))):
                    n[t] = n.get(t, 0) + _del(db, sql, a)
                for t, c in {**graph.drop_record(db, rid), **topics.drop_record(db, rid, hard=mode == "hard")}.items():
                    n[t] = n.get(t, 0) + c
            ids = [r[0] for r in rows]
            if mode == "hard" and isinstance(target, dict) and target.get("session"):  # a forgotten session's keys go too (ids only, no text); a tombstone keeps alias.rebuild from re-adding them
                mark = ["session:" + target["session"], None, None, datetime.now(timezone.utc).isoformat(timespec="seconds")]
                db.execute("INSERT OR IGNORE INTO forgotten VALUES (?,?,?,?)", mark)
                listed.append(mark)
                n["session_alias"] = _del(db, "DELETE FROM session_alias WHERE session=?", (target["session"],)) + _del(db, "DELETE FROM session_alias_conflict WHERE kept=? OR offered=?", (target["session"],) * 2)
            if mode == "hard":
                if rotate:
                    backup.owe(self.state, ids)  # durable before the commit: a crash after it cannot lose the rotation (one extra rotation if the commit fails)
                keep_forgotten(self.state, listed)  # before the commit: if it fails nothing is deleted
        if mode == "hard":
            try:
                n["vectors"] = self._drop_vectors(ids + self._forgotten_ids())  # also the vectors of an earlier forget that stopped after its commit
                if isinstance(target, dict) and target.get("session"):  # a session scope: its tool traffic goes too, and is never indexed again
                    import memrove_v3_trace as trace
                    try:
                        n["hidden"]["trace_session"] = trace.forget_session(self.state, target["session"])
                    except sqlite3.OperationalError:  # retryable (the lane is locked): the next trace sync applies it
                        trace.queue_forget(self.state, {"session": target["session"]})
                        n["hidden"]["trace_session"] = "queued"
                n["derived"] = self._scan_derived()
                self._checkpoint()
            finally:
                if rotate:  # B14: the snapshot and the deletion of older backups take minutes; the worker does them (run_jobs -> backup.run_owed). Owed even when a step above raised: a worker snapshot taken before the commit consumed the first marker
                    backup.owe(self.state, ids)
            if rotate:
                n["backups"] = {"rotated": False, "owed": True}
        import memrove_v3_wiki as wiki  # a page citing a tombstoned record fails check() now: serve it as stale at once, not at the worker's next stale scan (r5)
        try:  # the data is already gone: a failed recheck (locked index, bad page) must not turn a done forget into an error; the worker's stale scan unpublishes later
            n["wiki"] = wiki.recheck(self.store, str(self.state), str(self.sync.root))
        except Exception as exc:
            n["wiki"] = {"error": type(exc).__name__, "retry": "worker stale scan"}
        return {"mode": mode, "ids": ids, "deleted": n}

    def _forgotten_ids(self, db=None):
        if db is None:
            with self.store._connect() as db:
                return self._forgotten_ids(db)
        return [r[0] for r in db.execute("SELECT DISTINCT id FROM forgotten WHERE id IS NOT NULL")]

    def _drop_vectors(self, ids):
        path = Path(self.state) / "vectors.sqlite3"
        if not path.exists():
            return 0
        db = sqlite3.connect(path, timeout=30)
        try:
            c = sum(db.execute("DELETE FROM link WHERE id=?", (i,)).rowcount for i in ids)
            c += db.execute("DELETE FROM vec WHERE h NOT IN (SELECT h FROM link)").rowcount
            db.commit()
            return c
        finally:
            db.close()

    def feedback(self, rid, signal="used", reason=""):
        """signal: used | wrong | stale. Logs one row in the decision log; not used in ranking yet (design 12.7)."""
        return outcomes.feedback(rid, signal, reason)

    # ---- read
    def recall(self, query, scope=None, arms=None, k=8, budget_tokens=None, as_of=None, agent=None):
        """Chat log + records through chatsearch.merged (the 93.1 any@5 lane), as Hits in merged order. arms: subset of {"chat","record"}. as_of: ISO day. agent: only hits written by that agent (chat messages by their source). scope.session filters records only (chat rows carry no session id). scope.agent unset with an access.json: the policy default applies."""
        scope = scope or {}
        rows = cs.merged(self.state, query, top=k * 4 if agent else k, until=as_of)
        recs = {i.removeprefix("rec:") for i, *_ in rows if isinstance(i, str) and i.startswith("rec:")}
        meta = {}
        if recs:
            with self.store._connect() as db:
                for rid, p in db.execute(f"SELECT id, payload FROM records WHERE id IN ({','.join('?' * len(recs))})", list(recs)):
                    meta[rid] = json.loads(p)
        cids = {int(i) for i, *_ in rows if str(i).isdigit() and not (isinstance(i, str) and i.startswith("rec:"))}
        msgs = chatlog.get_many(self.state, cids) if cids else {}
        ses = cs.session_info(self.state, [i for i, *_ in rows if not str(i).startswith("rec:")])  # one read per day file, shared by policy, origin and _by_agent
        hits, used = [], 0
        reader, policy, sess = scope.get("agent"), access.load(self.state), scope.get("session")
        for rank, (i, date, kind, text) in enumerate(rows):
            r = meta.get(i.removeprefix("rec:")) if isinstance(i, str) else None
            arm = "record" if r is not None else "chat"
            m = None if r is not None else (msgs.get(int(i)) if str(i).isdigit() else None)
            if not access.can_read(policy, reader, (r if r is not None else m or {}).get("project" if r is not None else "proj")):
                continue
            if sess and r is not None and r.get("session") != sess:  # chat rows carry no session id: a session scope filters records only
                continue
            if (arms and arm not in arms) or (r is not None and scope.get("project") and r.get("project") != scope["project"]):
                continue
            if agent and not self._by_agent(r, m, agent):
                continue
            if len(hits) >= k:
                break
            used += len(text) // 4 + 1
            if budget_tokens and hits and used > budget_tokens:
                break
            hits.append({"id": i, "text": text, "score": 1.0 / (1 + rank), "arm": arm, "evidence": [] if r is not None else [{"kind": "msg", "ref": i}],
                         **({"session": s} if (s := (r or {}).get("session") or ses.get(i, (0, None))[1]) else {}),
                         "valid_from": (r or {}).get("valid_from") or date, "valid_to": (r or {}).get("valid_to"),
                         "origin": (r or {}).get("agent") or (DEFAULT_AGENT if r is not None else (SRC_AGENT.get(m.get("src"), m.get("src")) if m and m.get("src") else kind))})
        return hits

    def _by_agent(self, r, m, agent):
        if r is not None:
            return agent_of(r) == agent
        # an import id has no source here (m is None): fail closed
        return bool(m) and SRC_AGENT.get(m.get("src"), m.get("src")) == agent

    def as_of(self, t, project=None, kind=None, agent=None):
        """Records true at ISO time t: valid_from <= t AND (valid_to IS NULL OR valid_to > t). -> [(id, payload dict)]."""
        q = ("SELECT id, payload FROM records WHERE json_extract(payload,'$.valid_from') <= ? "
             "AND (json_extract(payload,'$.valid_to') IS NULL OR json_extract(payload,'$.valid_to') > ?)")
        args = [t, t]
        for k, v in (("project", project), ("kind", kind)):
            if v:
                q += f" AND json_extract(payload,'$.{k}')=?"
                args.append(v)
        with self.store._connect() as db:
            rows = [(i, json.loads(p)) for i, p in db.execute(q, args)]
        return [(i, r) for i, r in rows if not agent or agent_of(r) == agent]

    def edges_as_of(self, rid, t):
        with self.store._connect() as db:
            return db.execute("SELECT src,dst,type FROM graph_edges WHERE (src=? OR dst=?) AND type!='near' AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?) "
                              "UNION SELECT src,dst,type FROM edge_history WHERE (src=? OR dst=?) AND valid_from <= ? AND valid_to > ?",   # intervals a re-link or an undo took off the rows
                              (rid, rid, t, t, rid, rid, t, t)).fetchall()

    def expand(self, rid, depth=1):
        """A record (payload + graph neighbours to `depth` hops) or a chat message (id is an int / numeric string / x-import id)."""
        if isinstance(rid, int) or str(rid).isdigit():
            r = chatlog.get(self.state, int(rid))
            if r is None:
                raise ValueError(f"message {rid} not found")
            return {"id": int(rid), "arm": "chat", "text": r["text"], "kind": r["kind"], "date": r.get("date", "")}
        with self.store._connect() as db:
            oid, payload = self._one(db, str(rid))
            seen, front, edges = {oid}, [oid], []
            for _ in range(max(0, depth)):
                nxt = []
                for n in front:
                    for s, d, t in db.execute("SELECT src,dst,type FROM graph_edges WHERE (src=? OR dst=?) AND valid_to IS NULL AND type!='near'", (n, n)):
                        edges.append({"src": s, "dst": d, "type": t})
                        nxt += [x for x in (s, d) if x not in seen]
                        seen.update((s, d))
                front = nxt
        return {"id": oid, "arm": "record", "record": json.loads(payload), "edges": edges}

    def reflect(self, scope=None, kind="project", day=None, cap_tokens=None, max_calls=None, dry=False, until=None, check_model=None):
        """kind: card (newest project card), tree (chat summary tree, part 1), project (task-start pack for the project),
        dream (idle pass over one day, Haiku via memrove_v3_reflect: marks unsupported records, merges duplicates, closes stale ones; never deletes) -> stats."""
        scope = scope or {}
        if kind == "dream":
            import memrove_v3_reflect as dream
            kw = {k: v for k, v in (("cap_tokens", cap_tokens), ("max_calls", max_calls)) if v}
            return dream.run(self, day, scope=scope, dry=dry, until=until, check_model=check_model, **kw)
        if kind == "settle":
            import memrove_v3_reflect as dream
            return dream.settle(self, day)
        if kind == "card":
            import memrove_v3_card as card
            return card.block(self.state, scope.get("project"))
        if kind == "tree":
            import memrove_v3_chattree as tree
            return tree.wake(self.state)
        if kind == "project":
            from memrove_v3_context import context_pack
            return context_pack(self.store, "", project=scope.get("project"))
        raise ValueError("kind must be card, tree, project or dream")
