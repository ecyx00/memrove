"""Stable-id import of chat history the live chat log does not read. Ids are content hashes (x-<sha16>), so a re-import adds 0.

Storage: state/chatlog/imports.db (x table + fts), searched together with the chat log by memrove_v3_chatsearch and opened by
`memrove zoom x-...`. A new source is one memrove_v3_reader_<name>.py with NAME, files(home), read(path)."""
import hashlib
import importlib
import json
import re
import sqlite3
import time
from pathlib import Path

import memrove_v3_chatlog as chatlog

OPEN = "x-"


def readers():
    here = Path(__file__).parent
    return {m.NAME: m for m in (importlib.import_module(p.stem) for p in sorted(here.glob("memrove_v3_reader_*.py")))}


def _db(state):
    path = chatlog.root(state) / "imports.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS x(id TEXT PRIMARY KEY, src, session, project, date, kind, text, j2 INTEGER DEFAULT 0)")
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS xfts USING fts5(folded, tokenize='unicode61 remove_diacritics 2')")
    return db


def make_id(src, session, kind, ts, text):
    return OPEN + hashlib.sha256(f"{src}|{session}|{kind}|{ts.isoformat()}|{text}".encode("utf-8")).hexdigest()[:16]


def _session(path):
    p = Path(path)
    return p.parents[2].name if p.name == "overview.txt" else p.stem


def _project(cwd, state):
    if not cwd:
        return ""
    from memrove_v3_project import resolve
    return resolve(cwd, state)[0] or "unknown"


def run(state, home, only=None, full=False, dry_run=False, touched=None):
    """-> {source: {"read", "skipped", "added"}}. Lean (default): user turns and final agent answers; full adds the narration. `touched` (a set) collects the "src:session" key of every session that got a message."""
    import memrove_v3_chatsearch as cs
    seen = chatlog._seen(chatlog.root(state))
    erased = chatlog.hidden(state, "imports")   # hidden.json is the mark of an erase: a row the owner erased is not read in again
    db = None if dry_run else _db(state)
    fresh, out = [], {}   # (id, rowid) of the rows this run inserted
    try:
        for name, rd in readers().items():
            if only and name != only:
                continue
            st = out[name] = {"read": 0, "skipped": 0, "added": 0}
            for path in rd.files(home):
                sid = _session(path)
                for m in rd.read(path):
                    if m["kind"] == "agent" and m.get("final") is False and not full:
                        continue
                    st["read"] += 1
                    big = m["kind"] == "user" and len(m["text"].encode("utf-8")) >= chatlog.PASTE_MIN
                    if chatlog._sha(m["k"]) in seen or (big and "p:" + chatlog._sha(" ".join(m["text"].split()), 24) in seen):
                        st["skipped"] += 1
                        continue
                    text = chatlog.redact(m["text"], state)[0]
                    ms = m.get("session", sid)   # a reader whose file holds many sessions names each message's session and cwd
                    xid = make_id(name, ms, m["kind"], m["ts"], m["text"])
                    if xid in erased:
                        st["skipped"] += 1
                        continue
                    if dry_run:
                        st["added"] += 1
                        continue
                    cur = db.execute("INSERT OR IGNORE INTO x(id, src, session, project, date, kind, text) VALUES (?,?,?,?,?,?,?)",
                                     (xid, name, ms, m["project"] if "project" in m else _project(m.get("cwd"), state), m["ts"].isoformat(timespec="seconds"), m["kind"], text))
                    if cur.rowcount == 1:
                        db.execute("INSERT INTO xfts(rowid, folded) VALUES (?,?)", (cur.lastrowid, cs.index_text(text)))
                        fresh.append((xid, cur.lastrowid))
                        st["added"] += 1
                        if touched is not None:
                            touched.add(f"{name}:{ms}")
            st.update(getattr(rd, "COUNTS", {}))   # a reader that drops conversations reports how many, per class
        if db:
            late = chatlog.hidden(state, "imports")   # an erase that landed during this run: what it hid must not stay in the rows this run inserted after (or before) it deleted
            if any(xid in late for xid, _ in fresh):
                db.execute("PRAGMA secure_delete=ON")
            for xid, rowid in fresh:
                if xid in late:
                    db.execute("DELETE FROM xfts WHERE rowid=?", (rowid,))
                    db.execute("DELETE FROM x WHERE id=?", (xid,))
            db.commit()
    finally:
        if db:
            db.close()
    return out


def erase(state, ids):
    """Delete imported messages for good: their rows and FTS entries (freed pages zeroed, FTS segments merged). The ids must be hidden first (chatlog.hide): that mark makes a re-import skip them
    and derived copies go with hide. -> rows deleted."""
    ids = list(ids)
    if not set(ids) <= chatlog.hidden(state, "imports"):
        raise ValueError("hide the messages first (chatlog.hide): the hidden mark keeps a re-import from bringing them back")
    n = 0
    db = _db(state)
    try:
        db.execute("PRAGMA secure_delete=ON")
        for k in range(0, len(ids), 500):
            part = ids[k:k + 500]
            q = ",".join("?" * len(part))
            db.execute(f"DELETE FROM xfts WHERE rowid IN (SELECT rowid FROM x WHERE id IN ({q}))", part)
            n += db.execute(f"DELETE FROM x WHERE id IN ({q})", part).rowcount
        db.commit()
        db.execute("INSERT INTO xfts(xfts) VALUES('optimize')")   # deleted rows' terms stay in old FTS segments until merged
        db.commit()
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        db.close()
    return n


def rows(state, ids=None, kind=None, busy=None):
    """-> [(id, date, kind, text)] of imported messages, read-only; hard-forgotten ones never come back. ids: only those; kind: only that kind ('user')."""
    path = chatlog.root(state) / "imports.db"
    skip = chatlog.hidden(state, "imports")
    ids = None if ids is None else [i for i in ids if i not in skip]
    if not path.exists() or ids == []:
        return []
    import memrove_v3_chatsearch as cs
    where, args = [], []
    if ids is not None:
        where.append(f"id IN ({','.join('?' * len(ids))})")
        args += ids
    if kind:
        where.append("kind = ?")
        args.append(kind)
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=cs.BUSY if busy is None else busy)
    try:
        return [r for r in db.execute(f"SELECT id, date, kind, text FROM x WHERE {' AND '.join(where) or '1'}", args) if r[0] not in skip]
    finally:
        db.close()


def scored(state, q, since, until, top, cand=200, prefix=0.6, source=None, kind=None, busy=None):
    """-> [(bm25 or None, (id, date, kind, text))] for chatsearch._scored; q = terms(query) or None. kind: only that kind (subagent recall wants 'user')."""
    path = chatlog.root(state) / "imports.db"
    if not path.exists():
        return []
    import memrove_v3_chatsearch as cs
    skip = chatlog.hidden(state, "imports")  # hard-forgotten by the owner
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=cs.BUSY if busy is None else busy)   # busy: a hook caller passes its own short wait (lane_text lowers BUSY; subrecall passes 1 s)
    try:
        where, args = [], []
        if q:
            where.append("xfts MATCH ?")
        if since or until:
            where.append("x.date != ''")
        if since:
            where.append("x.date >= ?")
            args.append(since)
        if until:
            where.append("substr(x.date, 1, ?) <= ?")
            args += [len(until), until]
        if source:
            where.append("x.src = ?")
            args.append(source)
        if kind:
            where.append("x.kind = ?")
            args.append(kind)
        w = " AND ".join(where) or "1"
        if q:
            best = {}
            for expr, weight in ((q[0], 1.0), (q[1], prefix)):
                sql = f"SELECT x.id, x.date, x.kind, x.text, bm25(xfts) FROM xfts JOIN x ON x.rowid = xfts.rowid WHERE {w} ORDER BY bm25(xfts) LIMIT ?"
                for i, d, k, t, b in db.execute(sql, (expr, *args, cand)):
                    prev = best.get(i)
                    best[i] = ((prev[0] if prev else 0.0) + weight * b, (i, d, k, t))
            return [p for p in sorted(best.values(), key=lambda p: p[0]) if p[1][0] not in skip][:top]
        rows = db.execute(f"SELECT id, date, kind, text FROM x WHERE {w} ORDER BY date DESC, id DESC LIMIT ?", (*args, top + len(skip))).fetchall()
        return [(None, r) for r in rows if r[0] not in skip][:top]
    finally:
        db.close()


def sessions(state):
    """-> set of the session ids in imports.db. DISTINCT scans the whole 110 MB table (0.4-1.3 s on a recall hook, measured 2026-11-23), so the answer is kept in
    state/imports-sessions.json, valid while imports.db and its wal keep their size and mtime."""
    path = chatlog.root(state) / "imports.db"
    if not path.exists():
        return set()
    stamp = [[s.st_mtime_ns, s.st_size] for s in (p.stat() for p in (path, path.with_name("imports.db-wal")) if p.exists())]
    cache = Path(state) / "imports-sessions.json"
    try:
        c = json.loads(cache.read_text(encoding="utf-8"))
        if c["stamp"] == stamp:
            return set(c["sessions"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    try:
        found = {r[0] for r in db.execute("SELECT DISTINCT session FROM x")}
    finally:
        db.close()
    try:
        chatlog.write_json(cache, {"stamp": stamp, "sessions": sorted(found, key=str)})
    except OSError:
        pass
    return found


def matched(state, expr, since=None, until=None, source=None):
    """-> {source: count(distinct session)} over every imported message matching the FTS expression `expr` (no candidate cap)."""
    path = chatlog.root(state) / "imports.db"
    if not path.exists():
        return {}
    skip = sorted(chatlog.hidden(state, "imports"))
    where, args = ["xfts MATCH ?"], [expr]
    for sql, val in (("x.date >= ?", since), ("substr(x.date, 1, ?) <= ?", until), ("x.src = ?", source)):
        if val:
            where.append(sql)
            args += [len(val), val] if "substr" in sql else [val]
    if skip:
        where.append(f"x.id NOT IN ({','.join('?' * len(skip))})")
        args += skip
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    try:
        return dict(db.execute(f"SELECT x.src, count(DISTINCT x.session) FROM xfts JOIN x ON x.rowid = xfts.rowid WHERE {' AND '.join(where)} GROUP BY x.src", args))
    finally:
        db.close()


def info(state, ids):
    """-> {id: (source, session)} for the imported message ids."""
    path = chatlog.root(state) / "imports.db"
    ids = [i for i in ids if str(i).startswith(OPEN)]
    if not ids or not path.exists():
        return {}
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    try:
        return {i: (src, ses) for i, src, ses in db.execute(f"SELECT id, src, session FROM x WHERE id IN ({','.join('?' * len(ids))})", ids)}
    finally:
        db.close()


def get(state, xid):
    """-> {"kind", "date", "text"} or None."""
    path = chatlog.root(state) / "imports.db"
    if not path.exists():
        return None
    if xid in chatlog.hidden(state, "imports"):
        return None
    db = sqlite3.connect(path, timeout=30)
    try:
        r = db.execute("SELECT kind, date, text FROM x WHERE id = ?", (xid,)).fetchone()
    finally:
        db.close()
    return dict(zip(("kind", "date", "text"), r)) if r else None


def _retry(fn, tries=8):
    """The hook worker can hold the store's write lock for a moment: retry "database is locked" instead of losing a paid model answer."""
    for i in range(tries):
        try:
            return fn()
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) or i == tries - 1:
                raise
            time.sleep(1 + 2 * i)


def extract(engine, vault, state, max_cost=1.0, link=True):
    """J2 over imported messages not yet extracted (j2 = 0), oldest first, one session at a time, then J5 links the new records.
    Stops when the spend reaches max_cost dollars. -> {"windows", "records", "cost", "stopped", "edges"}"""
    import memrove_v3_llm as llm
    from memrove_v3_capture import has_secret
    path = chatlog.root(state) / "imports.db"
    out = {"windows": 0, "records": 0, "cost": 0.0, "stopped": "", "edges": 0}
    if not path.exists():
        return out
    db = sqlite3.connect(path, timeout=30)
    rec_ids = lambda: {r[0] for r in sqlite3.connect(Path(state) / "memory.sqlite3").execute("SELECT id FROM records")}
    before = rec_ids()
    budget = {"left": 10 ** 6, "calls": 0, "cost": 0.0}
    streak = 0
    room = llm.MAX_J2_CHARS - llm.J2_ASSISTANT_CHARS
    try:
        for (sid,) in db.execute("SELECT session FROM x WHERE j2 = 0 GROUP BY session ORDER BY min(date)").fetchall():
            rows = db.execute("SELECT id, date, kind, text FROM x WHERE session = ? ORDER BY date, rowid", (sid,)).fetchall()
            named = [p for (p,) in db.execute("SELECT project FROM x WHERE session = ? AND project NOT IN ('', 'unknown') AND project IS NOT NULL", (sid,))]
            project = max(set(named), key=named.count) if named else "unknown"
            todo = [r for r in rows if db.execute("SELECT j2 FROM x WHERE id = ?", (r[0],)).fetchone()[0] == 0]
            while todo and not out["stopped"]:
                users, ids, last, used = [], [], [], 0
                while todo:   # one window: user turns until the budget is full, the last 3 agent answers as context
                    i, d, k, t = todo[0]
                    if k == "user" and users and used + len(llm._short(t, 600)) + 3 > room:
                        break
                    todo.pop(0)
                    ids.append(i)
                    if k == "user":
                        users.append(t)
                        used += len(llm._short(t, 600)) + 3
                    else:
                        last = (last + [llm._short(t, 300)])[-3:]
                text = "USER MESSAGES:\n" + "\n".join("- " + llm._short(u, 600) for u in users) + "\n\nLAST ASSISTANT MESSAGES:\n" + "\n---\n".join(last)
                if users and not has_secret(text):
                    if budget["cost"] >= max_cost:
                        out["stopped"] = "cost"
                        break   # the window stays j2 = 0
                    st = {}
                    ev = {"project": project, "day": rows[0][1][:10]}  # the session's most common reader project; Antigravity names none -> "unknown"
                    data = llm.call(state, vault, "j2", llm._thread_prompt(vault, ev, text), None, budget, status=st, meta={"session": sid[:12], "import": True})
                    if not isinstance(data, dict):
                        if st.get("reason", "failed") != "failed":
                            out["stopped"] = st["reason"]
                            break
                        if not llm.queue.verdict(st.get("err")):   # auth, rate limit, timeout: says nothing about this text; leave it j2 = 0 for the next run
                            out["stopped"] = "failed"
                            break
                        out["failed"] = out.get("failed", 0) + 1   # one window the model answered unusably or refused: skip it (marked done), keep going
                        streak += 1
                        if streak >= 3:   # three verdicts in a row: something is wrong with the prompt or model, not the text: stop and leave the rest j2 = 0
                            out["stopped"] = "failed"
                            break
                        db.executemany("UPDATE x SET j2 = 1 WHERE id = ?", [(i,) for i in ids])
                        db.commit()
                        continue
                    streak = 0
                    _retry(lambda: llm._note(engine, state, data, text, ev, sid, str(path), len(ids), vault))
                    out["windows"] += 1
                if out["stopped"]:
                    break
                db.executemany("UPDATE x SET j2 = 1 WHERE id = ?", [(i,) for i in ids])
                db.commit()
        out["cost"] = round(budget["cost"], 4)
        new = sorted(rec_ids() - before)
        out["records"] = len(new)
        if link and new:
            import memrove_v3_graph as graph
            res = _retry(lambda: graph.link_new(engine, vault, state, limit=len(new), ids=new, budget={"left": 10 ** 6, "calls": 0, "cost": 0.0}, daily=False,
                                 token_cap=200000, max_cost=max(0.0, max_cost - budget["cost"])))
            out["edges"] = res.get("edges", 0)
    finally:
        db.close()
    return out
