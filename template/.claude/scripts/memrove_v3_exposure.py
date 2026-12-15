"""Exposure log: what memrove showed the agent or the owner, one row per item, in the memory DB (table `exposure`).
Every give path calls `log`; it fails open (a log problem never costs a hook or a command) and never stores query or record text.
session = the same 24-char hash of the host session id as `injected` and the decision log (`key`), null when the host gave none."""
import hashlib
import os
import re
import sqlite3
import time
from pathlib import Path

SCHEMA = "CREATE TABLE IF NOT EXISTS exposure(session TEXT, ts REAL NOT NULL, path TEXT NOT NULL, item_id TEXT NOT NULL, slot TEXT, sha TEXT)"
COLS = "(session, ts, path, item_id, slot, sha)"

INDEX = "CREATE INDEX IF NOT EXISTS exposure_session ON exposure(session, path)"   # the use gates read one session's rows on every gated call
# What a printed `brief` or `search` shows the agent to cite: doc paths (brief lines, `doc|` lines), a head's ref (path or rec:), record ids of a brief.
SHOWN = re.compile(r"^(?:doc\|[^|]*\|([^|]+)\||head\|[^|]*\|[^|]*\|([^|]+)\||- (?:\[[^\]]+\] )?(/\S+\.md) \u2014 |- (obs-[0-9a-f]+) )", re.M)


def shown(text):
    """Doc paths and record ids a printed brief or search names, for the exposure log."""
    return [g for m in SHOWN.finditer(text or "") for g in m.groups() if g]


def ensure(conn):
    """The table, with the `sha` column added to one made before it (rows already there keep sha NULL: `reason` does not know what they showed)."""
    conn.execute(SCHEMA)
    if "sha" not in {r[1] for r in conn.execute("PRAGMA table_info(exposure)")}:
        try:
            conn.execute("ALTER TABLE exposure ADD COLUMN sha TEXT")
        except sqlite3.OperationalError as error:
            if "duplicate column" not in str(error):   # another writer added it between the check and the ALTER
                raise
    conn.execute(INDEX)


def key(raw):
    """Host session id -> stored session key (None stays None)."""
    return hashlib.sha256(str(raw).encode()).hexdigest()[:24] if raw else None


def env_session():
    """Session of a CLI run: the id Claude Code (or the owner's script) puts in the environment, else None."""
    return key(os.environ.get("CLAUDE_CODE_SESSION_ID") or os.environ.get("MEMROVE_SESSION"))


def qhash(query):
    return "q:" + hashlib.sha1(str(query).encode("utf-8", "replace")).hexdigest()[:12]


def edge_key(src, dst, type):
    return f"{src}>{dst}:{type}"


def log_edges(state, shown, qh, session=None):
    """The edge lines an answer showed: path 'edge', item = the edge key, slot = query hash + '|' + the record on the other end (log, never rank)."""
    n = 0
    for src, dst, type, target in dict.fromkeys(shown):
        n += log(state, "edge", [edge_key(src, dst, type)], f"{qh}|{target}", session)
    return n


def log_edge_open(state, rid, session=None):
    """A record was opened: when this session was shown an edge line whose target it is, log path 'edge_open' with that edge key. -> rows written."""
    db = Path(state) / "memory.sqlite3" if state else None
    if not db or not db.is_file() or not session:
        return 0
    target = str(rid) if str(rid).startswith("/") else "rec:" + str(rid).removeprefix("rec:")   # a write-up is shown and opened by its absolute path
    try:
        conn = sqlite3.connect(db, timeout=2, isolation_level=None)
        try:
            ensure(conn)
            conn.execute("BEGIN IMMEDIATE")   # read then write under the write lock from the start: two opens racing in one session serialise (one row), and no lock upgrade can fail after the read
            rows = conn.execute("SELECT DISTINCT item_id FROM exposure WHERE path='edge' AND session=? AND slot LIKE ? AND item_id NOT IN (SELECT item_id FROM exposure WHERE path='edge_open' AND session=?)",
                                (session, "%|" + target, session)).fetchall()   # one open per (session, edge): a repeated show adds nothing
            conn.executemany(f"INSERT INTO exposure{COLS} VALUES(?,?,?,?,?,NULL)", [(session, time.time(), "edge_open", r[0], target.removeprefix("rec:")) for r in rows])
            conn.execute("COMMIT")
        finally:
            conn.close()   # an open transaction (an error above) rolls back here
    except sqlite3.Error:   # locked past the timeout: this open is not logged (the log fails open)
        return 0
    return len(rows)


def log(state, path, ids, slot=None, session=None, shas=None):
    """path: rules|card|jit|recall|zoom|show|search|reason; slot: the block/section, or the query hash for search. shas: {id: revise.sha_of of the record as shown} for an open
    (show, zoom, why), so `reason` can tell a record changed since. -> rows written."""
    ids = [str(i) for i in dict.fromkeys(ids or ()) if i]
    db = Path(state) / "memory.sqlite3" if state else None
    if not ids or not db or not db.is_file():
        return 0
    try:
        conn = sqlite3.connect(db, timeout=2)
        try:
            ensure(conn)
            now = time.time()
            conn.executemany(f"INSERT INTO exposure{COLS} VALUES(?,?,?,?,?,?)", [(session, now, path, i, slot, (shas or {}).get(i)) for i in ids])
            conn.commit()
        finally:
            conn.close()
        return len(ids)
    except Exception:
        return 0
