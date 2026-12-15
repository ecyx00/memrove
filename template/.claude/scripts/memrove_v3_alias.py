"""Session alias table: one session, three key forms (full id, 24-hex sha256 prefix the hook stores, `src:<id>` of the subject cards).
state table `session_alias(key PRIMARY KEY, session)`: insert-only, so a key maps to one session (invariant I7); a second, different session offered
for a key is kept out and logged in `session_alias_conflict`. `rebuild` only adds (never a session a hard forget listed in `forgotten` as `session:<id>`); it never truncates or rewrites a row. Every reader that joins sessions goes through canon()."""
import contextlib
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def short(sid):
    return hashlib.sha256(str(sid).encode()).hexdigest()[:24]


def add(db, key, session, src=""):
    """-> True when the pair is stored (new or already there), False when `key` already maps to another session (logged)."""
    key, session = str(key or ""), str(session or "")
    if not key or not session:
        return False
    db.execute("INSERT OR IGNORE INTO session_alias VALUES (?,?,?,?)", (key, session, src, _now()))
    kept = db.execute("SELECT session FROM session_alias WHERE key=?", (key,)).fetchone()[0]
    if kept == session:
        return True
    db.execute("INSERT OR IGNORE INTO session_alias_conflict VALUES (?,?,?,?)", (key, kept, session, _now()))
    return False


def add_session(db, sid, src=""):
    """A full session id with its two other forms: sid -> sid, the 24-hex hash -> sid. (`src:<sid>` rows come from the cards, see rebuild.)"""
    return [add(db, sid, sid, src), add(db, short(sid), sid, src)]


def canon(db, key):
    """The session a key stands for: the table row, else the key without a `src:` prefix, else the key itself. Reads one row."""
    key = str(key or "")
    for k in (key, key.partition(":")[2] if ":" in key else ""):
        if k:
            row = db.execute("SELECT session FROM session_alias WHERE key=?", (k,)).fetchone()
            if row:
                return row[0]
    return key.partition(":")[2] if key.startswith("src:") else key


def _col(path, sql):
    """First column of a query over another sqlite file of the state (read-only); [] when the file or the table is not there."""
    if not path.exists():
        return []
    try:
        with contextlib.closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)) as src:
            return [r[0] for r in src.execute(sql) if r[0]]
    except sqlite3.OperationalError:
        return []  # an older layout without that table


def rebuild(db, state):
    """Add every session the sources know: record sessions, session-projects.json keys, imports.db sessions, cards.db `src:<id>` keys. -> rows added."""
    before = db.execute("SELECT count(*) FROM session_alias").fetchone()[0]
    state = Path(state)
    full = {r[0] for r in db.execute("SELECT DISTINCT json_extract(payload,'$.session') FROM records") if r[0]} | set(_col(state / "chatlog" / "imports.db", "SELECT DISTINCT session FROM x"))
    try:
        full |= set(json.loads((state / "session-projects.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass  # no file or an unreadable one: the other sources still add
    try:
        gone = {h[8:] for (h,) in db.execute("SELECT hash FROM forgotten WHERE hash LIKE 'session:%'")}  # Core.forget hard of a session
    except sqlite3.OperationalError:
        gone = set()  # a store from before the table
    full -= gone
    hashes = {short(x): x for x in full}
    for sid in sorted(full):
        if hashes.get(sid, sid) == sid:  # a key that is the 24-hex form of another known session is not a session itself
            add_session(db, sid)
    for key in _col(state / "chatlog" / "cards.db", "SELECT DISTINCT session FROM win"):
        if key.startswith("src:") and key[4:] not in gone:
            add(db, key, key[4:], "cards")
    return db.execute("SELECT count(*) FROM session_alias").fetchone()[0] - before
