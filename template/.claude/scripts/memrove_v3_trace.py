"""Trace lane: tool calls, tool results and subagent text of Claude Code transcripts, searchable apart from the chat log.

state/trace/
  trace.sqlite3   blocks (one row per transcript content block) + fts (the redacted, capped text, rowid = blocks.id), files (the cursor
                  per transcript), status (last ok / error / files behind), hidden + hidden_sessions (forgotten, never re-indexed), seen, meta
  trace.lock      flock, taken per file: the chat lock is never held and a long backfill gives way between files

Design: docs/state/2026-12-06-cluede-parts-design.md (part 2) and the state audit next to it (B1-B12).
Rules: secrets are redacted before the text is cut and before it is indexed; a call that reads a sensitive file or dumps secrets withholds the
whole block and the whole result; a result whose call is unknown is withheld. Main-session owner and assistant text stays in the chat log.
`memrove trace --open ID` re-reads the block from the transcript and redacts it on the way out.
"""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import time

import memrove_v3_chatlog as chatlog
from memrove_v3_secrets import MASK, PATTERNS, _custom_literals, redact

FLOOR = 2 << 30            # free bytes the index may never eat into (2 GiB)
HEAD, TAIL = 3000, 1000    # characters kept of a block: its head and its tail; --open gives the rest (values from the size sample)
RATIO0 = 0.1               # index bytes per transcript byte assumed until this index has measured its own (sample 2026-12-06: 0.078)
KEEP_DAYS = 400            # rows of a transcript Claude has deleted live this long (it keeps files 365 days)
SENS_VERSION = "1"         # bump when the whole-block rules change, so every row is redacted again
POINTER_MS = 50
STUB_SENSITIVE, STUB_UNKNOWN = "[withheld: sensitive call]", "[withheld: call unknown]"

WORDS = r"(?i:pass(?:word|wd|phrase)|secret|token|api[_-]?key|private[_-]?key|credential)"
SENS_PATH = re.compile(
    r"""(?i)(?:^|[/\s'"=~:])(?:\.env(?:\.[\w.-]+)?|id_(?:rsa|dsa|ecdsa|ed25519)[\w.-]*|[\w.-]*\.(?:pem|p12|pfx|key)|\.netrc|\.npmrc|\.pgpass|\.pypirc|\.git-credentials|gh/hosts\.ya?ml"""
    r"""|credentials(?:\.[\w.]+)?|\.aws/|\.ssh/|\.docker/config\.json|\.kube/config|secrets?\.(?:json|ya?ml|toml|env))(?=$|[\s'"/;|&)])""")
DUMP = re.compile(
    r"""(?:^|[;&|(]\s*|\bxargs\s+|\bsudo\s+)(?:env|export\s+-p|declare\s+-x|set)\s*(?:$|[;&|)>])|\bprintenv\b|\bgh\s+auth\s+token\b"""
    r"""|\bsecurity\s+find-(?:generic|internet)-password\b|\bop\s+(?:read|item\s+get)\b|\baws\s+(?:configure\s+get|secretsmanager\s+get-secret-value|sts\s+get-session-token)"""
    r"""|\bgcloud\s+auth\s+print-(?:access|identity)-token\b|/proc/\S*/environ\b|\bkubectl\s+get\s+secrets?\b|(?i:\$\{?\w*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD)\w*)"""
    rf"""|\b(?:grep|egrep|fgrep|rg|ag|ack)\b[^\n|;&]{{0,300}}?(?:{WORDS})""")   # a search for a secret-named word prints the matching lines, secrets included
# name=value / name: value where the name holds a secret word, whatever the value's length or shape (redact() needs 8+ characters and a name that stands alone)
NAMED = re.compile(r"""(?i)((?:pass(?:word|wd|phrase)|secret|token|api[_-]?key|private[_-]?key|credential)[\w.-]*\\*["']?\s*[:=]\s*\\*["']?)[^\s"',;\\]+""")
# a secret-named flag followed by its value after a space (`--password hunter2`), and the short -p/-P of tools that take a password that way
FLAGS = re.compile(r"""(?i)(--[\w-]*(?:pass(?:word|wd|phrase)|secret|token|api-?key|private-?key|credential)[\w-]*\s+)(?!-)("[^"]*"|'[^']*'|[^\s;|&]+)""")
FLAG_P = re.compile(r"""(\b(?:sshpass|mysql\w*|psql|docker\s+login|htpasswd|smbclient|zip|unzip|7z|ftp|openssl)\b[^\n;|&]{0,300}?\s-[pP]\s+)("[^"]*"|'[^']*'|[^\s;|&]+)""")
PATHY = ("file_path", "path", "notebook_path", "pattern", "glob", "filename", "file")


def dir_of(state):
    return Path(state) / "trace"


def db_path(state):
    return dir_of(state) / "trace.sqlite3"


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, inode INTEGER, off INTEGER, tail TEXT, size INTEGER, sid TEXT, status TEXT, root TEXT);
CREATE TABLE IF NOT EXISTS blocks(id INTEGER PRIMARY KEY, uuid TEXT NOT NULL, part INTEGER NOT NULL, sid TEXT, kind TEXT, tool TEXT, tuid TEXT, ts TEXT,
  project TEXT, path TEXT, off INTEGER, withheld INTEGER DEFAULT 0, chars INTEGER, sens INTEGER DEFAULT 0, UNIQUE(uuid, part));
CREATE INDEX IF NOT EXISTS blocks_tuid ON blocks(tuid) WHERE tuid IS NOT NULL;
CREATE INDEX IF NOT EXISTS blocks_sid ON blocks(sid);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(text);
CREATE TABLE IF NOT EXISTS seen(uuid TEXT, part INTEGER, sid TEXT, PRIMARY KEY(uuid, part, sid));
CREATE TABLE IF NOT EXISTS hidden(uuid TEXT, part INTEGER, PRIMARY KEY(uuid, part));
CREATE TABLE IF NOT EXISTS hidden_sessions(sid TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS hidden_text(h TEXT PRIMARY KEY, n INTEGER);   -- salted sha256 (meta 'salt') and length of a forgotten text: the text itself is not kept
CREATE TABLE IF NOT EXISTS status(id INTEGER PRIMARY KEY CHECK(id=1), ok_at TEXT, error TEXT, behind INTEGER);
INSERT OR IGNORE INTO status VALUES (1, NULL, NULL, 0);
"""


def connect(state, create=False, read=False, patience=1):
    """The index, or None when it does not exist (the lane is opt-in: `memrove trace --sync` creates it). read: no schema write, query only, `patience` seconds of busy wait."""
    p = db_path(state)
    if not p.exists() and not create:
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(p, timeout=patience if read else 30, isolation_level=None)  # explicit transactions below
    if read:
        db.execute("PRAGMA query_only=ON")
        return db
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.executescript(SCHEMA)
    return db


def mask(text, state):
    """redact() plus the named-value rule: what every indexed, printed or re-read text goes through."""
    text = NAMED.sub(lambda m: m.group(1) + MASK, redact(text, state)[0])
    return FLAG_P.sub(lambda m: m.group(1) + MASK, FLAGS.sub(lambda m: m.group(1) + MASK, text))


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rules_hash(state):
    """Fingerprint of everything that decides what is masked: the patterns, the owner's literals, the whole-block rules."""
    h = hashlib.sha256()
    for part in [p.pattern for p in PATTERNS] + _custom_literals(state) + [SENS_PATH.pattern, DUMP.pattern, NAMED.pattern, FLAGS.pattern, FLAG_P.pattern, SENS_VERSION]:
        h.update(part.encode("utf-8") + b"\0")
    return h.hexdigest()[:16]


# ---- what a transcript record holds ----------------------------------------------------------------------------------------

def _call_text(inp):
    if not isinstance(inp, dict):
        return json.dumps(inp, ensure_ascii=False)
    if isinstance(inp.get("command"), str) and len(inp) <= 3:
        return inp["command"] + "".join(f"\n{k}: {v}" for k, v in inp.items() if k != "command" and isinstance(v, str))
    return "\n".join(f"{k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}" for k, v in inp.items())


def sensitive(tool, inp):
    """True when the call reads or writes a sensitive file or dumps secrets: its result (and, for a write, the call) is never indexed."""
    if not isinstance(inp, dict):
        return False
    if isinstance(inp.get("command"), str) and (SENS_PATH.search(inp["command"]) or DUMP.search(inp["command"])):
        return True
    if isinstance(inp.get("pattern"), str) and re.search(WORDS, inp["pattern"]):   # the Grep tool searching for a secret-named word
        return True
    return any(isinstance(v, str) and SENS_PATH.search(v) for k, v in inp.items() if k in PATHY or "path" in k)


def extract(r, side=False):
    """Blocks of one transcript record -> [{part, kind, tool, tuid, text, sens}]. text is whole and unredacted. part = index in the content list.
    side: the record belongs to a subagent (file under subagents/ or isSidechain), so its text blocks are indexed too."""
    msg = r.get("message") if isinstance(r.get("message"), dict) else {}
    if r.get("type") not in ("user", "assistant") or msg.get("model") == "<synthetic>":
        return []
    content = msg.get("content")
    content = [{"type": "text", "text": content}] if isinstance(content, str) else content if isinstance(content, list) else []
    side = side or bool(r.get("isSidechain"))
    out = []
    for i, b in enumerate(content):
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "tool_use":
            out.append({"part": i, "kind": "call", "tool": b.get("name") or "?", "tuid": b.get("id"), "text": _call_text(b.get("input")),
                        "sens": sensitive(b.get("name"), b.get("input")), "write": b.get("name") in ("Write", "Edit", "MultiEdit", "NotebookEdit")})
        elif t == "tool_result":
            body = b.get("content")
            text = body if isinstance(body, str) else "\n".join(x.get("text", "") for x in body if isinstance(x, dict) and isinstance(x.get("text"), str)) if isinstance(body, list) else ""
            out.append({"part": i, "kind": "result", "tool": None, "tuid": b.get("tool_use_id"), "text": text})
        elif t == "text" and side and isinstance(b.get("text"), str) and b["text"].strip():
            out.append({"part": i, "kind": "subagent", "tool": None, "tuid": None, "text": b["text"]})
    return out


def cap(text):
    if len(text) <= HEAD + TAIL:
        return text
    return text[:HEAD] + f"\n...[{len(text) - HEAD - TAIL} chars omitted; memrove trace --open ID]...\n" + text[-TAIL:]


# ---- files --------------------------------------------------------------------------------------------------------------------

def is_sub(path):
    return Path(path).parent.name == "subagents"


def path_sid(path):
    p = Path(path)
    return p.parents[1].name if is_sub(p) else p.stem


def transcripts(home):
    base = Path(home) / ".claude" / "projects"
    return sorted(base.glob("*/*.jsonl")) + sorted(base.glob("*/*/subagents/*.jsonl"))


def _gate(path):
    """-> (None, project, root) when the file may be indexed, else (reason, None, root or None). Fail closed: no known working directory, no index."""
    path = Path(path)
    try:
        open(path, "rb").close()   # unreadable now is not "no cwd": it is retried (a permission flip, a TCC prompt), see _skip
    except PermissionError as exc:
        return f"skip:unreadable ({exc.errno})", None, None
    cwd = chatlog.source_cwd("claude", path)
    if cwd is None and is_sub(path):  # an attachment-heavy subagent start carries no cwd: its session's main file does
        cwd = chatlog.source_cwd("claude", path.parents[2] / f"{path.parents[1].name}.jsonl")
    if cwd is None:
        return "skip:no-cwd", None, None
    from memrove_v3_project import project_name, project_root
    try:
        root = project_root(cwd)
        if (root / ".memrove" / "no-memory").exists():
            return "skip:no-memory", None, str(root)
        n = project_name(cwd)
    except OSError as exc:
        return f"skip:unreadable-project ({exc.errno})", None, None
    return None, (None if n == "unknown" else n), str(root)


def _tail_hash(path, off):
    with open(path, "rb") as f:
        f.seek(max(0, off - 64))
        return hashlib.sha256(f.read(min(64, off))).hexdigest()[:16]


def _resume_offset(path, row, ino):
    """Where to read on: the stored offset when the file is the one we read (same inode, a newline before the offset, the 64 bytes before it unchanged), else 0."""
    if not row or row[0] != ino or not row[1]:
        return 0
    try:
        with open(path, "rb") as f:
            f.seek(row[1] - 1)
            if f.read(1) != b"\n":
                return 0
        return row[1] if _tail_hash(path, row[1]) == row[2] else 0
    except OSError:
        return 0


def _free(state):
    return shutil.disk_usage(dir_of(state)).free


def _ratio(db, state):
    """Index bytes per transcript byte read so far; RATIO0 until 20 MB were read (the measurement needs a sample)."""
    row = db.execute("SELECT v FROM meta WHERE k='in_bytes'").fetchone()
    n = float(row[0]) if row else 0.0
    size = sum(f.stat().st_size for f in dir_of(state).glob("trace.sqlite3*"))
    return size / n if n > (20 << 20) else RATIO0


def _set_status(db, error=None, behind=None, ok=False):
    db.execute("UPDATE status SET error=?, behind=COALESCE(?, behind), ok_at=CASE WHEN ? THEN ? ELSE ok_at END WHERE id=1", (error, behind, ok, _now()))


def _do_file(db, state, path, st, project, root, sid_file, hid, behind):
    """Index what one transcript gained, in one transaction with its cursor and the status row. -> blocks added."""
    row = db.execute("SELECT inode, off, tail FROM files WHERE path=?", (str(path),)).fetchone()
    off = _resume_offset(path, row, st.st_ino)
    side, added, pos = is_sub(path), 0, off
    db.execute("BEGIN IMMEDIATE")
    needles, salt = {}, _salt(db)
    for h, n in db.execute("SELECT h, n FROM hidden_text"):
        needles.setdefault(n, set()).add(h)
    try:
        for start, end, r in chatlog._lines(path, off):
            pos = end
            if not r or r.get("type") not in ("user", "assistant") or chatlog.is_probe(r) or not isinstance(r.get("uuid"), str):
                continue
            sid = r["sessionId"] if isinstance(r.get("sessionId"), str) else sid_file
            if sid in hid:
                continue
            for it in extract(r, side):
                key = (r["uuid"], it["part"])
                if db.execute("SELECT 1 FROM hidden WHERE uuid=? AND part=?", key).fetchone():
                    continue
                if needles and _holds_hidden(_fold(it["text"]), needles, salt):   # text the owner forgot by text: never indexed, whichever record carries it
                    continue
                withheld, text, sens = 0, it["text"], int(bool(it.get("sens")))
                if it["kind"] == "call" and sens and it["write"]:
                    withheld, text = 1, STUB_SENSITIVE       # a write to a sensitive file carries the secret in the call itself
                elif it["kind"] == "result":
                    call = db.execute("SELECT tool, sens FROM blocks WHERE tuid=? AND kind='call'", (it["tuid"],)).fetchone() if it["tuid"] else None
                    it["tool"] = call[0] if call else None
                    if call is None or call[1]:              # unknown call (not seen yet, forgotten) or a sensitive one: fail closed
                        withheld, text = 1, STUB_UNKNOWN if call is None else STUB_SENSITIVE
                if not withheld:
                    text = cap(mask(text, state))       # whole block first, then the cut: a key split at the cap would no longer match
                cur = db.execute("INSERT OR IGNORE INTO blocks(uuid,part,sid,kind,tool,tuid,ts,project,path,off,withheld,chars,sens) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                 (*key, sid, it["kind"], it["tool"], it["tuid"] if it["kind"] == "call" else None, r.get("timestamp"), project, str(path), start,
                                  withheld, len(it["text"]), sens))
                if cur.rowcount:
                    db.execute("INSERT INTO fts(rowid, text) VALUES (?,?)", (cur.lastrowid, text))
                    added += 1
                else:  # the same record in a resumed or forked copy: first file wins, the other session is remembered for forget
                    db.execute("INSERT OR IGNORE INTO seen VALUES (?,?,?)", (*key, sid))
        db.execute("INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?,?,?)", (str(path), st.st_ino, pos, _tail_hash(path, pos) if pos else "", st.st_size, sid_file, "ok", root))
        db.execute("INSERT OR REPLACE INTO meta VALUES ('in_bytes', COALESCE((SELECT v FROM meta WHERE k='in_bytes'), 0) + ?)", (max(0, pos - off),))
        _set_status(db, None, behind, ok=True)
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    return added


def _purge_path(db, path):
    """Drop what a transcript put in the index (a session that became no-memory): rows, text and index terms. Caller holds the transaction."""
    ids = [i for (i,) in db.execute("SELECT id FROM blocks WHERE path=?", (str(path),)).fetchall()]
    db.executemany("DELETE FROM fts WHERE rowid=?", [(i,) for i in ids])
    db.executemany("DELETE FROM blocks WHERE id=?", [(i,) for i in ids])
    return len(ids)


def _scrub(db):
    """After a purge: merge the FTS segments (deleted entries live on until then) and truncate the WAL (it holds the old page images)."""
    db.execute("INSERT INTO fts(fts) VALUES('optimize')")
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _skip(db, path, st, why, behind, root=None):
    db.execute("PRAGMA secure_delete=ON")
    db.execute("BEGIN IMMEDIATE")
    dropped = _purge_path(db, path) if why == "skip:no-memory" else 0   # indexed before the owner opted out: the rows go with the opt-out
    size = -1 if why.startswith("skip:unreadable") else st.st_size   # size -1 never equals a real size: the next sync reads the file again
    db.execute("INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?,?,?)", (str(path), st.st_ino, 0, "", size, path_sid(path), why, root))
    _set_status(db, None, behind, ok=True)
    db.execute("COMMIT")
    if dropped:
        _scrub(db)


def _one(db, state, p, st, behind):
    """One transcript: skipped (forgotten session, opted-out or unknown project, unreadable) or indexed. -> blocks added. Retryable errors propagate."""
    hid = {s for (s,) in db.execute("SELECT sid FROM hidden_sessions")}
    try:
        why, project, root = ("skip:forgotten", None, None) if path_sid(p) in hid else _gate(p)
    except FileNotFoundError:
        return 0  # gone between listing and reading
    if why:
        _skip(db, p, st, why, behind, root)
        return 0
    try:
        return _do_file(db, state, p, st, project, root, path_sid(p), hid, behind)
    except FileNotFoundError:
        return 0  # gone between listing and reading (Claude's own cleanup): nothing to index
    except PermissionError as exc:  # permanent until the owner changes the mode: recorded, read again only when the file changes
        _skip(db, p, st, f"skip:unreadable ({exc.errno})", behind, root)
        return 0


def reredact(db, state):
    """The masking rules changed since rows were written: mask every row again (idempotent), then record the new fingerprint."""
    last, changed, fingerprint = 0, 0, rules_hash(state)   # the fingerprint of the rules these rows are masked with, taken before the pass
    db.execute("PRAGMA secure_delete=ON")
    while True:
        rows = db.execute("SELECT b.id, f.text FROM blocks b JOIN fts f ON f.rowid=b.id WHERE b.id>? AND b.withheld=0 ORDER BY b.id LIMIT 2000", (last,)).fetchall()
        if not rows:
            break
        db.execute("BEGIN IMMEDIATE")
        for i, text in rows:
            new = mask(text, state)
            if new != text:
                db.execute("UPDATE fts SET text=? WHERE rowid=?", (new, i))
                changed += 1
        db.execute("COMMIT")
        last = rows[-1][0]
    db.execute("INSERT OR REPLACE INTO meta VALUES ('rules', ?)", (fingerprint,))
    if changed:
        _scrub(db)


def purge_optouts(db):
    """A project that got `.memrove/no-memory` after its transcripts were indexed: drop their rows now, not when the file next grows. -> rows dropped."""
    n = 0
    for (root,) in db.execute("SELECT DISTINCT root FROM files WHERE root IS NOT NULL AND status='ok'").fetchall():
        if not (Path(root) / ".memrove" / "no-memory").exists():
            continue
        db.execute("PRAGMA secure_delete=ON")
        db.execute("BEGIN IMMEDIATE")
        dropped = 0
        for (p,) in db.execute("SELECT path FROM files WHERE root=? AND status='ok'", (root,)).fetchall():
            dropped += _purge_path(db, p)
        db.execute("UPDATE files SET status='skip:no-memory', off=0, tail='' WHERE root=? AND status='ok'", (root,))
        db.execute("COMMIT")
        if dropped:
            _scrub(db)
        n += dropped
    return n


def prune(db):
    """Rows of a transcript Claude deleted: dropped after KEEP_DAYS; younger ones stay (and --open says the file is gone)."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=KEEP_DAYS)).isoformat()
    for (p,) in db.execute("SELECT path FROM files").fetchall():
        if Path(p).exists():
            continue
        db.execute("BEGIN IMMEDIATE")
        ids = [i for (i,) in db.execute("SELECT id FROM blocks WHERE path=? AND ts<?", (p, cutoff)).fetchall()]
        db.executemany("DELETE FROM fts WHERE rowid=?", [(i,) for i in ids])
        db.executemany("DELETE FROM blocks WHERE id=?", [(i,) for i in ids])
        if not db.execute("SELECT 1 FROM blocks WHERE path=?", (p,)).fetchone():
            db.execute("DELETE FROM files WHERE path=?", (p,))
        db.execute("COMMIT")


def sync(state, home=None, budget=None, create=True):
    """Index what the transcripts gained, newest file first, one transaction per file. budget: seconds after which no new file starts.
    The 2 GiB free-disk floor holds for every file. -> {"files", "blocks", "behind", "error", "locked"}; nothing is written outside <state>/trace/."""
    home = Path(home) if home else Path.home()
    db = connect(state, create)
    if db is None:
        return {"files": 0, "blocks": 0, "behind": 0, "error": None, "locked": False}
    t0, out = time.monotonic(), {"files": 0, "blocks": 0, "behind": 0, "error": None, "locked": False}
    lockfile = dir_of(state) / "trace.lock"
    try:
        if create:   # an explicit `memrove trace --sync`: from now on the hook's worker keeps the index fresh (a forget alone creates the db but does not opt in)
            db.execute("INSERT OR IGNORE INTO meta VALUES ('opted_in', '1')")
        have = dict(db.execute("SELECT k, v FROM meta WHERE k='rules'").fetchall())
        with chatlog.lock(state, wait=False, path=lockfile) as got:
            if not got:   # another sync is running: it lists the transcripts, this one does not stat thousands of files to find that out
                out["locked"] = True
                return out
            _apply_pending(db, state, home)
            if have.get("rules") != rules_hash(state):
                reredact(db, state)
            purge_optouts(db)
        pending = []
        for p in transcripts(home):
            try:
                st = p.stat()
            except OSError:
                continue
            row = db.execute("SELECT inode, size FROM files WHERE path=?", (str(p),)).fetchone()
            if row != (st.st_ino, st.st_size):
                pending.append((st.st_mtime, p, st))
        pending.sort(key=lambda x: -x[0])
        hid = {s for (s,) in db.execute("SELECT sid FROM hidden_sessions")}
        grown = [p for _, p, _ in pending if path_sid(p) in hid]
        if grown:   # D3b: records a forgotten session got after its forget; hidden first, so a copy in a newer file of another session stays out
            with chatlog.lock(state, wait=False, path=lockfile) as got:
                if not got:   # another sync holds the lane: no file may be read before these keys are hidden, so this pass stops here
                    out["locked"] = True
                    return out
                _hide_keys(db, [k for p in grown for k in file_keys(p)])
        left = len(pending)
        for mtime, p, st in pending:
            if budget is not None and time.monotonic() - t0 > budget:
                break
            if _free(state) - (st.st_size * _ratio(db, state)) < FLOOR:
                out["error"] = f"disk floor: less than {FLOOR >> 30} GiB would stay free; indexed back to {datetime.fromtimestamp(mtime).date()}"
                break
            with chatlog.lock(state, wait=False, path=lockfile) as got:
                if not got:
                    out["locked"] = True
                    break
                try:
                    out["blocks"] += _one(db, state, p, st, left - 1)
                    out["files"] += 1
                except sqlite3.OperationalError as exc:  # disk full, database locked: retryable, the next sync starts at this file again
                    out["error"] = f"{type(exc).__name__}: {exc}"
                    break
            left -= 1
        out["behind"] = left
        if out["locked"]:
            return out  # another sync owns the status row
        if not out["error"] and not left:
            prune(db)
        db.execute("BEGIN IMMEDIATE")
        _set_status(db, out["error"], left, ok=not out["error"])
        db.execute("COMMIT")
        return out
    except BaseException as exc:
        if not isinstance(exc, KeyboardInterrupt):
            _record_failure(db, exc)
        raise
    finally:
        db.close()


def _record_failure(db, exc):
    """A sync that dies leaves its reason where `memrove trace` and the pointer line read it, so an outage is not a silent 'no hits'."""
    try:
        if db.in_transaction:
            db.execute("ROLLBACK")
        db.execute("BEGIN IMMEDIATE")
        _set_status(db, f"{type(exc).__name__}: {exc}")
        db.execute("COMMIT")
    except sqlite3.Error as inner:  # a full disk can refuse even this row: say so where the worker's stderr goes
        print(f"trace: could not record failure {exc!r}: {inner!r}", file=sys.stderr)


# ---- forget -------------------------------------------------------------------------------------------------------------------

def _drop(db, ids):
    for i in ids:
        key = db.execute("SELECT uuid, part FROM blocks WHERE id=?", (i,)).fetchone()
        if key:
            db.execute("INSERT OR IGNORE INTO hidden VALUES (?,?)", key)
        db.execute("DELETE FROM fts WHERE rowid=?", (i,))
        db.execute("DELETE FROM blocks WHERE id=?", (i,))


def _fold(text):
    return " ".join(str(text).split()).casefold()


def _salt(db):
    """Random salt of this index's hidden_text hashes (meta 'salt'), so a hash cannot be matched against a precomputed table or another install.
    An index that already holds unsalted hashes keeps salt '' (those rows cannot be rehashed: the text is gone)."""
    row = db.execute("SELECT v FROM meta WHERE k='salt'").fetchone()
    if row:
        return row[0]
    salt = "" if db.execute("SELECT 1 FROM hidden_text LIMIT 1").fetchone() else os.urandom(16).hex()
    db.execute("INSERT OR IGNORE INTO meta VALUES ('salt', ?)", (salt,))
    return db.execute("SELECT v FROM meta WHERE k='salt'").fetchone()[0]


def _h(salt, text):
    return hashlib.sha256((salt + text).encode()).hexdigest()


def _holds_hidden(folded, needles, salt=""):
    """Does the folded text hold a forgotten text? needles: {length: {sha256}}. Only the starts of a word are tried (a hash cannot be searched for as a substring)."""
    for n, hashes in needles.items():
        if len(folded) >= n and any(_h(salt, folded[m.start():m.start() + n]) in hashes for m in re.finditer(r"(?<!\w)\S", folded)):
            return True
    return False


@contextmanager
def _exclusive(state, seconds=10):
    """The trace lock for a forget: waits up to `seconds` (a sync holds it for one file), then raises a retryable OperationalError instead of waiting for a whole backfill."""
    end = time.monotonic() + seconds
    while True:
        with chatlog.lock(state, wait=False, path=dir_of(state) / "trace.lock") as got:
            if got:
                yield
                return
        if time.monotonic() > end:
            raise sqlite3.OperationalError("trace lock is busy")
        time.sleep(0.2)


def _forget_text(db, needles):
    db.execute("PRAGMA secure_delete=ON")
    db.execute("BEGIN IMMEDIATE")
    salt = _salt(db)
    db.executemany("INSERT OR IGNORE INTO hidden_text VALUES (?,?)", [(_h(salt, n), len(n)) for n in needles])   # the sync drops later blocks that carry it
    ids = [i for i, t in db.execute("SELECT rowid, text FROM fts") if any(n in _fold(t) for n in needles)]
    _drop(db, ids)
    db.execute("COMMIT")
    _scrub(db)
    return len(ids)


def file_keys(path):
    """(uuid, part) of every block one transcript file can yield."""
    for _, _, r in chatlog._lines(path, 0):
        if r and isinstance(r.get("uuid"), str):
            yield from ((r["uuid"], b["part"]) for b in extract(r, True))


def session_keys(home, sid):
    """(uuid, part) of every block the transcripts of session `sid` can yield, indexed or not yet."""
    base = Path(home) / ".claude" / "projects"
    for path in sorted(base.glob(f"*/{sid}.jsonl")) + sorted(base.glob(f"*/{sid}/subagents/*.jsonl")):
        yield from file_keys(path)


def _hide_keys(db, keys):
    """Keys join `hidden`; a block already indexed under one of them (a copy read before) goes too. -> rows dropped."""
    keys = list(set(keys))
    if not keys:
        return 0
    db.execute("PRAGMA secure_delete=ON")
    db.execute("BEGIN IMMEDIATE")
    db.executemany("INSERT OR IGNORE INTO hidden VALUES (?,?)", keys)
    ids = [i for k in keys for (i,) in db.execute("SELECT id FROM blocks WHERE uuid=? AND part=?", k)]
    _drop(db, ids)
    db.execute("COMMIT")
    if ids:
        _scrub(db)
    return len(ids)


def _forget_session(db, sid, home):
    db.execute("PRAGMA secure_delete=ON")
    db.execute("BEGIN IMMEDIATE")
    ids = [i for (i,) in db.execute("SELECT id FROM blocks WHERE sid=? UNION SELECT b.id FROM blocks b JOIN seen s ON s.uuid=b.uuid AND s.part=b.part WHERE s.sid=?", (sid, sid))]
    _drop(db, ids)
    db.execute("DELETE FROM seen WHERE sid=?", (sid,))
    db.execute("INSERT OR IGNORE INTO hidden_sessions VALUES (?)", (sid,))
    db.executemany("INSERT OR IGNORE INTO hidden VALUES (?,?)", list(session_keys(home, sid)))   # its records stay out when a resumed copy in another file carries them
    db.execute("COMMIT")
    _scrub(db)
    return len(ids)


def hide_text(state, needles):
    """Hard forget by text: delete every indexed block that holds one of `needles` (folded: whitespace joined, casefolded; callers pass 8+ characters), remember the keys
    and the needles' hashes, so neither a re-read nor a later record with the same text brings it back. Creates the index when there is none (the marker must outlive it).
    -> rows deleted. Raises sqlite3.OperationalError (retryable) when the lane stays locked or busy: the caller queues it with queue_forget.
    shortcut: matches the indexed (capped) text only, not the middle of a long block that --open can still read; upgrade by a transcript scan if that matters."""
    needles = [n for n in map(_fold, needles) if n]
    with _exclusive(state):
        db = connect(state, create=True)
        try:
            return _forget_text(db, needles)
        finally:
            db.close()


def forget_session(state, sid, home=None):
    """Hard forget of a session: its blocks, every copy of its records that sits in another session's file (indexed or not yet), and the session itself is never read again.
    Creates the index when there is none. Raises sqlite3.OperationalError (retryable) like hide_text."""
    with _exclusive(state):
        db = connect(state, create=True)
        try:
            return _forget_session(db, sid, Path(home) if home else Path.home())
        finally:
            db.close()


def _forget_hashes(db, item):
    """A queued text forget: only the salted hashes of the needles are kept (item {"hashes": [[length, sha256]], "salt"}), never the text. Same effect as _forget_text,
    matched on word starts as the sync does."""
    db.execute("PRAGMA secure_delete=ON")
    db.execute("BEGIN IMMEDIATE")
    row = db.execute("SELECT v FROM meta WHERE k='salt'").fetchone()
    if row is None:
        db.execute("INSERT INTO meta VALUES ('salt', ?)", (item["salt"],))
    elif row[0] != item["salt"]:
        db.execute("ROLLBACK")
        raise RuntimeError("trace index salt changed since the forget was queued: forget the text again")  # permanent: the hashes cannot be re-salted
    db.executemany("INSERT OR IGNORE INTO hidden_text VALUES (?,?)", [(h, n) for n, h in item["hashes"]])
    needles = {}
    for n, h in item["hashes"]:
        needles.setdefault(n, set()).add(h)
    ids = [i for i, t in db.execute("SELECT rowid, text FROM fts") if _holds_hidden(_fold(t), needles, item["salt"])]
    _drop(db, ids)
    db.execute("COMMIT")
    _scrub(db)
    return len(ids)


def queue_forget(state, item):
    """A forget the lane could not take now ({"needles": [...]} or {"session": sid}): kept in forget-pending.jsonl, applied first thing by the next sync.
    Needles are stored as salted hashes with the index's salt (read without a write), never as text."""
    if "needles" in item:
        db = connect(state, read=True)
        row = db and db.execute("SELECT v FROM meta WHERE k='salt'").fetchone()
        if db:
            db.close()
        salt = row[0] if row else os.urandom(16).hex()  # no index or no salt yet: the apply step installs this one when the index still has none
        ns = [_fold(n) for n in item["needles"]]
        item = {"hashes": [[len(n), _h(salt, n)] for n in ns if n], "salt": salt}
    p = dir_of(state) / "forget-pending.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(item) + "\n")


def _apply_pending(db, state, home):
    """Caller holds the trace lock. The file is renamed first, so a queue_forget during the pass lands in a fresh file; an item the db still refuses goes back."""
    p = dir_of(state) / "forget-pending.jsonl"
    work = p.with_suffix(".work")   # left over by a crash: read again
    if p.exists() and not work.exists():
        os.replace(p, work)
    if not work.exists():
        return
    lines = [ln for ln in work.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for n, line in enumerate(lines):
        item = json.loads(line)      # a torn line is not guessed at: the sync fails loud and the status row says why
        try:
            _forget_text(db, item["needles"]) if "needles" in item else _forget_hashes(db, item) if "hashes" in item else _forget_session(db, item["session"], home)
        except sqlite3.OperationalError:   # retryable: this and the rest wait for the next sync
            for rest in lines[n:]:
                queue_forget(state, json.loads(rest))
            break
    work.unlink()


# ---- reading ------------------------------------------------------------------------------------------------------------------

def _match(query):
    words = re.findall(r"\w+", query)
    if not words:
        raise ValueError("trace needs a query with at least one word")
    return " ".join('"' + w + '"' for w in words)


def _stale(db):
    ok_at, error, behind = db.execute("SELECT ok_at, error, behind FROM status").fetchone()
    if error:
        return f"index stale since {ok_at or 'never'}: {error}"
    if behind:
        return f"index behind by {behind} transcript files (last ok {ok_at})"
    if ok_at and datetime.fromisoformat(ok_at) < datetime.now(timezone.utc) - timedelta(days=1):   # a worker that stopped looks like "no hits" otherwise
        return f"index last updated {ok_at}"
    return ""


def search(state, query, limit=8):
    """The `memrove trace "<q>"` text: one `t:<id>|date|project|session|kind tool|snippet` line per hit, best match first; a stale index says so."""
    db = connect(state, read=True) if db_path(state).exists() else None
    if db is None:
        return "no trace index yet: memrove trace --sync builds it"
    from memrove_v3_chatsearch import snippet
    rows = db.execute("SELECT b.id, b.ts, b.project, b.sid, b.kind, b.tool, fts.text FROM fts JOIN blocks b ON b.id=fts.rowid WHERE fts MATCH ? "
                      "ORDER BY rank LIMIT ?", (_match(query), limit)).fetchall()
    stale = _stale(db)
    db.close()
    lines = [f"t:{i}|{(ts or '')[:16].replace('T', ' ')}|{proj or '-'}|{(sid or '')[:8]}|{kind}{' ' + tool if tool else ''}|{snippet(mask(text, state), query)}"
             for i, ts, proj, sid, kind, tool, text in rows]
    return "\n".join(([f"trace: {stale}"] if stale else []) + (lines or ["no trace block matches"]))


def pointer(state, query):
    """The one line `memrove search` may add, or "": counted hits of the trace lane (within POINTER_MS), or the stale notice when the index is behind."""
    if not query.strip() or not db_path(state).exists():
        return ""
    end = time.monotonic() + POINTER_MS / 1000   # the whole budget: the busy wait of the connect and the query share it
    db = None
    try:
        db = connect(state, read=True, patience=POINTER_MS / 1000)
        db.set_progress_handler(lambda: 1 if time.monotonic() > end else 0, 1000)
        n, s = db.execute("SELECT count(*), count(DISTINCT sid) FROM (SELECT b.sid FROM fts JOIN blocks b ON b.id=fts.rowid WHERE fts MATCH ? LIMIT 1001)", (_match(query),)).fetchone()
        stale = _stale(db)
    except (sqlite3.Error, ValueError):  # over budget (interrupted), index busy or damaged, or no query word: no line, never a failed search
        return ""
    finally:
        if db:
            db.close()
    q = " ".join(query.split())[:60].replace('"', "")
    if n:
        return f'trace: {"1000+" if n > 1000 else n} hits in {s} sessions{" (" + stale + ")" if stale else ""} -> memrove trace "{q}"'
    return f'trace: 0 hits, {stale} -> memrove trace "{q}"' if stale else ""


def open_block(state, bid):
    """One block in full: re-read from its transcript, redacted with today's rules. -> text."""
    db = connect(state, read=True) if db_path(state).exists() else None
    row = db.execute("SELECT uuid, part, sid, kind, tool, ts, project, path, off, withheld, (SELECT text FROM fts WHERE rowid=id) FROM blocks WHERE id=?", (bid,)).fetchone() if db else None
    if not row:  # a forgotten block has no row and no hidden-table entry that would let it be read back
        raise ValueError(f"no trace block t:{bid}")
    db.close()
    uuid, part, sid, kind, tool, ts, project, path, off, withheld, text = row
    head = f"t:{bid} {ts} {project or '-'} session {sid} {kind}{' ' + tool if tool else ''} {path}"
    if withheld:
        return head + "\n" + text
    excerpt = mask(text, state)
    if not Path(path).exists():
        return f"{head}\ntranscript file is gone (Claude Code deletes transcripts after its retention period); indexed excerpt:\n{excerpt}"
    r = _line_at(path, off, uuid)
    block = next((b for b in extract(r, is_sub(path)) if b["part"] == part), None) if r else None
    if not block:
        return f"{head}\ntranscript was rewritten and the block is not where it was; indexed excerpt:\n{excerpt}"
    return head + "\n" + mask(block["text"], state)


def _line_at(path, off, uuid):
    """The record with `uuid` at byte `off`, else found by a scan (a rewritten file moves offsets); None when absent."""
    with open(path, "rb") as f:
        f.seek(off)
        for raw in (f.readline(),):
            try:
                r = json.loads(raw)
                if isinstance(r, dict) and r.get("uuid") == uuid:
                    return r
            except ValueError:
                pass
        f.seek(0)
        for raw in f:
            if uuid.encode() in raw:
                try:
                    r = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(r, dict) and r.get("uuid") == uuid:
                    return r
    return None


def opted_in(state):
    """True once `memrove trace --sync` built the index (a forget alone makes the db but not the worker)."""
    if not db_path(state).exists():
        return False
    try:
        db = connect(state, read=True, patience=0.2)
        try:
            return db.execute("SELECT 1 FROM meta WHERE k='opted_in'").fetchone() is not None
        finally:
            db.close()
    except sqlite3.Error:
        return False


def spawn(state):
    """Detached, niced sync for the hook's background worker. Only where the index exists (opt-in: `memrove trace --sync` made it)."""
    import subprocess
    if not opted_in(state):
        return None
    with chatlog.lock(state, wait=False, path=dir_of(state) / "trace.lock") as got:
        if not got:   # a sync is running and walks the transcripts itself: no second process to find that out
            return None
    cmd = ["nice", "-n", "19", sys.executable, str(Path(__file__).resolve()), str(state), "20"]
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True, start_new_session=True)


if __name__ == "__main__":   # python memrove_v3_trace.py STATE [BUDGET_SECONDS]
    print(json.dumps(sync(sys.argv[1], budget=float(sys.argv[2]) if len(sys.argv) > 2 else None, create=False)))
