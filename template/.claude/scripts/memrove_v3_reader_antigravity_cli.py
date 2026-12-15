"""Reader: Antigravity CLI conversations (~/.gemini/antigravity-cli/conversations/<id>.db, read-only) and the text archive
conversations-text-*.jsonl.gz made from them ({conversation, mtime, steps[{idx, type, texts}]}).

Only conversations the owner had are chat; runs by programs (agents calling `agy` through xrun) are not memory. A conversation is
  program       its workspace folder is a temp dir, or ~/.cache/xrun/ledger.jsonl holds an agy call that started within 15 s of its
                first user step with a prompt of about the same size (DBs only: an archive has no step times);
  interactive   not program and the owner sent two or more user steps (a back-and-forth no program does);
  unclassified  anything else (one prompt, no evidence either way): kept out.
COUNTS holds the conversations per class (program_tmpdir, program_ledger, interactive, unclassified) of the last run; the importer adds it to its per-source stats.

Step payload (protobuf, no schema file): 1 type (14 user input, 15 planner response), 5.1 {seconds, nanos}, 19.3.1 user text
(19.2 raw, with the slash command), 19.12.12 workspace URI, 20.1 answer text (20.8 copy), 20.7 tool call."""
import bisect
import gzip
import json
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

import memrove_v3_chatlog as chatlog
from memrove_v3_reader_opencode import TMP
from memrove_v3_sessions import clean_turn

NAME = "antigravity-cli"
COUNTS = {}
USER, AGENT = 14, 15
TMP_URI = re.compile(r"file://(?:/private)?/(?:var/folders|tmp)/")
_LEDGER = {}


def _count(key):
    COUNTS[key] = COUNTS.get(key, 0) + 1


def _varint(b, i):
    n = s = 0
    while True:
        c = b[i]
        i += 1
        n |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return n, i


def _fields(b):
    """[(field, value)] of one protobuf message, value int or bytes; [] when b is not one."""
    i, out = 0, []
    try:
        while i < len(b):
            tag, i = _varint(b, i)
            w = tag & 7
            if w == 0:
                v, i = _varint(b, i)
            elif w == 2:
                n, i = _varint(b, i)
                v, i = bytes(b[i:i + n]), i + n
            elif w in (1, 5):
                n = 8 if w == 1 else 4
                v, i = bytes(b[i:i + n]), i + n
            else:
                return []
            out.append((tag >> 3, v))
    except IndexError:
        return []
    return out


def _get(b, *path):
    """First value at a field path, or None."""
    for f, v in _fields(b):
        if f == path[0]:
            if len(path) == 1:
                return v
            if isinstance(v, bytes) and (r := _get(v, *path[1:])) is not None:
                return r
    return None


def _str(v):
    return v.decode("utf-8", "replace").strip() if isinstance(v, bytes) else ""


def _ledger(home):
    """Sorted [(start epoch, prompt bytes)] of the agy calls xrun logged; [] when there is no ledger."""
    if home not in _LEDGER:
        rows = []
        p = home / ".cache/xrun/ledger.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines() if p.exists() else []:
            try:
                r = json.loads(line)
                if r["cli"] == "agy":
                    rows.append((datetime.fromisoformat(r["ts"]).timestamp() - r["seconds"], r["prompt_bytes"]))
            except (ValueError, KeyError, TypeError):   # a half-written or foreign row: no evidence, not an error
                continue
        _LEDGER[home] = sorted(rows)
    return _LEDGER[home]


def _is_program(home, start, size):
    rows = _ledger(home)
    i = bisect.bisect_left(rows, (start - 15, 0))
    return any(abs(b - size) <= 300 + size // 10 for t, b in rows[i:] if t <= start + 15)


def _class(users, temp, ledger):
    if temp or ledger:
        return "program_tmpdir" if temp else "program_ledger"
    return "interactive" if users >= 2 else "unclassified"


def files(home):
    COUNTS.clear()
    base = Path(home) / ".gemini/antigravity-cli"
    return sorted(base.glob("conversations/*.db")) + sorted(base.glob("conversations-text-*.jsonl.gz"))


def read(path):
    path = Path(path)
    try:
        return _read_archive(path) if path.suffix == ".gz" else _read_db(path)
    except (sqlite3.Error, OSError, EOFError, ValueError, TypeError) as e:   # one locked or broken file never stops the import: counted, skipped
        _count("unreadable")
        print(f"antigravity-cli: skipped {path.name}: {type(e).__name__}", file=sys.stderr)
        return []


def _read_db(path):
    home, cid = path.parents[3], path.stem
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    try:
        rows = db.execute("SELECT idx, step_type, step_payload FROM steps WHERE step_type IN (?, ?) ORDER BY idx", (USER, AGENT)).fetchall()
    finally:
        db.close()
    turns = []   # (idx, kind, ts, text, has_tool)
    folder, first_ts, first_size = None, None, 0
    for idx, typ, b in rows:
        sec = _get(b, 5, 1, 1)
        ts = chatlog._ts(sec + (_get(b, 5, 1, 2) or 0) / 1e9) if sec else None
        if typ == USER:
            text = clean_turn(_str(_get(b, 19, 3, 1)) or _str(_get(b, 19, 2)))
            if first_ts is None:
                folder = _str(_get(b, 19, 12, 12)) or None
                first_ts, first_size = ts, len((text or "").encode("utf-8"))
            if text and ts:
                turns.append((idx, "user", ts, text, False))
        elif (text := _str(_get(b, 20, 1)) or _str(_get(b, 20, 8))) and ts:
            turns.append((idx, "agent", ts, text, _get(b, 20, 7) is not None))
    n_users = sum(t[1] == "user" for t in turns)
    ledger = first_ts is not None and _is_program(home, first_ts.timestamp(), first_size)
    kind = _class(n_users, bool(folder and TMP_URI.match(folder)), ledger)
    _count(kind)
    if kind != "interactive":
        return []
    cwd = unquote(folder.removeprefix("file://")) if folder else None
    out = []
    for i, (idx, k, ts, text, tool) in enumerate(turns):
        # a tool-free agent text right before the next user turn (or the end) is the final answer; earlier ones are narration
        final = k == "user" or (not tool and (i + 1 == len(turns) or turns[i + 1][1] == "user"))
        out.append({"ts": ts, "kind": k, "text": text, "k": f"agy:{cid}:{idx}", "final": final, "session": cid, "cwd": cwd})
    return out


def _read_archive(path):
    # shortcut: the archive keeps raw strings per step, without times or step fields: the message time is the conversation's file mtime,
    # a text may carry one protobuf length byte in front, and the ledger rule is not applied. All 501 archived conversations are
    # temp-dir program runs, so no archived text has been read as chat yet; check a real interactive one before trusting this path.
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            steps = c["steps"]
            first = next((s for s in steps if s["type"] == USER), {"texts": []})   # the workspace URI lives in the first user step; a chat that mentions /tmp later stays chat
            kind = _class(sum(s["type"] == USER for s in steps), any(TMP_URI.match(t, k) for t in first["texts"] for k in range(3)), False)   # the 2026-11-22 archive keeps two protobuf bytes before the URI
            _count(kind)
            if kind != "interactive":
                continue
            ts = chatlog._ts(c["mtime"])
            turns = []
            for s in steps:
                if s["type"] in (USER, AGENT) and s["texts"]:
                    text = max(s["texts"], key=len).strip()
                    if s["type"] == USER:
                        text = clean_turn(text)
                    if text:
                        turns.append((s["idx"], "user" if s["type"] == USER else "agent", text))
            for i, (idx, k, text) in enumerate(turns):   # as in the DB path: only the agent text right before the next user turn (or the end) is final
                final = k == "user" or i + 1 == len(turns) or turns[i + 1][1] == "user"
                out.append({"ts": ts, "kind": k, "text": text, "k": f"agy:{c['conversation']}:{idx}", "final": final, "session": c["conversation"], "cwd": None})
    return out
