"""`memrove dashboard`: a local page to see what memrove holds and delete what the owner chooses.

Python stdlib server on 127.0.0.1 only; a random token per run, checked on every request (query `t` or header `X-Token`), and the Host header must be the loopback address (DNS rebinding).
Everything is inline: no CDN, font or script is fetched. Reads open the stores read-only. Every change goes through an existing engine, never new SQL:
  record tombstone / undo / erase   memrove_v3_delete.run (actor `owner-dashboard`, the owner is the one at the page; erase needs the typed word `erase`)
  chat session or messages          chatlog.hide (the hard forget's hiding) + Core._scrub_chat + Core._scan_derived, wrapped in a delete-audit row of mode `hide`
A whole chat source can be hidden or erased as one action (`all: true`); erase removes memrove's own copy only."""
import contextlib
import hmac
import http.server
import json
import re
import secrets
import sqlite3
import threading
import webbrowser
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import memrove_v3_chatlog as chatlog
import memrove_v3_backup as backup
import memrove_v3_delete as delete

ACTOR = "owner-dashboard"
CONFIRM = "erase"
FIELDS = ("kind", "project", "source_system", "status")
PAGE = 100
HITS = 300
DRILL = 3000   # hits listed for one count row (store, source, pattern)
SHOW = 4000   # characters of one message sent to the page

# ---- personal-data patterns -------------------------------------------------------------------------------------------------
# Tightened against false positives measured on the live copy: ssh logins, versions, placeholders, ids in URLs, option arguments.
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<![^\s(:])(?:\+\d[\d ().-]{7,}\d|0?\d{3}[ -]\d{3}[ -]\d{2}[ -]?\d{2})(?![\w])")
CARD = re.compile(r"(?<![\w/\\.=:-])(?:\d[ -]?){14,15}\d(?![\w/\\-]|[.,]\d)")
ID11 = re.compile(r"(?<![\d.])\d{11}(?![\d]|\.\d)")
PLACEHOLDER = ("example.com", "example.org", "example.net", "test.com", "company.com")
IIN16 = re.compile(r"4|5[1-5]|6011|65|2(?:2[2-9]\d|[3-6]\d\d|7[01]\d|720)")   # Visa, Mastercard (51-55, 2221-2720), Discover; Amex (34, 37) has 15 digits


def _luhn(digits):
    s = [int(c) for c in digits[::-1]]
    return (sum(s[0::2]) + sum(sum(divmod(2 * d, 10)) for d in s[1::2])) % 10 == 0


def _token(text, a, b):
    """The whitespace-delimited run around text[a:b]."""
    i, j = a, b
    while i > 0 and not text[i - 1].isspace():
        i -= 1
    while j < len(text) and not text[j].isspace():
        j += 1
    return text[i:j]


def _email(addr):
    dom = addr.rsplit("@", 1)[1].lower()
    tld = dom.rsplit(".", 1)[1]
    return tld.isalpha() and len(tld) >= 2 and not any(dom == p or dom.endswith("." + p) for p in PLACEHOLDER)   # not user@1.2.3.4 (ssh), not pkg@1.9.0 (a version)


def _card(text, a, b):
    d = re.sub(r"\D", "", text[a:b])
    ok = (len(d) == 15 and d[:2] in ("34", "37")) or (len(d) == 16 and IIN16.match(d))
    tok = _token(text, a, b)
    if not ok or not _luhn(d) or any(c in tok for c in "/\\=") or re.search(r"code\s*[=:]|mersis", text[max(0, a - 24):a], re.I):
        return False
    return True


def _tc(d):
    """Turkish national id: 11 digits, no leading 0, 10th = (7 x odd positions - even positions) mod 10, 11th = sum of the first ten mod 10."""
    n = [int(c) for c in d]
    return n[0] != 0 and n[9] == (7 * sum(n[0:9:2]) - sum(n[1:8:2])) % 10 and n[10] == sum(n[:10]) % 10


def find(text):
    """-> [(pattern, start, end)] of personal-data matches in `text`: email, phone (not an option argument), card (15-16 digits, Luhn, a real card prefix, not in a URL or path), id11 (Turkish id checksum)."""
    out = [("email", m.start(), m.end()) for m in EMAIL.finditer(text) if _email(m.group())]
    for m in PHONE.finditer(text):
        tok = _token(text, m.start(), m.end())
        if not tok.startswith("-") and not any(c in tok for c in "=/"):
            out.append(("phone", m.start(), m.end()))
    out += [("card", m.start(), m.end()) for m in CARD.finditer(text) if _card(text, m.start(), m.end())]
    out += [("id11", m.start(), m.end()) for m in ID11.finditer(text) if _tc(m.group())]
    return out


# ---- read side ------------------------------------------------------------------------------------------------------------

def _ro(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)


def _chat_db(state, store):
    d = chatlog.root(state)
    return d / ("imports.db" if store == "imports" else "search.db")


def _visible(db, state, store, table):
    """Temp table of hidden ids on a read-only connection, so a query can leave them out."""
    db.execute("CREATE TEMP TABLE h(id)")
    db.executemany("INSERT INTO h VALUES (?)", [(i,) for i in chatlog.hidden(state, "imports" if store == "imports" else "chat")])
    return f"{table}.id NOT IN (SELECT id FROM h)"


def records(state, q):
    where, args = [], []
    for f in FIELDS:
        if q.get(f):
            where.append(f"json_extract(payload,'$.{f}')=?")
            args.append(q[f])
    if q.get("q"):
        where.append("(instr(lower(coalesce(json_extract(payload,'$.text'),'')||' '||coalesce(json_extract(payload,'$.why'),'')||' '||id), ?)>0)")
        args.append(q["q"].lower())
    w = " AND ".join(where) or "1"
    off = int(q.get("offset") or 0)
    with contextlib.closing(_ro(Path(state) / "memory.sqlite3")) as db:
        total = db.execute(f"SELECT count(*) FROM records WHERE {w}", args).fetchone()[0]
        rows = db.execute(f"SELECT id, payload FROM records WHERE {w} ORDER BY json_extract(payload,'$.recorded_at') DESC LIMIT {PAGE} OFFSET {off}", args).fetchall()
        facets = {f: dict(db.execute(f"SELECT json_extract(payload,'$.{f}'), count(*) FROM records GROUP BY 1 ORDER BY 2 DESC")) for f in FIELDS}
    out = []
    for i, p in rows:
        r = json.loads(p)
        out.append({"id": i, "kind": r.get("kind"), "project": r.get("project"), "source_system": r.get("source_system"), "status": r.get("status"),
                    "when": r.get("recorded_at") or r.get("first_seen"), "text": (r.get("text") or "")[:240]})
    return {"total": total, "offset": off, "rows": out, "facets": facets}


def record(state, rid):
    with contextlib.closing(_ro(Path(state) / "memory.sqlite3")) as db:
        row = db.execute("SELECT id, payload FROM records WHERE id=?", (rid,)).fetchone()
        if not row:
            raise ValueError("no such record")
        links = db.execute("SELECT src, dst, rel, ts FROM links WHERE src=? OR dst=? ORDER BY ts DESC LIMIT 50", (rid, rid)).fetchall()
        edges = db.execute("SELECT src, dst, type, status, why FROM graph_edges WHERE src=? OR dst=? LIMIT 50", (rid, rid)).fetchall()
    p = json.loads(row[1])
    return {"id": rid, "payload": p, "links": [dict(zip(("src", "dst", "rel", "ts"), r)) for r in links],
            "edges": [dict(zip(("src", "dst", "type", "status", "why"), r)) for r in edges], "audit": [x for x in delete.rows(state) if rid in x.get("ids", ())]}


GRAPH_LIMIT = 3000


def graph(state, q=None):
    """Live record nodes, concept hubs and open typed edges for the graph view; `near` only with q['near']=='1', model `relates` left out with q['relates']=='0', isolated records only with q['isolated']=='1'. Filters: project, kind, limit."""
    q = q or {}
    try:
        limit = int(q.get("limit") or GRAPH_LIMIT)
    except (TypeError, ValueError):
        raise ValueError("limit must be a positive integer")
    if limit < 0:
        raise ValueError("limit must be a positive integer")
    near, relates, isolated = q.get("near") == "1", q.get("relates") != "0", q.get("isolated") == "1"
    project, kind = q.get("project") or "", q.get("kind") or ""
    with contextlib.closing(_ro(Path(state) / "memory.sqlite3")) as db:
        rows = db.execute("SELECT id, payload FROM records").fetchall()
        cols = {r[1] for r in db.execute("PRAGMA table_info(graph_edges)")}
        if "valid_to" in cols:
            origin = "origin" if "origin" in cols else "''"
            sql = f"SELECT src, dst, type, {origin} FROM graph_edges WHERE valid_to IS NULL"
            if not near:
                sql += " AND type!='near'"
            if not relates:
                sql += " AND type!='relates'"
            er = db.execute(sql).fetchall()
        else:
            er = []
    live = []
    for i, p in rows:
        r = json.loads(p)
        if r.get("status") == "deleted_by_user" or r.get("valid_to"):
            continue
        live.append((i, r))
    live_ids = {i for i, _ in live}
    is_concept = lambda x: isinstance(x, str) and x.startswith("concept:")
    degree = {}
    for s, d, t, o in er:
        if s in live_ids and (d in live_ids or (t == "part_of" and is_concept(d))):
            degree[s] = degree.get(s, 0) + 1
            degree[d] = degree.get(d, 0) + 1
    projects = sorted({r.get("project") for _, r in live if r.get("project")})
    kinds = sorted({r.get("kind") for _, r in live if r.get("kind")})
    picked = [(i, r) for i, r in live if (not project or r.get("project") == project) and (not kind or r.get("kind") == kind)]
    picked.sort(key=lambda ir: (-degree.get(ir[0], 0), ir[0]))
    picked = picked[:limit]
    rec_ids = {i for i, _ in picked}
    concepts = {d for s, d, t, o in er if t == "part_of" and is_concept(d) and s in rec_ids}
    allowed = rec_ids | concepts
    cand = [(s, d, t, o or "") for s, d, t, o in er if s in allowed and d in allowed]
    if not isolated:
        linked = {x for s, d, t, o in cand for x in (s, d) if x in rec_ids}
        rec_ids = linked
        concepts = {d for s, d, t, o in cand if t == "part_of" and d in concepts and s in rec_ids}
        allowed = rec_ids | concepts
        cand = [(s, d, t, o) for s, d, t, o in cand if s in allowed and d in allowed]
    deg = {}
    for s, d, t, o in cand:
        deg[s] = deg.get(s, 0) + 1
        deg[d] = deg.get(d, 0) + 1
    nodes = []
    for i, r in picked:
        if i not in rec_ids:
            continue
        label = " ".join(str(r.get("text") or r.get("why") or i).split())[:70]
        nodes.append({"id": i, "kind": r.get("kind") or "", "label": label, "project": r.get("project") or "",
                      "source_system": r.get("source_system") or "", "status": r.get("status") or "", "degree": deg.get(i, 0)})
    for c in sorted(concepts):
        nodes.append({"id": c, "kind": "concept", "label": c[len("concept:"):].replace("-", " "), "project": "",
                      "source_system": "", "status": "concept", "degree": deg.get(c, 0)})
    edges = [{"src": s, "dst": d, "type": t, "origin": o} for s, d, t, o in cand]
    return {"nodes": nodes, "edges": edges, "projects": projects, "kinds": kinds, "total": len(live), "limited": len(picked) < len(live)}


def chat_sources(state):
    out = []
    for store, table, cols in (("imports", "x", "src"), ("chatlog", "m", "src")):
        path = _chat_db(state, store)
        if not path.exists():
            continue
        with contextlib.closing(_ro(path)) as db:
            ok = _visible(db, state, store, table)
            for src, n, s in db.execute(f"SELECT {cols}, count(*), count(DISTINCT session) FROM {table} WHERE {ok} GROUP BY 1 ORDER BY 2 DESC"):
                out.append({"store": store, "src": src, "messages": n, "sessions": s})
    return out


def chat_sessions(state, store, src):
    table = "x" if store == "imports" else "m"
    with contextlib.closing(_ro(_chat_db(state, store))) as db:
        ok = _visible(db, state, store, table)
        rows = db.execute(f"SELECT session, min(date), max(date), count(*), (SELECT substr(t.text,1,100) FROM {table} t WHERE t.src IS {table}.src AND t.session IS {table}.session "
                          f"AND t.id NOT IN (SELECT id FROM h) AND t.kind='user' ORDER BY t.date LIMIT 1) FROM {table} WHERE src IS ? AND {ok} GROUP BY session ORDER BY max(date) DESC LIMIT 1000", (src,)).fetchall()
    return [{"session": s, "first": a, "last": b, "n": n, "title": t} for s, a, b, n, t in rows]


def chat_session(state, store, src, session):
    table = "x" if store == "imports" else "m"
    with contextlib.closing(_ro(_chat_db(state, store))) as db:
        ok = _visible(db, state, store, table)
        rows = db.execute(f"SELECT id, date, kind, text FROM {table} WHERE src IS ? AND session IS ? AND {ok} ORDER BY date, rowid LIMIT 2000", (src, session)).fetchall()
    return [{"id": i, "date": d, "kind": k, "text": (t or "")[:SHOW]} for i, d, k, t in rows]


def pii(state, q=None):
    """Counts of messages and records that match a personal-data pattern, by store and source; `hits` (capped) filtered by store/source/pattern in `q`."""
    q, counts, hits = q or {}, {}, []

    def see(store, source, ident, session, text, extra):
        found = find(text or "")
        for pat in {f[0] for f in found}:
            key = (store, source, pat)
            counts[key] = counts.get(key, 0) + 1
        for pat, a, b in {f[0]: f for f in reversed(found)}.values():   # the first match of each pattern in this text
            if len(hits) < (DRILL if all(q.get(k) for k in ("store", "source", "pattern")) else HITS) and all(not q.get(k) or q[k] == v for k, v in (("store", store), ("source", source), ("pattern", pat))):
                hits.append({"store": store, "source": source, "id": ident, "session": session, "pattern": pat, **extra,
                             "pre": text[max(0, a - 60):a], "match": text[a:b], "post": text[b:b + 60]})
    with contextlib.closing(_ro(Path(state) / "memory.sqlite3")) as db:
        for i, p in db.execute("SELECT id, payload FROM records"):
            r = json.loads(p)
            see("records", r.get("source_system"), i, None, f"{r.get('text') or ''} {r.get('why') or ''}", {"status": r.get("status")})
    for store, table in (("imports", "x"), ("chatlog", "m")):
        path = _chat_db(state, store)
        if not path.exists():
            continue
        with contextlib.closing(_ro(path)) as db:
            ok = _visible(db, state, store, table)
            for i, src, ses, kind, t in db.execute(f"SELECT id, src, session, kind, text FROM {table} WHERE {ok}"):
                see(store, src, i, ses, t, {"kind": kind})
    return {"counts": [{"store": s, "source": src, "pattern": p, "n": n} for (s, src, p), n in sorted(counts.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][2]))], "hits": hits}


def audit(state):
    return delete.rows(state)[-100:][::-1]


# ---- write side: every change through an existing engine -----------------------------------------------------------------------

def act_record(core, state, body):
    mode, rid = body.get("mode"), body.get("id")
    if mode not in ("tombstone", "undo", "hard") or not rid:
        raise ValueError("mode is tombstone, undo or hard, with a record id")
    if mode == "hard" and body.get("confirm") != CONFIRM:
        raise ValueError(f'erasing for good needs the typed confirmation "{CONFIRM}"')
    a = SimpleNamespace(id=rid, why=body.get("why") or "deleted from the dashboard", hard=mode == "hard", dry=False, undo=mode == "undo", project=None, session=None)
    return delete.run(core, state, a, ACTOR, True)


def act_chat(core, state, body, home=None, actor=ACTOR, _bulk=None):
    """mode hide (default): hide a chat session, messages or a whole source from every reader and scrub the derived copies; the rows stay on disk.
    mode erase: the same, then the rows leave memrove's own copy: imports.db rows and FTS (imports.erase), or the text of the chat-log day-file lines (chatlog.erase) plus the trace lane of the
    session. The transcripts under ~/.claude and ~/.codex are never touched. `all: true` takes the whole source (no `session`). A re-import skips an erased import (hidden.json mark)."""
    store, src, session, ids, mode = body.get("store"), body.get("src"), body.get("session"), body.get("ids"), body.get("mode") or "hide"
    if body.get("confirm") != CONFIRM:
        raise ValueError(f'this needs the typed confirmation "{CONFIRM}"')
    whole = body.get("all") is True
    if store not in ("imports", "chatlog") or mode not in ("hide", "erase") or not (whole or "session" in body) or not src:
        raise ValueError("store (imports|chatlog), src, session (or all: true) and mode (hide|erase) are needed")
    if ids is not None and not ids:
        raise ValueError("ids is empty: a whole session is the session with no ids key")   # never read as "all"
    want = None if ids is None else {str(i) for i in ids}
    d = chatlog.root(core.state)
    texts, sids, of = [], set(), {"store": store, "src": src, "session": None if whole else session}
    resumed = False
    if store == "imports":
        with contextlib.closing(sqlite3.connect(d / "imports.db", timeout=30)) as db:
            got = [(i, t) for i, t in db.execute("SELECT id, text FROM x WHERE src IS ?" + ("" if whole else " AND session IS ?"), (src,) if whole else (src, session)) if want is None or i in want]
        chat, imp, texts = [], [i for i, _ in got], [t for _, t in got]
        if not imp and mode == "erase" and (want and want <= chatlog.hidden(state, "imports") or _unfinished(state, mode, of, [])):   # the rows are gone, a run stopped after its DELETE: finish it
            imp, resumed = sorted(want or []), True
    else:
        found = [(r["i"], r["text"], r.get("sid")) for f in chatlog._files(d) for r in chatlog._read_all(f)
                 if r.get("src") == src and (whole or r.get("sid") == session) and (want is None or str(r["i"]) in want)]
        chat, imp, texts, sids = [i for i, _, _ in found], [], [t for _, t, _ in found], {x for _, _, x in found if x}
    if not (chat or imp or resumed):
        raise ValueError("no such messages")
    why = " ".join((body.get("why") or "deleted from the dashboard").split())
    if resumed or delete._shares_span(texts, why):   # the audit row must not keep the text it records the erasure of (as the record path)
        why = "[withheld: quotes the erased text, or the erase resumed]"
    row_ids = [f"{store}:{i}" for i in (chat or imp)] if want is not None else []
    op = delete._begin(state, {"mode": mode, "actor": actor, "ids": row_ids, "why": why, "owner": True, "of": of, "count": len(chat or imp)})
    owed = [f"{store}:{i}" for i in (chat or imp)] or [f"{store}:{src}:{session}"]

    def go():
        if mode == "erase":
            backup.owe(state, owed)   # first, as Core.forget does: a crash below still owes the rotation, so older backups lose the text
        try:
            return steps()
        finally:
            if mode == "erase":
                backup.owe(state, owed)   # and after, so a snapshot taken meanwhile is rotated too

    def steps():
        chatlog.hide(state, chat, imp)
        out = {"mode": mode, "hidden": len(chat or imp), "store": store}
        if chat:
            needles = [] if mode == "erase" else [" ".join(t.split()).casefold() for t in texts if len(" ".join(t.split())) >= 8]   # an erase goes by session (below): thousands of needles are slow
            out["scrub"] = core._scrub_chat(chat, needles)
            if _bulk is None:
                out["derived"] = core._scan_derived()
        if mode == "hide":
            out["note"] = "hidden from every reader and derived copies scrubbed; the raw rows stay on disk"
            return out
        if chat:
            import memrove_v3_trace as trace
            if want is None:   # a whole session or source: the trace lane forgets those sessions
                for sid in sorted(sids):
                    try:
                        trace.forget_session(state, sid, home)
                    except sqlite3.OperationalError:   # retryable: the next trace sync applies it
                        trace.queue_forget(state, {"session": sid})
            else:   # chosen messages: only their text leaves the trace lane, not the rest of their session (diff-review-35)
                folded = [" ".join(t.split()) for t in texts if len(" ".join(t.split())) >= 8]
                if folded:
                    if _bulk is not None:
                        _bulk["folded"].extend(folded)
                    else:
                        try:
                            trace.hide_text(state, folded)
                        except sqlite3.OperationalError:
                            trace.queue_forget(state, {"needles": folded})
            if _bulk is not None:
                _bulk["chat_ids"].extend(chat)
                out["erased"] = len(chat)
            else:
                out["erased"] = chatlog.erase(state, chat)
            out["note"] = "erased from memrove's copy (the log's day files); the transcript files under ~/.claude and ~/.codex are not touched"
        else:
            import memrove_v3_imports as imports
            out["erased"] = imports.erase(state, imp)
            out["note"] = "erased from imports.db and its search index; a re-import skips them (the export file itself is not touched)"
        return out
    res = delete._do(state, op, go)
    for x in _unfinished(state, mode, of, row_ids, op):   # an earlier run of this erase that stopped: finished by this one
        delete._end(state, x["op"], "done", by=op)
    return res


def _unfinished(state, mode, of, row_ids, skip=None):
    """The earlier pending or interrupted audit rows of the same hide/erase (same store, source, session and message ids)."""
    return [x for x in delete.rows(state) if x["mode"] == mode and x.get("of") == of and x["state"] in ("pending", "interrupted") and x["op"] != skip
            and sorted(x.get("ids") or []) == sorted(row_ids)]


def erase_messages(core, state, refs, mode, actor, why, home=None, dry=False):
    """The page's message erase by id, for the command line: `memrove delete --chat-message <ref>... --hard --user --quote ...`. A ref is `imports:<id>`, `chatlog:<n>` or a bare id (digits = chat log, else imports).
    Looks up each message's source and session, then runs act_chat (the same code as the page) per session. mode erase | hide; dry lists what would go. -> {groups, ...}."""
    d, want = chatlog.root(core.state), {"imports": set(), "chatlog": set()}
    for r in refs:
        store, _, i = r.partition(":") if r.partition(":")[0] in want else ("chatlog" if r.isdigit() else "imports", "", r)
        want[store].add(i)
    groups, missing = {}, {(s, i) for s, ids in want.items() for i in ids}
    if want["imports"]:
        with contextlib.closing(_ro(d / "imports.db")) as db:
            for i, src, ses in db.execute(f"SELECT id, src, session FROM x WHERE id IN ({','.join('?' * len(want['imports']))})", sorted(want["imports"])):
                groups.setdefault(("imports", src, ses), []).append(i)
                missing.discard(("imports", i))
    if want["chatlog"]:
        for f in chatlog._files(d):
            for r in chatlog._read_all(f):
                if str(r["i"]) in want["chatlog"]:
                    groups.setdefault(("chatlog", r.get("src"), r.get("sid")), []).append(str(r["i"]))
                    missing.discard(("chatlog", str(r["i"])))
    if missing:
        raise ValueError(f"no such message: {', '.join(sorted(f'{s}:{i}' for s, i in missing))}")
    listed = [{"store": s, "src": src, "session": ses, "n": len(ids)} for (s, src, ses), ids in groups.items()]
    if dry:
        return {"dry": True, "mode": mode, "groups": listed}
    return {"mode": mode, "groups": listed, "results": [act_chat(core, state, {"store": s, "src": src, "session": ses, "ids": ids, "mode": mode, "why": why, "confirm": CONFIRM}, home, actor) for (s, src, ses), ids in groups.items()]}


def act_bulk(core, state, body, home=None):
    """The personal-data page's select-all: items [{store, source, id, session}], action delete (tombstone a record, hide a message) or erase (hard erase a record, erase a message)."""
    items, action = body.get("items") or [], body.get("action")
    if action not in ("delete", "erase") or not items:
        raise ValueError("items and action (delete|erase) are needed")
    if body.get("confirm") != CONFIRM:
        raise ValueError(f'this needs the typed confirmation "{CONFIRM}"')
    done, errors, groups = {"records": 0, "messages": 0}, [], {}
    for it in items:
        if it.get("store") == "records":
            try:
                act_record(core, state, {"id": it["id"], "mode": "hard" if action == "erase" else "tombstone", "why": body.get("why"), "confirm": CONFIRM})
                done["records"] += 1
            except ValueError as exc:
                errors.append(f"{it['id']}: {exc}")
        else:
            groups.setdefault((it.get("store"), it.get("source"), it.get("session")), []).append(it["id"])
    bulk_ctx = {"folded": [], "chat_ids": []}
    for (store, src, ses), ids in groups.items():
        try:
            r = act_chat(core, state, {"store": store, "src": src, "session": ses, "ids": ids, "mode": "erase" if action == "erase" else "hide", "why": body.get("why"), "confirm": CONFIRM}, home, _bulk=bulk_ctx)
            done["messages"] += r["hidden"]
        except ValueError as exc:
            errors.append(f"{store}/{src}/{ses}: {exc}")
    if bulk_ctx["chat_ids"]:
        core._scan_derived()
        if bulk_ctx["folded"]:
            import memrove_v3_trace as trace
            try:
                trace.hide_text(state, bulk_ctx["folded"])
            except sqlite3.OperationalError:
                trace.queue_forget(state, {"needles": bulk_ctx["folded"]})
        if action == "erase":
            chatlog.erase(state, bulk_ctx["chat_ids"])
    return {**done, "errors": errors}


def grab_list(core, q):
    """Grab inbox cards from the vault: filter by q (substring on title/url/body/id) and group."""
    import memrove_v3_grab as grab
    want_q = (q.get("q") or "").strip().casefold()
    want_g = (q.get("group") or "").strip()
    all_cards = grab.cards(core.vault_root)
    groups = {}
    out = []
    for c in all_cards:
        m = c["meta"]
        gs = m.get("groups") or []
        if isinstance(gs, str):
            gs = [gs] if gs else []
        for g in gs:
            groups[g] = groups.get(g, 0) + 1
        if want_g and want_g not in gs:
            continue
        title = str(m.get("title") or c["id"])
        url = str(m.get("url") or "")
        body = c["body"] or ""
        if want_q and want_q not in f"{c['id']} {title} {url} {body}".casefold():
            continue
        out.append({"id": c["id"], "title": title, "kind": str(m.get("kind") or "note"), "url": url,
                    "captured": str(m.get("captured") or m.get("created") or ""), "status": str(m.get("status") or ""),
                    "groups": gs, "body": body})
    out.sort(key=lambda x: (x["captured"], x["id"]), reverse=True)
    return {"total": len(out), "all_total": len(all_cards), "groups": dict(sorted(groups.items(), key=lambda kv: (-kv[1], kv[0]))), "cards": out[:300]}


def act_grab_delete(core, state, body):
    """Delete one or more grab inbox cards (.md files) after typed confirmation."""
    import memrove_v3_grab as grab
    if body.get("confirm") != CONFIRM:
        raise ValueError(f'this needs the typed confirmation "{CONFIRM}"')
    ids = body.get("ids") or ([body["id"]] if body.get("id") else [])
    if not ids:
        raise ValueError("id or ids required")
    deleted, errors = 0, []
    for cid in ids:
        try:
            card = grab.find_card(core.vault_root, cid)
            card["path"].unlink()
            deleted += 1
        except (ValueError, OSError) as exc:
            errors.append(f"{cid}: {exc}")
    return {"deleted": deleted, "errors": errors}


# ---- server ---------------------------------------------------------------------------------------------------------------------

class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "memrove-dashboard"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        for k, v in (("Content-Type", ctype + "; charset=utf-8"), ("Content-Length", str(len(data))), ("Cache-Control", "no-store"), ("Referrer-Policy", "no-referrer"), ("X-Content-Type-Options", "nosniff"),
                     ("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _auth(self, query):
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        tok = (query.get("t") or [self.headers.get("X-Token") or ""])[0]
        if host not in ("127.0.0.1", "localhost") or not hmac.compare_digest(tok.encode(), self.server.token.encode()):
            self._send(403, '{"error":"forbidden"}')
            return False
        return True

    def _route(self, post):
        u = urlparse(self.path)
        query = parse_qs(u.query)
        if not self._auth(query):
            return
        q = {k: v[0] for k, v in query.items()}
        st, ctx = self.server.state, self.server
        try:
            if u.path == "/" and not post:
                return self._send(200, PAGE_HTML, "text/html")
            if post:
                if "json" not in (self.headers.get("Content-Type") or ""):
                    raise ValueError("JSON body expected")
                body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 1 << 20)) or b"{}")
                fn = {"/api/record/delete": act_record, "/api/chat/delete": lambda *a: act_chat(*a, ctx.home), "/api/bulk": lambda *a: act_bulk(*a, ctx.home), "/api/grab/delete": act_grab_delete}.get(u.path)
                if not fn:
                    return self._send(404, '{"error":"not found"}')
                with ctx.lock:   # one change at a time: the engines take their own locks, this keeps two clicks from interleaving
                    return self._send(200, json.dumps(fn(ctx.core(), st, body), ensure_ascii=False, default=str))
            fn = {"/api/records": lambda: records(st, q), "/api/record": lambda: record(st, q.get("id", "")), "/api/graph": lambda: graph(st, q), "/api/chat/sources": lambda: chat_sources(st),
                  "/api/chat/sessions": lambda: chat_sessions(st, q.get("store"), q.get("src")), "/api/chat/session": lambda: chat_session(st, q.get("store"), q.get("src"), q.get("session")),
                  "/api/pii": lambda: pii(st, q), "/api/audit": lambda: audit(st), "/api/grab": lambda: grab_list(ctx.core(), q)}.get(u.path)
            if not fn:
                return self._send(404, '{"error":"not found"}')
            self._send(200, json.dumps(fn(), ensure_ascii=False, default=str))
        except PermissionError as exc:
            self._send(403, json.dumps({"error": "PermissionError", "message": str(exc)}))
        except (ValueError, KeyError, TypeError) as exc:
            self._send(400, json.dumps({"error": type(exc).__name__, "message": str(exc)}))
        except (sqlite3.OperationalError, OSError) as exc:   # locked or missing store, a busy chat log: retryable
            self._send(503, json.dumps({"error": "OperationalError", "message": str(exc)}))
        except Exception as exc:
            self._send(500, json.dumps({"error": type(exc).__name__, "message": str(exc)}))

    def do_GET(self):
        self._route(False)

    def do_POST(self):
        self._route(True)


def make_server(state, core_factory, port=0, home=None):
    """-> a server bound to 127.0.0.1 only, with `.token` (random per run), `.state`, `.core` and `.lock`."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.token, srv.state, srv.core, srv.lock, srv.home = secrets.token_urlsafe(16), Path(state), core_factory, threading.Lock(), home   # home: where trace.forget_session reads transcripts (None = the real home)
    return srv


def serve(state, core_factory, port=0, open_browser=True):
    srv = make_server(state, core_factory, port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/?t={srv.token}"
    print(f"memrove dashboard: {url}\nCtrl-C stops it.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


PAGE_HTML = r"""<!doctype html><html lang="en"><meta charset="utf-8"><title>memrove dashboard</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f7f8fa;--fg:#14171f;--mut:#646a76;--line:#e2e5ec;--acc:#2563eb;--bad:#c83e37;--bad-bg:#fef2f2;--card:#ffffff;--hover:#f1f3f7;--sel:#eaf1fc}
@media(prefers-color-scheme:dark){:root{--bg:#111214;--fg:#eceef2;--mut:#8b919d;--line:#262930;--acc:#5b9bd5;--bad:#e0736d;--bad-bg:#2a1919;--card:#17191c;--hover:#1f2227;--sel:#1a2433}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.5 -apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}
header{display:flex;gap:8px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg);z-index:10}
header b{margin-right:10px;font-size:14px;letter-spacing:-0.02em;font-weight:650}
#tabs{display:flex;gap:2px;flex-wrap:wrap}
header button{border:1px solid transparent;background:transparent;color:var(--mut);padding:5px 11px;font:inherit;font-weight:500;cursor:pointer;border-radius:6px;transition:all 0.15s cubic-bezier(0.16,1,0.3,1)}
header button:hover{color:var(--fg);background:var(--hover)}
header button.on{background:var(--card);color:var(--fg);border-color:var(--line);box-shadow:0 1px 2px rgba(0,0,0,0.08)}
header button:active{transform:translateY(1px) scale(0.98)}
#msg{font-size:12px;padding:3px 8px;border-radius:5px;max-width:42vw;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
main{padding:14px 16px;display:grid;grid-template-columns:minmax(320px,2fr) 3fr;gap:14px;align-items:start}
main.one{grid-template-columns:1fr}
main.three{grid-template-columns:minmax(220px,1fr) minmax(270px,1.3fr) minmax(340px,2.4fr)}
@media(max-width:860px){main,main.three,main.graph{grid-template-columns:1fr}}
.pane{max-height:calc(100vh - 76px);overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;min-width:0}
input:not([type=checkbox]),select,textarea{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:5px 9px;min-height:30px;outline:none;transition:border-color 0.15s ease}
input:not([type=checkbox]):focus,select:focus,textarea:focus{border-color:var(--acc)}
input[type=checkbox]{accent-color:var(--acc);cursor:pointer;vertical-align:middle;margin:0 4px 0 0}
button.b{font:inherit;font-size:12px;font-weight:500;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:5px 10px;min-height:28px;cursor:pointer;display:inline-flex;align-items:center;gap:5px;transition:all 0.15s cubic-bezier(0.16,1,0.3,1);white-space:nowrap}
button.b:hover:not(:disabled){border-color:var(--acc);background:var(--hover)}
button.b:active:not(:disabled){transform:translateY(1px) scale(0.98)}
button.b:disabled{opacity:0.4;cursor:not-allowed}
button.del{color:var(--bad);border-color:color-mix(in srgb,var(--bad) 35%,var(--line))}
button.del:hover:not(:disabled){border-color:var(--bad);background:var(--bad-bg)}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
.bar input:not([type=checkbox]){flex:1;min-width:150px}
.row{padding:8px 8px;border-bottom:1px solid var(--line);cursor:pointer;border-radius:5px;transition:background 0.12s ease}
.row:hover{background:var(--hover)}
.row.sel{background:var(--sel)}
.row small,.mut{color:var(--mut);font-variant-numeric:tabular-nums}
.tag{display:inline-block;border:1px solid var(--line);border-radius:4px;padding:1px 6px;margin-right:4px;font-size:11px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--mut);background:var(--bg)}
.tag.bad{color:var(--bad);border-color:color-mix(in srgb,var(--bad) 45%,var(--line));background:var(--bad-bg)}
pre{white-space:pre-wrap;word-break:break-word;margin:8px 0;font:12.5px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--fg)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:left;padding:6px 10px 6px 4px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--mut);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:0.03em}
.msg{border-bottom:1px solid var(--line);padding:10px 0}.msg b{font-size:11px;color:var(--acc);text-transform:uppercase;letter-spacing:0.04em}
mark{background:#e5c07b55;color:inherit;border-radius:2px;padding:0 2px}
.note{background:var(--bg);border:1px solid var(--line);padding:8px 10px;border-radius:6px;margin:8px 0 10px;color:var(--mut);font-size:12px;line-height:1.5}
.err{color:var(--bad);background:var(--bad-bg)}
.empty{padding:28px 12px;text-align:center;color:var(--mut);font-size:12.5px}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
dialog{background:var(--card);color:var(--fg);border:1px solid var(--bad);border-radius:10px;max-width:440px;padding:16px 18px;box-shadow:0 16px 40px rgba(0,0,0,0.35)}
dialog::backdrop{background:rgba(0,0,0,0.55);backdrop-filter:blur(2px)}
dialog p{margin:0 0 12px}dialog input{width:100%;margin-bottom:12px}
main.graph{grid-template-columns:minmax(0,1fr) minmax(300px,400px)}
.graphbar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:10px;font-size:12px}
canvas.gc{display:block;width:100%;height:calc(100vh - 196px);min-height:360px;background:#141619;border:1px solid var(--line);border-radius:8px;cursor:grab}
.legend{display:flex;gap:10px;flex-wrap:wrap;margin-top:8px;font-size:11px;color:var(--mut)}
.legend i{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:4px}
</style>
<header><b>memrove</b><span id="tabs"></span><span style="flex:1"></span><span class="mut" id="msg"></span></header>
<main id="m"></main>
<dialog id="dlg"><form method="dialog"><p id="dq"></p><input id="di" autocomplete="off" placeholder="type: erase"><p><button class="b del" id="dok" value="ok">Confirm</button> <button class="b" value="no">Cancel</button></p></form></dialog>
<script>
const T=new URLSearchParams(location.search).get('t');
for(const f of['append','replaceChildren']){const o=Element.prototype[f];Element.prototype[f]=function(...c){return o.apply(this,c.flat(9).filter(x=>x!=null&&x!==false).map(x=>x.nodeType?x:String(x)))}}   // arrays and false/null allowed
const h=(tag,a,...c)=>{const e=document.createElement(tag);for(const k in a||{}){const v=a[k];if(v===false||v==null)continue;if(k.startsWith('on'))e.addEventListener(k.slice(2),v);else if(k==='class')e.className=v;else e.setAttribute(k,v)}for(const x of c.flat(9))if(x!=null&&x!==false)e.append(x.nodeType?x:String(x));return e};
async function api(p,params,body){const u=new URL(p,location.origin);u.searchParams.set('t',T);for(const k in params||{})if(params[k]!=null&&params[k]!=='')u.searchParams.set(k,params[k]);
 const r=await fetch(u,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});const j=await r.json();if(!r.ok)throw new Error(j.message||j.error||r.status);return j}
const say=(t,bad)=>{const e=document.getElementById('msg');e.textContent=t;e.className=bad?'err':'mut'};
const typed=q=>new Promise(res=>{const d=document.getElementById('dlg'),i=document.getElementById('di');document.getElementById('dq').textContent=q;i.value='';d.returnValue='';d.onclose=()=>res(d.returnValue!=='no'&&i.value.trim()==='erase'?'erase':null);d.showModal();i.focus()});
const M=document.getElementById('m');const TABS=['Records','Chats','Grab','Personal data','Audit','Graph'];let tab=0;
function tabs(){const t=document.getElementById('tabs');t.replaceChildren(...TABS.map((n,i)=>h('button',{class:i===tab?'on':'',onclick:()=>{tab=i;show()}},n)))}
function show(){stopGraph();tabs();M.className=tab===3||tab===4?'one':tab===1?'three':tab===5?'graph':'';M.replaceChildren();[viewRecords,viewChats,viewGrab,viewPii,viewAudit,viewGraph][tab]().catch(e=>say(e.message,1))}
const when=s=>(s||'').slice(0,16).replace('T',' ');
// ---- records
const F={q:'',kind:'',project:'',source_system:'',status:'',offset:0};
async function viewRecords(){const left=h('div',{class:'pane'}),right=h('div',{class:'pane'},h('span',{class:'mut'},'Open a record.'));M.append(left,right);
 const d=await api('/api/records',F);
 const sel=f=>h('select',{onchange:e=>{F[f]=e.target.value;F.offset=0;show()}},h('option',{value:''},f),Object.entries(d.facets[f]).map(([k,n])=>h('option',{value:k,selected:F[f]===k},`${k} (${n})`)));
 left.append(h('div',{class:'bar'},h('input',{value:F.q,placeholder:'search text, why, id',onkeydown:e=>{if(e.key==='Enter'){F.q=e.target.value;F.offset=0;show()}}}),sel('kind'),sel('project'),sel('source_system'),sel('status')),
  h('div',{class:'mut'},`${d.total} records`),d.rows.map(r=>h('div',{class:'row',onclick:ev=>{document.querySelectorAll('.row.sel').forEach(x=>x.classList.remove('sel'));ev.currentTarget.classList.add('sel');openRecord(r.id,right)}},
   h('span',{class:'tag'},r.kind),r.status!=='active'&&h('span',{class:'tag bad'},r.status),h('span',{class:'tag'},r.source_system),h('small',null,when(r.when),' ',r.project||''),h('div',null,r.text))),
  h('div',{class:'bar'},d.offset>0&&h('button',{class:'b',onclick:()=>{F.offset=Math.max(0,F.offset-100);show()}},'prev'),d.offset+100<d.total&&h('button',{class:'b',onclick:()=>{F.offset+=100;show()}},'next')))}
async function openRecord(id,box){const d=await api('/api/record',{id}),p=d.payload,gone=p.status==='deleted_by_user',why=h('input',{value:'',placeholder:'reason (kept in the audit)',style:'min-width:220px'});
 const act=async(mode,confirm)=>{try{const r=await api('/api/record/delete',null,{id,mode,why:why.value,confirm});say(mode+' done');show()}catch(e){say(e.message,1)}};
 box.replaceChildren(h('div',null,h('b',null,id),' ',h('span',{class:'tag'},p.kind),h('span',{class:gone?'tag bad':'tag'},p.status),h('span',{class:'tag'},p.source_system)),
  h('pre',null,p.text||''),p.why&&h('div',null,h('b',null,'why: '),p.why),
  h('table',null,['project','session','agent','origin_type','recorded_at','valid_from','valid_to','verified_by','supersedes'].filter(k=>p[k]!=null&&p[k]!=='').map(k=>h('tr',null,h('th',null,k),h('td',null,JSON.stringify(p[k]).replace(/^"|"$/g,''))))),
  h('h4',null,'links'),d.links.length?h('table',null,d.links.map(l=>h('tr',null,h('td',null,l.src),h('td',null,l.rel),h('td',null,l.dst)))):h('span',{class:'mut'},'none'),
  d.edges.length>0&&h('div',null,h('h4',null,'graph edges'),h('table',null,d.edges.map(l=>h('tr',null,h('td',null,l.src),h('td',null,l.type),h('td',null,l.dst),h('td',null,l.status))))),
  d.audit.length>0&&h('div',null,h('h4',null,'delete audit'),h('table',null,d.audit.map(a=>h('tr',null,h('td',null,when(a.ts)),h('td',null,a.mode),h('td',null,a.state),h('td',null,a.actor))))),
  h('div',{class:'note'},why,' ',!gone&&h('button',{class:'b del',onclick:()=>act('tombstone')},'Delete (reversible)'),gone&&h('button',{class:'b',onclick:()=>act('undo')},'Undo delete'),' ',
   h('button',{class:'b del',onclick:async()=>{const c=await typed(`Erase ${id} for good? Its text, derived copies and older backups go and it cannot be undone. Type erase.`);if(c)act('hard',c)}},'Erase for good...'),
   h('div',{class:'mut'},'Delete keeps the row as deleted_by_user and what rests on it gets a review line. Erase removes it for good.')))}
// ---- chats
let C={store:null,src:null,session:null};
const where=ctx=>ctx.store==='imports'?"memrove's copy in imports.db (the export file is not touched)":"memrove's copy of the chat log (the transcript file under ~/.claude or ~/.codex stays)";
let chatPanes=null;
async function viewChats(){
 const a=h('div',{class:'pane'}),b=h('div',{class:'pane'}),c=h('div',{class:'pane'});
 chatPanes={a,b,c};M.append(a,b,c);
 await loadChatSources();
 if(C.src)await loadChatSessions();
 else{b.replaceChildren(h('span',{class:'mut'},'Pick a source.'));c.replaceChildren(h('span',{class:'mut'},'Pick a session.'));}
 if(C.src&&C.session!=null)await loadChatSession();
}
async function loadChatSources(){
 if(!chatPanes)return;const {a}=chatPanes;
 const srcs=await api('/api/chat/sources');
 a.replaceChildren(h('b',null,'Sources'),h('div',{class:'note'},'Hide takes a session, message or whole source out of every reader and scrubs derived copies; the rows stay on disk. Erase for good removes memrove\'s own copy: imports.db rows and search index, or the text in the chat log\'s day files. Transcript files under ~/.claude and ~/.codex and export files are never touched.'),
  srcs.map(s=>h('div',{class:'row'+(C.src===s.src&&C.store===s.store?' sel':''),onclick:async ev=>{
   a.querySelectorAll('.row.sel').forEach(x=>x.classList.remove('sel'));ev.currentTarget.classList.add('sel');
   C={store:s.store,src:s.src,session:null};await loadChatSessions();
  }},h('span',{class:'tag'},s.store),h('b',null,s.src),' ',h('span',{class:'mut'},`${s.messages} messages, ${s.sessions} sessions`))));
}
async function loadChatSessions(keepScroll){
 if(!chatPanes)return;const {b,c}=chatPanes;
 const top=keepScroll?b.scrollTop:0;
 if(!C.src){b.replaceChildren(h('span',{class:'mut'},'Pick a source.'));c.replaceChildren(h('span',{class:'mut'},'Pick a session.'));return;}
 if(!keepScroll)b.replaceChildren(h('span',{class:'mut'},'Loading sessions...'));
 const ss=await api('/api/chat/sessions',{store:C.store,src:C.src});
 b.replaceChildren(h('div',{class:'bar'},h('b',null,`${C.src}: ${ss.length} sessions`),h('span',{style:'flex:1'}),h('button',{class:'b del',onclick:()=>chatAct(null,C,'hide',true)},'Hide source...'),h('button',{class:'b del',onclick:()=>chatAct(null,C,'erase',true)},'Erase source...')),
  ss.map(s=>h('div',{class:'row'+(C.session===s.session?' sel':''),onclick:async ev=>{
   b.querySelectorAll('.row.sel').forEach(x=>x.classList.remove('sel'));ev.currentTarget.classList.add('sel');
   C.session=s.session;await loadChatSession();
  }},h('small',null,when(s.last),' ',s.n,' msgs '),h('div',null,s.title||String(s.session)))));
 if(keepScroll)b.scrollTop=top;
 if(C.session==null)c.replaceChildren(h('span',{class:'mut'},'Pick a session.'));
}
async function loadChatSession(){
 if(!chatPanes)return;const {c}=chatPanes;
 if(C.session==null){c.replaceChildren(h('span',{class:'mut'},'Pick a session.'));return;}
 c.replaceChildren(h('span',{class:'mut'},'Loading messages...'));
 const ms=await api('/api/chat/session',C);
 c.replaceChildren(h('div',{class:'bar'},h('b',null,`${C.src} / ${C.session} (${ms.length} messages)`),h('span',{style:'flex:1'}),h('button',{class:'b del',onclick:()=>chatAct(null,C,'hide')},'Hide session...'),h('button',{class:'b del',onclick:()=>chatAct(null,C,'erase')},'Erase session...')),
  ms.map(m=>h('div',{class:'msg'},h('b',null,m.kind),' ',h('span',{class:'mut'},when(m.date)),h('span',{style:'float:right'},h('button',{class:'b del',onclick:()=>chatAct([m.id],C,'hide')},'hide'),' ',h('button',{class:'b del',onclick:()=>chatAct([m.id],C,'erase')},'erase...')),h('pre',null,m.text))));
}
async function chatAct(ids,ctx,mode,all){const what=all?`the whole source ${ctx.src}`:ids?`${ids.length} message(s)`:`session ${ctx.session} (${ctx.src})`;
 const c=await typed(mode==='erase'?`Erase ${what} for good from ${where(ctx)}? Rows and derived copies go; this cannot be undone. Type erase.`:`Hide ${what} from every reader and scrub derived copies (the rows stay on disk)? Type erase.`);if(!c)return;
 try{const r=await api('/api/chat/delete',null,{store:ctx.store,src:ctx.src,session:all?undefined:ctx.session,all:all||undefined,ids,mode,confirm:c});say(`${mode}: ${r.hidden} message(s). ${r.note}`);
  if(all){C={store:null,src:null,session:null};await loadChatSources();await loadChatSessions();}
  else if(!ids){C.session=null;await Promise.all([loadChatSources(),loadChatSessions(true)]);}
  else{await Promise.all([loadChatSources(),loadChatSessions(true),loadChatSession()]);}
 }catch(e){say(e.message,1)}}
// ---- grab
const GR={q:'',group:'',selected:null};const GSEL=new Set();let grabData=null,grabPanes=null;
async function grabDel(ids){
 if(!ids.length)return;
 const c=await typed(`Delete ${ids.length} grab card(s) from the vault inbox? Cannot be undone. Type erase.`);if(!c)return;
 say(`Deleting ${ids.length} grab card(s)...`);
 try{
  const r=await api('/api/grab/delete',null,{ids,confirm:c});
  GSEL.clear();
  say(`${r.deleted} grab card(s) deleted`+(r.errors.length?`; ${r.errors.length} error(s): ${r.errors[0]}`:''),r.errors.length);
  if(grabData){const gone=new Set(ids);grabData.cards=grabData.cards.filter(x=>!gone.has(x.id));grabData.total=grabData.cards.length;if(gone.has(GR.selected))GR.selected=null;renderGrab();}
 }catch(e){say(e.message,1)}
}
function renderGrabDetail(){
 if(!grabPanes)return;const {right}=grabPanes;
 const card=grabData&&grabData.cards.find(x=>x.id===GR.selected);
 if(!card){right.replaceChildren(h('div',{class:'empty'},'Select a grab card to inspect its content.'));return;}
 const safeUrl=card.url&&/^https?:\/\//i.test(card.url)?card.url:null;
 right.replaceChildren(
  h('div',{class:'bar'},h('b',null,card.title),h('span',{style:'flex:1'}),h('button',{class:'b del',onclick:()=>grabDel([card.id])},'Delete card...')),
  h('div',{class:'bar'},h('span',{class:'tag'},card.kind),card.status&&h('span',{class:'tag'},card.status),...card.groups.map(g=>h('span',{class:'tag'},g)),h('span',{class:'mut'},when(card.captured))),
  safeUrl&&h('div',{style:'margin-bottom:8px;word-break:break-all'},h('a',{href:safeUrl,target:'_blank',rel:'noopener noreferrer'},safeUrl)),
  h('pre',null,card.body||'(empty body)')
 );
}
function renderGrab(){
 if(!grabPanes||!grabData)return;const {left}=grabPanes,d=grabData,top=left.scrollTop;
 const delBtn=h('button',{class:'b del',disabled:GSEL.size===0,onclick:()=>grabDel([...GSEL])},`Delete selected (${GSEL.size})...`);
 const boxes=[];
 const upd=()=>{delBtn.disabled=GSEL.size===0;delBtn.textContent=`Delete selected (${GSEL.size})...`};
 const grpSel=h('select',{onchange:async e=>{GR.group=e.target.value;GSEL.clear();await loadGrab()}},
  h('option',{value:''},`all groups (${d.all_total})`),
  Object.entries(d.groups).map(([g,n])=>h('option',{value:g,selected:GR.group===g},`${g} (${n})`)));
 left.replaceChildren(
  h('div',{class:'bar'},
   h('input',{value:GR.q,placeholder:'search grab cards...',onkeydown:async e=>{if(e.key==='Enter'){GR.q=e.target.value;GSEL.clear();await loadGrab()}}}),
   grpSel),
  h('div',{class:'bar'},
   h('span',{class:'mut'},`${d.total} card(s)`),h('span',{style:'flex:1'}),
   h('label',null,h('input',{type:'checkbox',onchange:e=>{d.cards.forEach(x=>e.target.checked?GSEL.add(x.id):GSEL.delete(x.id));boxes.forEach(b=>b&&(b.checked=e.target.checked));upd()}}),' select all'),
   delBtn),
  d.cards.length?d.cards.map((x,i)=>h('div',{class:'row'+(GR.selected===x.id?' sel':''),onclick:ev=>{
   if(ev.target.type==='checkbox')return;
   left.querySelectorAll('.row.sel').forEach(r=>r.classList.remove('sel'));ev.currentTarget.classList.add('sel');
   GR.selected=x.id;renderGrabDetail();
  }},
   boxes[i]=h('input',{type:'checkbox',checked:GSEL.has(x.id),onchange:e=>{e.target.checked?GSEL.add(x.id):GSEL.delete(x.id);upd()}}),' ',
   h('span',{class:'tag'},x.kind),...x.groups.map(g=>h('span',{class:'tag'},g)),h('small',null,when(x.captured)),
   h('div',{style:'margin-top:2px'},x.title)
  )):h('div',{class:'empty'},'No grab cards match this filter.')
 );
 left.scrollTop=top;
 renderGrabDetail();
}
async function loadGrab(){grabData=await api('/api/grab',{q:GR.q,group:GR.group});renderGrab()}
async function viewGrab(){const left=h('div',{class:'pane'},h('div',{class:'empty'},'Loading grab cards...')),right=h('div',{class:'pane'});grabPanes={left,right};M.append(left,right);await loadGrab()}
// ---- personal data
const P={store:'',source:'',pattern:''};const SEL=new Set();let piiData=null,piiBox=null;
const item=x=>({store:x.store,source:x.source,id:x.id,session:x.session});
const itemKey=x=>`${x.store}\0${x.source??''}\0${x.id}\0${x.session??''}`;
async function bulk(items,action){const c=await typed(`Erase ${items.length} item(s) for good (records: text and derived copies; messages: memrove's own copy)? Cannot be undone. Type erase.`);if(!c)return;
 say(`Erasing ${items.length} item(s)...`);
 try{const r=await api('/api/bulk',null,{items,action,confirm:c});SEL.clear();say(`${r.records} record(s), ${r.messages} message(s) erased`+(r.errors.length?`; ${r.errors.length} error(s): ${r.errors[0]}`:''),r.errors.length);
  if(piiData&&!r.errors.length){const gone=new Set(items.map(itemKey));const removed={};
   piiData.hits=piiData.hits.filter(x=>{if(!gone.has(itemKey(x)))return true;const k=`${x.store}\0${x.source??''}\0${x.pattern}`;removed[k]=(removed[k]||0)+1;return false});
   piiData.counts=piiData.counts.map(c=>{const k=`${c.store}\0${c.source??''}\0${c.pattern}`;return {...c,n:Math.max(0,c.n-(removed[k]||0))}}).filter(c=>c.n>0);
   renderPii();
  }else{piiData=null;show()}
 }catch(e){say(e.message,1)}}
function renderPii(){
 if(!piiBox||!piiData)return;const d=piiData;
 const total={};d.counts.forEach(c=>total[c.pattern]=(total[c.pattern]||0)+c.n);const picked=()=>d.hits.filter((x,i)=>SEL.has(i)).map(item);
 const delBtn=h('button',{class:'b del',disabled:SEL.size===0,onclick:()=>SEL.size&&bulk(picked(),'erase')},`Erase selected (${SEL.size})...`);
 const boxes=[];
 const upd=()=>{cnt.textContent=`${SEL.size} selected`;delBtn.disabled=SEL.size===0;delBtn.textContent=`Erase selected (${SEL.size})...`};
 piiBox.replaceChildren(h('div',{class:'note'},'Matches of email, phone, card number (Luhn) and 11-digit number patterns. Counts are messages or records, not matches; some are false positives. Click a row to filter.'),
  h('div',{class:'bar'},Object.entries(total).map(([k,n])=>h('span',{class:'tag'},`${k} ${n}`)),h('span',{style:'flex:1'}),h('button',{class:'b',onclick:()=>{piiData=null;SEL.clear();viewPii()}},'Rescan')),
  h('table',null,h('tr',null,['store','source','pattern','records/messages'].map(x=>h('th',null,x))),d.counts.map(c=>h('tr',{class:'row'+(P.store===c.store&&P.source===(c.source??'')&&P.pattern===c.pattern?' sel':''),onclick:()=>{P.store=c.store;P.source=c.source??'';P.pattern=c.pattern;SEL.clear();piiData=null;viewPii()}},h('td',null,c.store),h('td',null,c.source??'(none)'),h('td',null,c.pattern),h('td',null,c.n)))),
  h('div',{class:'bar',style:'margin-top:10px;align-items:center'},h('b',null,P.store?`matches: ${P.store} / ${P.source||'(none)'} / ${P.pattern} (${d.hits.length})`:`matches (${d.hits.length}, capped at 300)`),P.store&&h('button',{class:'b',onclick:()=>{P.store=P.source=P.pattern='';SEL.clear();piiData=null;viewPii()}},'clear filter'),
   h('span',{style:'flex:1'}),h('label',null,h('input',{type:'checkbox',onchange:e=>{d.hits.forEach((x,i)=>e.target.checked?SEL.add(i):SEL.delete(i));boxes.forEach(c=>c&&(c.checked=e.target.checked));upd()}}),' select all '),cnt,delBtn),
  d.hits.map((x,i)=>h('div',{class:'row',style:'cursor:default'},boxes[i]=h('input',{type:'checkbox',checked:SEL.has(i),onchange:e=>{e.target.checked?SEL.add(i):SEL.delete(i);upd()}}),' ',h('span',{class:'tag'},x.store),h('span',{class:'tag'},x.source),h('span',{class:'tag bad'},x.pattern),h('span',{class:'mut'},x.id),' ',x.pre,h('mark',null,x.match),x.post,' ',
   x.store==='records'?h('button',{class:'b',onclick:()=>{tab=0;F.q=x.id;F.offset=0;show()}},'open'):null,' ',h('button',{class:'b del',onclick:()=>bulk([item(x)],'erase')},'erase...'))));
}
async function viewPii(){M.className='one';piiBox=h('div',{class:'pane'},h('span',{class:'mut'},'scanning...'));M.replaceChildren(piiBox);piiData=await api('/api/pii',P);renderPii()}
async function viewAudit(){const a=await api('/api/audit');M.append(h('div',{class:'pane'},h('table',null,h('tr',null,['when','op','mode','actor','state','ids/scope','why'].map(x=>h('th',null,x))),
 a.map(r=>h('tr',null,h('td',null,when(r.ts)),h('td',null,r.op),h('td',null,r.mode),h('td',null,r.actor),h('td',null,r.state),h('td',null,(r.ids||[]).slice(0,3).join(', ')+(r.of?' '+JSON.stringify(r.of):'')),h('td',null,r.why))))))}
// ---- graph
let raf=0;const cleanups=[];let stopSim=null;
function stopGraph(){if(raf)cancelAnimationFrame(raf);raf=0;for(const f of cleanups.splice(0))f();if(stopSim){stopSim();stopSim=null}}
const KCOL=['#4a9eff','#e06c75','#98c379','#e5c07b','#c678dd','#56b6c2','#ff6ac1','#a6e22e','#d19a66','#8b949e'];
const PCOL=['#61afef','#e5c07b','#98c379','#c678dd','#e06c75','#56b6c2','#d19a66','#ff6ac1','#7f8c8d'];
const hashColor=(s,arr)=>{let v=0;for(const c of String(s||''))v=(v*31+c.charCodeAt(0))>>>0;return arr[v%arr.length]};
const kindColor=k=>k==='concept'?'#e5c07b':hashColor(k,KCOL);
const projColor=p=>hashColor(p,PCOL);
const TCOL={rests_on:'#61afef',supersedes:'#e5c07b',contradicts:'#e06c75',refines:'#98c379',relates:'#c678dd',near:'#7f8c8d',part_of:'#d19a66',derived_from:'#56b6c2',supports:'#a6e22e'};
const typeColor=t=>TCOL[t]||hashColor(t,KCOL);
const G={near:false,relates:true,isolated:false,byProject:false,hideLabels:false,project:'',kind:''};
async function viewGraph(){stopGraph();M.className='graph';
 const bar=h('div',{class:'graphbar'}),legend=h('div',{class:'legend'}),cv=h('canvas',{class:'gc'});
 const box=h('div',{class:'pane',style:'max-height:none'},bar,cv,legend);
 const detail=h('div',{class:'pane'},h('span',{class:'mut'},'Click a node to open its record.'));
 M.append(box,detail);
 const d=await api('/api/graph',{near:G.near?'1':'',relates:G.relates?'':'0',isolated:G.isolated?'1':'',project:G.project,kind:G.kind});
 const projSel=h('select',{onchange:e=>{G.project=e.target.value;show()}},h('option',{value:''},'all projects'),d.projects.map(p=>h('option',{value:p,selected:G.project===p},p)));
 const kindSel=h('select',{onchange:e=>{G.kind=e.target.value;show()}},h('option',{value:''},'all kinds'),d.kinds.map(k=>h('option',{value:k,selected:G.kind===k},k)));
 const cb=(k,label)=>h('label',null,h('input',{type:'checkbox',checked:G[k],onchange:e=>{G[k]=e.target.checked;show()}}),' '+label);
 const byProjCb=h('input',{type:'checkbox',checked:G.byProject,onchange:e=>{G.byProject=e.target.checked;show()}});
 const hideLblCb=h('input',{type:'checkbox',checked:G.hideLabels,onchange:e=>{G.hideLabels=e.target.checked;draw()}});
 const fitBtn=h('button',{class:'b',onclick:()=>{fitView();draw()}},'fit');
 bar.replaceChildren(h('b',null,`${d.nodes.filter(n=>n.kind!=="concept").length} of ${d.total} records, ${d.nodes.filter(n=>n.kind==="concept").length} topics, ${d.edges.length} edges`),projSel,kindSel,cb('relates','model links (relates)'),cb('near','near edges'),cb('isolated','isolated records'),h('label',null,byProjCb,' colour by project'),h('label',null,hideLblCb,' hide labels'),fitBtn);
 const color=n=>G.byProject?projColor(n.project):kindColor(n.kind);
 const ks=[...new Set(d.nodes.map(n=>n.kind).filter(Boolean))],ts=[...new Set(d.edges.map(e=>e.type))];
 legend.replaceChildren(...ks.map(k=>h('span',null,h('i',{style:`background:${kindColor(k)}`}),k)),ks.length&&ts.length&&h('span',null,'|'),...ts.map(t=>h('span',null,h('i',{style:`background:${typeColor(t)}`}),t)),h('span',null,'bright/thick = agent-written'));
 const N=d.nodes.map((n,i)=>({...n,x:Math.cos(i*2.399)*30*Math.sqrt(i+1),y:Math.sin(i*2.399)*30*Math.sqrt(i+1),vx:0,vy:0,rad:n.kind==='concept'?Math.min(22,5+1.6*Math.sqrt(n.degree||0)):Math.min(6,2+1.5*Math.sqrt(n.degree||0))}));
 const idx=new Map(N.map((n,i)=>[n.id,i]));
 const E=d.edges.map(e=>({s:idx.get(e.src),d:idx.get(e.dst),t:e.type,o:e.origin||''})).filter(e=>e.s!=null&&e.d!=null);
 const adj=N.map(()=>new Set());
 for(const e of E){adj[e.s].add(e.d);adj[e.d].add(e.s)}
 // seed clusters around concept hubs, then jitter records near their hub
 const hubs=N.filter(n=>n.kind==='concept');
 hubs.forEach((h,i)=>{const a=i*2.399,rr=Math.min(220,90+22*Math.sqrt(i+1));h.x=Math.cos(a)*rr;h.y=Math.sin(a)*rr});
 const hubPos=new Map();E.forEach(e=>{if(e.t==='part_of'){const a=N[e.s],b=N[e.d];if(b&&b.kind==='concept'&&!hubPos.has(a))hubPos.set(a,b)}});
 for(const n of N){if(n.kind==='concept')continue;const p=hubPos.get(n);if(p){n.x=p.x+(Math.random()-.5)*90;n.y=p.y+(Math.random()-.5)*90}}
 let W=640,H=420,DPR=1;const tr={x:0,y:0,k:1};
 const fit=()=>{const r=cv.getBoundingClientRect();DPR=window.devicePixelRatio||1;W=Math.max(320,r.width||640);H=Math.max(300,r.height||420);cv.width=Math.round(W*DPR);cv.height=Math.round(H*DPR);if(!tr.x&&!tr.y){tr.x=W/2;tr.y=H/2}};
 const fitView=()=>{if(!N.length)return;let x0=Infinity,y0=Infinity,x1=-Infinity,y1=-Infinity;for(const n of N){x0=Math.min(x0,n.x-n.rad);y0=Math.min(y0,n.y-n.rad);x1=Math.max(x1,n.x+n.rad);y1=Math.max(y1,n.y+n.rad)}const m=24;tr.k=Math.max(.05,Math.min(8,Math.min((W-2*m)/Math.max(1,x1-x0),(H-2*m)/Math.max(1,y1-y0))));tr.x=W/2-((x0+x1)/2)*tr.k;tr.y=H/2-((y0+y1)/2)*tr.k};
 fit();
 let hover=null,drag=null,pan=null,moved=0,alpha=0,running=false;
 const step=al=>{const n=N.length;if(!n)return;const sample=Math.min(n-1,32),stride=Math.max(1,Math.floor(n/Math.max(1,sample)));
  for(let i=0;i<n;i++){const a=N[i];let fx=0,fy=0;
   for(let c=0;c<sample;c++){const j=(i+1+c*stride)%n;if(j===i)continue;const b=N[j];let dx=a.x-b.x,dy=a.y-b.y,d2=dx*dx+dy*dy;if(d2<1){dx=Math.random()-.5;dy=Math.random()-.5;d2=1}if(d2>120000)continue;const rep=5200/d2;fx+=dx*rep;fy+=dy*rep}
   fx-=a.x*.004;fy-=a.y*.004;a.vx=(a.vx+fx*al)*.82;a.vy=(a.vy+fy*al)*.82}
  for(const e of E){const a=N[e.s],b=N[e.d];if(!a||!b)continue;const dx=b.x-a.x,dy=b.y-a.y,dist=Math.hypot(dx,dy)||1,part=e.t==='part_of',rest=part?46:(a.kind==='concept'||b.kind==='concept')?75:55,stiff=part?.015:.004,f=(dist-rest)*stiff*al,ux=dx/dist*f,uy=dy/dist*f;a.vx+=ux;a.vy+=uy;b.vx-=ux;b.vy-=uy}
  const cell=26,grid=new Map();
  for(const a of N){if(a===drag?.node){a.vx=a.vy=0;continue}const sp=Math.hypot(a.vx,a.vy);if(sp>14){a.vx*=14/sp;a.vy*=14/sp}a.x+=a.vx*al;a.y+=a.vy*al;
   const kx=Math.floor(a.x/cell),ky=Math.floor(a.y/cell);
   for(let gx=-1;gx<=1;gx++)for(let gy=-1;gy<=1;gy++){const list=grid.get((kx+gx)+','+(ky+gy));if(!list)continue;for(const b of list){const dx=a.x-b.x,dy=a.y-b.y,d=Math.hypot(dx,dy)||.01,min=a.rad+b.rad+6;if(d<min){const push=(min-d)*.5/d;a.x+=dx*push;a.y+=dy*push;b.x-=dx*push;b.y-=dy*push}}}
   const kk=kx+','+ky;let list=grid.get(kk);if(!list)grid.set(kk,list=[]);list.push(a)}};
  for(let t=0;t<220;t++)step(1-t/220);   // settle before first paint
 fitView();
 const draw=()=>{const ctx=cv.getContext('2d');ctx.setTransform(DPR,0,0,DPR,0,0);ctx.clearRect(0,0,W,H);
  const concepts=N.filter(n=>n.kind==='concept').sort((a,b)=>(b.degree||0)-(a.degree||0));
  const cut=concepts.length>15?(concepts[14].degree||0):0;
  const hubMin=cut/Math.pow(Math.max(1,tr.k),2.5);
  const recMin=6/Math.pow(Math.max(1,tr.k),1.5);
  const focus=hover?new Set([N.indexOf(hover),...adj[N.indexOf(hover)]].filter(i=>i>=0)):null;
  for(const e of E){const a=N[e.s],b=N[e.d];if(!a||!b)continue;const strong=e.o==='agent',thin=e.t==='part_of'||e.t==='relates',touch=hover&&(N[e.s]===hover||N[e.d]===hover);
   ctx.strokeStyle=typeColor(e.t);ctx.globalAlpha=focus?(touch?.85:.07):(strong?.5:(e.t==='near'?.08:.12));ctx.lineWidth=strong?1.6:thin?.6:1;ctx.beginPath();ctx.moveTo(tr.x+a.x*tr.k,tr.y+a.y*tr.k);ctx.lineTo(tr.x+b.x*tr.k,tr.y+b.y*tr.k);ctx.stroke()}
  ctx.globalAlpha=1;
  const boxes=[],label=(node,sx,sy,rad,text,font,fill)=>{
   if(G.hideLabels)return false;
   ctx.font=font;const w=ctx.measureText(text).width,x=sx+rad+4,y=sy-rad-2,bx=x-2,by=y-10,bw=w+4,bh=14;
   if(boxes.some(r=>bx<r[0]+r[2]&&bx+bw>r[0]&&by<r[1]+r[3]&&by+bh>r[1]))return false;
   boxes.push([bx,by,bw,bh]);ctx.fillStyle=fill;ctx.fillText(text,x,y+11);return true};
  const drawn=new Set();
  for(let i=0;i<N.length;i++){const node=N[i],sx=tr.x+node.x*tr.k,sy=tr.y+node.y*tr.k;if(sx<-24||sy<-24||sx>W+24||sy>H+24)continue;
   const rad=node.rad*Math.max(.4,Math.min(2.2,tr.k))*(node===hover?1.25:1);
   ctx.globalAlpha=focus?(focus.has(i)?1:.1):1;
   ctx.beginPath();ctx.arc(sx,sy,rad,0,6.2832);ctx.fillStyle=color(node);ctx.fill();
   if(node===hover){ctx.strokeStyle='#fff';ctx.lineWidth=1.5;ctx.stroke();ctx.lineWidth=1}
   if(hover&&(node===hover||adj[N.indexOf(hover)].has(i))){ctx.globalAlpha=focus?(focus.has(i)?1:.15):.9;label(node,sx,sy,rad,node.label||node.id,'11px sans-serif','#e8e6e1');drawn.add(i)}}
  ctx.globalAlpha=1;
  const order=[...concepts.filter(n=>!drawn.has(N.indexOf(n))&&(n.degree||0)>=hubMin)].concat(N.filter(n=>n.kind!=='concept'&&!drawn.has(N.indexOf(n))&&tr.k>=1.6&&(n.degree||0)>=recMin).sort((a,b)=>(b.degree||0)-(a.degree||0)));
  for(const node of order){const i=N.indexOf(node),sx=tr.x+node.x*tr.k,sy=tr.y+node.y*tr.k;if(sx<-24||sy<-24||sx>W+24||sy>H+24)continue;const rad=node.rad*Math.max(.4,Math.min(2.2,tr.k));ctx.globalAlpha=focus?(focus.has(i)?1:.1):1;label(node,sx,sy,rad,node.label||node.id,node.kind==='concept'?'11px sans-serif':'10px sans-serif',node.kind==='concept'?'#d8d8d8':'#b9b9b9')}
  ctx.globalAlpha=1;
  if(hover){const label=hover.label||hover.id;ctx.font='12px sans-serif';const w=ctx.measureText(label).width;let lx=tr.x+hover.x*tr.k+10,ly=tr.y+hover.y*tr.k-12;lx=Math.max(4,Math.min(lx,W-w-12));ly=Math.max(18,ly);
   ctx.globalAlpha=.92;ctx.fillStyle='#111';ctx.fillRect(lx-4,ly-14,w+8,20);ctx.globalAlpha=1;ctx.fillStyle='#e8e6e1';ctx.fillText(label,lx,ly)}};
 const frame=()=>{if(alpha>.002){step(alpha);alpha*=.94;draw()}if(alpha>.002||drag){raf=requestAnimationFrame(frame)}else{running=false}};
 const kick=(a=.3)=>{alpha=Math.max(alpha,a);if(!running){running=true;raf=requestAnimationFrame(frame)}};
 const onResize=()=>{fit();draw()};cleanups.push(()=>window.removeEventListener('resize',onResize));window.addEventListener('resize',onResize);
 const pos=e=>{const r=cv.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]};
 const pick=(mx,my)=>{let best=null,bd=1e9;for(const node of N){const dx=tr.x+node.x*tr.k-mx,dy=tr.y+node.y*tr.k-my,d=dx*dx+dy*dy,rr=Math.max(10,node.rad*tr.k+5);if(d<rr*rr&&d<bd){bd=d;best=node}}return best};
 const openNode=n=>{if(String(n.id).startsWith('concept:')){const mem=d.edges.filter(e=>e.type==='part_of'&&e.dst===n.id).map(e=>N.find(x=>x.id===e.src)).filter(Boolean);
   detail.replaceChildren(h('b',null,n.label),h('div',{class:'mut'},`${mem.length} member(s)`),...mem.map(m=>h('div',{class:'row',onclick:()=>openRecord(m.id,detail)},m.label||m.id)));return}
  openRecord(n.id,detail).catch(e=>say(e.message,1))};
 cv.addEventListener('mousedown',e=>{const [mx,my]=pos(e);const n=pick(mx,my);moved=0;if(n){drag={node:n,lx:mx,ly:my,sx:mx,sy:my};kick(.35);cv.style.cursor='grabbing'}else{pan={x:mx,y:my,tx:tr.x,ty:tr.y};cv.style.cursor='grabbing'}});
 cv.addEventListener('mousemove',e=>{const [mx,my]=pos(e);if(drag){moved=Math.max(moved,Math.hypot(mx-drag.sx,my-drag.sy));drag.node.x+=(mx-drag.lx)/tr.k;drag.node.y+=(my-drag.ly)/tr.k;drag.lx=mx;drag.ly=my;kick(.35)}
  else if(pan){tr.x=pan.tx+(mx-pan.x);tr.y=pan.ty+(my-pan.y);draw()}
  else{hover=pick(mx,my);cv.style.cursor=hover?'pointer':'grab';draw()}});
 cv.addEventListener('mouseleave',()=>{hover=null;draw()});
 const onUp=()=>{if(drag){const n=drag.node,click=moved<5;drag=null;kick(.2);if(click)openNode(n)}pan=null;cv.style.cursor=hover?'pointer':'grab'};
 cleanups.push(()=>window.removeEventListener('mouseup',onUp));window.addEventListener('mouseup',onUp);
 const onWheel=e=>{e.preventDefault();const [mx,my]=pos(e),f=e.deltaY<0?1.12:1/1.12,nk=Math.max(.05,Math.min(8,tr.k*f)),wx=(mx-tr.x)/tr.k,wy=(my-tr.y)/tr.k;tr.k=nk;tr.x=mx-wx*nk;tr.y=my-wy*nk;draw()};
 cv.addEventListener('wheel',onWheel,{passive:false});
 draw();stopSim=null}
show();
</script></html>"""
