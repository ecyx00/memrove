"""Handoff card: one short record per session (kind "card", id c-<sid12>, rewritten in place) that the next SessionStart pushes.

Drafted by a background job after J2 from the transcript, only when the owner's own text holds a decision/rejection/preference cue
(no cue = chit-chat = no model call). The sources of a card are the session's own records, found by query, never named by the model.
Push: block() reads <state>/memory.sqlite3 read-only, never raises. Kill switch: MEMROVE_CARD=0. Stdlib only.
"""
from datetime import date, datetime
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading

import memrove_v3_forgetscan as forgetscan

CAP = 1500   # bytes of the pushed block
PROTOCOL = ('Handoff: after a meaningful piece of work (not chit-chat), once before your final reply: '
            'memrove card --did "<what>" --why "<why>" --open "<left open>" --next "<first step>" (repeatable, 1-3 short items).\n')
SYSTEM = ("You write a handoff card for the next agent in 8 lines at most. Input: the owner's decision cues, first and last messages, last assistant text. "
          'Reply with JSON only: {"skip": false, "did": [<=3 strings], "why": [<=2], "open": [<=2], "next": "one sentence"}. '
          'English, facts only, each string under 110 chars, no padding. {"skip": true} when nothing was decided or left open.')
SOURCE_KINDS = ("decision", "rejected", "preference", "lesson")


def _cid(sid):
    return "c-" + str(sid)[:12]


def read(path):
    """-> (human turns, cue quotes [(type, quote)], last assistant text) of a whole transcript."""
    from memrove_v3_capture import user_text, assistant_text, capture
    users, cues, last = [], [], ""
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            try:
                r = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(r, dict):
                continue
            u = user_text(r)
            if u:
                users.append(u)
                cues += capture(u)
            elif r.get("type") == "assistant":
                last = assistant_text(r) or last
    return users, cues, last


def _fmt(meta):
    out = []
    for key in ("did", "why", "open"):
        out += [f"- {key}: {x}" for x in meta.get(key) or []]
    if meta.get("next"):
        out.append("- next: " + meta["next"])
    return "\n".join(out)


def upsert(engine, cid, meta, sources=()):
    """Create the card or rewrite it in place; add cites edges to its sources."""
    from memrove_v3_projections import update_record
    from memrove_v3_links import Links
    text = _fmt(meta)
    full = {**meta, "id": cid, "kind": "card", "status": "active"}
    try:
        engine.note_create(f"notes/cards/{cid}.md", text, full)
    except ValueError:   # exists: rewrite in place
        update_record(engine, cid, {**full, "text": text})
    links = Links(engine.store)
    for s in sources:
        links.add(cid, s, "cites", 0.8)


def _sources(engine, sid):
    with engine.store._connect() as db:
        rows = db.execute("SELECT id FROM records WHERE json_extract(payload,'$.session')=? AND json_extract(payload,'$.kind') IN (?,?,?,?) LIMIT 8",
                          (sid, *SOURCE_KINDS)).fetchall()
    return [r[0] for r in rows]


def _short(s, n=600):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + "…"


def _payload(users, cues, last):
    parts = ["CUES:\n" + "\n".join(f"- {t}: {_short(q, 300)}" for t, q in cues[:12]),
             "FIRST MESSAGES:\n" + "\n".join("- " + _short(u) for u in users[:3]),
             "LAST MESSAGES:\n" + "\n".join("- " + _short(u) for u in users[3:][-10:]),
             "LAST ASSISTANT TEXT:\n" + _short(last, 1200)]
    return "\n\n".join(parts)


def _clean(data, key, n):
    return [_short(x, 120) for x in data.get(key, [])[:n] if isinstance(x, str) and x.strip()] if isinstance(data.get(key), list) else []


MAX_TRIES = 5   # failed model calls before a session is given up on (card-pending.json keeps it, tries >= MAX_TRIES)


def _pending(state):
    try:
        return json.loads((Path(state) / "card-pending.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def stale_events(engine, state, skip=()):
    """SessionEnd events for the cards memrove_v3_stale marked stale (their session's owner text changed since the draft) whose transcript is still registered and on disk,
    unless the transcript is the size already judged: the same path as a new session end, under the same caps."""
    try:
        reg = json.loads((Path(state) / "llm-sessions.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    with engine.store._connect() as db:
        rows = [json.loads(r[0]) for r in db.execute("SELECT payload FROM records WHERE json_extract(payload,'$.kind')='card' AND json_extract(payload,'$.status')='stale'")]
    out = []
    for r in rows:
        tp = (reg.get(r.get("session")) or {}).get("transcript_path")
        if r.get("session") not in skip and tp and os.path.isfile(tp) and os.path.getsize(tp) != r.get("transcript_bytes"):
            out.append({"event": "SessionEnd", "session": r["session"], "transcript_path": tp, "project": r.get("project"), "day": r.get("valid_from"), "at": 0})
    return out


def draft_all(engine, vault, state, events, root=None):
    """Worker job: a card per ended session with a cue. -> {"drafted": n}. Skips cards written by the agent, sessions unchanged since the last draft and forgotten sessions.
    A draft the model did not answer (failed call) stays in state/card-pending.json and is retried by the next run, up to MAX_TRIES failed calls; a cap or a disabled model does not count."""
    import memrove_v3_llm as llm
    import memrove_v3_queue as queue
    if not queue.flag(state, "card_job"):   # design 2026-12-14-model-written-memory B2: Haiku no longer writes cards; the agent's `memrove card` stays. llm-config.json {"card_job": true} turns it back on
        return {"drafted": 0, "off": True}
    n = 0
    pend = _pending(state)
    before = json.dumps(pend, sort_keys=True)
    asked = {e.get("session") for e in events}
    todo = [*events, *(v["ev"] for s, v in pend.items() if s not in asked and v["tries"] < MAX_TRIES)]
    todo += stale_events(engine, state, skip={e.get("session") for e in todo} | {s for s, v in pend.items() if v["tries"] >= MAX_TRIES})  # a stale card is regenerated like a new session end; a session given up on is not asked again here either
    with engine.store._connect() as db:
        forgotten = forgetscan.keys(state, db)  # session:<sid> and in:session:<sid>: the transcript of a forgotten session is never sent to the model again
    for e in sorted(todo, key=lambda e: e.get("at", 0)):
        sid, tp = e.get("session"), e.get("transcript_path")
        if e.get("event") != "SessionEnd" or not sid or not tp or queue.is_subagent(sid, tp):
            continue
        if f"session:{sid}" in forgotten or not os.path.isfile(tp):
            pend.pop(sid, None)  # forgotten, or the transcript is gone for good
            continue
        cid, size = _cid(sid), os.path.getsize(tp)
        with engine.store._connect() as db:
            row = db.execute("SELECT payload FROM records WHERE id=?", (cid,)).fetchone()
        old = json.loads(row[0]) if row else {}
        if old.get("origin") == "agent" or old.get("transcript_bytes") == size:
            pend.pop(sid, None)
            continue
        users, cues, last = read(tp)

        def judged():  # a stale card the new transcript gives no card for stays stale (not served); its size is remembered so the next run does not ask again
            if old.get("status") == "stale":
                from memrove_v3_projections import update_record
                update_record(engine, cid, {"transcript_bytes": size})
        if not cues:
            pend.pop(sid, None)
            judged()
            continue   # chit-chat: no model call
        st = {}
        data = llm.call(state, vault, "card", _payload(users, cues, last), root, system=SYSTEM, meta={"session": sid[:12], "users": len(users)}, status=st)
        if not isinstance(data, dict):
            p = pend.setdefault(sid, {"ev": e, "tries": 0})
            p["tries"] += st.get("reason") == "failed"
            continue
        pend.pop(sid, None)
        with engine.store._connect() as db:  # a forget of this session while the model was thinking: the answer holds its text and is dropped
            if f"session:{sid}" in forgetscan.keys(state, db):
                continue
        if data.get("skip"):
            judged()
            continue
        meta = {"project": e.get("project") or "unknown", "session": sid, "origin": "llm", "origin_type": "agent_inference", "valid_from": e.get("day") or date.today().isoformat(),
                "did": _clean(data, "did", 3), "why": _clean(data, "why", 2), "open": _clean(data, "open", 2), "next": _short(data.get("next") or "", 200),
                "transcript_bytes": size, "inputs": json.loads(forgetscan.inputs_json([(f"session:{sid}", "\n".join(users))]))}
        if not (meta["did"] or meta["open"] or meta["next"]):
            judged()
            continue
        upsert(engine, cid, meta, _sources(engine, sid))
        n += 1
    if json.dumps(pend, sort_keys=True) != before:
        tmp = Path(state) / f"card-pending.json.{os.getpid()}"
        tmp.write_text(json.dumps(pend, sort_keys=True), encoding="utf-8")
        os.replace(tmp, Path(state) / "card-pending.json")
    return {"drafted": n}


BLANK = "json_extract(payload,'$.kind')='card' AND COALESCE(json_extract(payload,'$.valid_from'),'')=''"


def blank_count(state):
    """How many cards have no valid_from (drafted before events carried a day): they sort last and show an empty date. -1 when the store cannot be read."""
    try:
        db = sqlite3.connect(f"file:{Path(state) / 'memory.sqlite3'}?mode=ro", uri=True, timeout=2)
        try:
            return db.execute(f"SELECT COUNT(*) FROM records WHERE {BLANK}").fetchone()[0]
        finally:
            db.close()
    except sqlite3.Error:
        return -1


def repair_dates(engine):
    """One-time repair (`memrove card --repair-dates`): a card without valid_from gets the day its note file was last written, which is the day the worker drafted it.
    shortcut: file mtime stands in for the session day; a card whose file is gone stays blank and is counted. -> {"repaired": n, "undated": n}"""
    from memrove_v3_projections import update_record
    with engine.store._connect() as db:
        rows = [json.loads(r[0]) for r in db.execute(f"SELECT payload FROM records WHERE {BLANK}")]
    fixed = undated = 0
    for r in rows:
        try:
            day = datetime.fromtimestamp((Path(engine.root) / r["source"]).stat().st_mtime).date().isoformat()
        except (OSError, KeyError):
            undated += 1
            continue
        fixed += bool(update_record(engine, r["id"], {"valid_from": day}))
    return {"repaired": fixed, "undated": undated}


TIME = "COALESCE(json_extract(payload,'$.recorded_at'), json_extract(payload,'$.valid_from'))"


OPEN = "(coalesce(json_extract(payload,'$.valid_to'),'')='' OR json_extract(payload,'$.valid_to')>date('now'))"   # not closed: a close sets valid_to and leaves the status (recall.py reads it the same way)


def _before(as_of):
    """SQL for 'existed at as_of' (eval of an old boundary): recorded before it, or only a valid_from day that is earlier. as_of None: no limit."""
    return ("(? IS NULL OR json_extract(payload,'$.recorded_at')<? OR (json_extract(payload,'$.recorded_at') IS NULL AND json_extract(payload,'$.valid_from')<substr(?,1,10)))",
            (as_of, as_of, as_of))


def _card_query(db, project, as_of):
    """did/why/open/next of the project's newest active card (before as_of), '' when none."""
    sql, args = _before(as_of)
    row = db.execute("SELECT payload FROM records WHERE json_extract(payload,'$.kind')='card' AND json_extract(payload,'$.project')=? AND json_extract(payload,'$.status') IN ('active','review_required') "
                     f"AND {OPEN} AND {sql} ORDER BY json_extract(payload,'$.valid_from') DESC, json_extract(payload,'$.updated_at') DESC LIMIT 1", (project, *args)).fetchone()
    return _fmt(json.loads(row[0])) if row else ""


def _recent(db, project, session, limit, as_of):
    """The session's newest decision/rejected records, padded with the project's newest (time = recorded_at, else valid_from: extracted records have only a day)."""
    sql, args = _before(as_of)
    q = ("SELECT payload FROM records WHERE json_extract(payload,'$.kind') IN ('decision','rejected') AND json_extract(payload,'$.status') IN ('active','review_required') "
         f"AND json_extract(payload,'$.project')=? AND {OPEN} AND {sql} AND {{}} ORDER BY {TIME} DESC LIMIT ?")
    rows = db.execute(q.format("json_extract(payload,'$.session')=?"), (project, *args, session, limit)).fetchall() if session else []
    if len(rows) < limit:
        rows += db.execute(q.format("json_extract(payload,'$.session') IS NOT ?"), (project, *args, session, limit - len(rows))).fetchall()
    return [json.loads(r[0]) for r in rows]


def _relevant(state, project, query, limit, as_of):
    """The project's decision/rejected records ranked against `query` by the recall ranking (hybrid: BM25 + static embedding by RRF; BM25 alone when the embedder or
    vectors fail inside stage1), newest as the tie-break. [] when the query has under 2 distinct terms or nothing matches."""
    from memrove_v3_recall import StateStore, _load, terms
    from memrove_v3_hybrid import config, stage1
    from memrove_v3_embed import VecStore, get_embedder
    if len(set(terms(query))) < 2:
        return []
    items = _load(StateStore(state), None, None, kinds=("decision", "rejected"), project=project, as_of=as_of)
    if not items:
        return []
    cfg = config(state)
    try:
        embedder = get_embedder(cfg["embedder"])
    except Exception:   # model missing: BM25 alone (stage1 catches the failed dense step: no vectors are read); an ngram fallback would rank on the few records that have ngram vectors
        class NoDense:
            name = "none"

            def embed(self, texts):
                raise RuntimeError("embedder model not installed")
        embedder = NoDense()
    class ReadOnlyVecs(VecStore):   # the hook never writes vectors: records without one rank by BM25 alone
        def refresh(self, *args, **kwargs):
            return {"new": 0, "total": 0}
    top, _info = stage1(query, items, embedder, ReadOnlyVecs(state, readonly=True), cfg)
    when = lambda r: str(r.get("recorded_at") or r.get("valid_from") or "")
    byday = sorted(top, key=lambda c: when(c["r"]), reverse=True)
    return [c["r"] for c in sorted(byday, key=lambda c: -c["rrf"])[:limit]]   # stable: equal scores keep newest first


def _within(seconds, fn, *args):
    """fn(*args) in a daemon thread; TimeoutError when it has not finished in `seconds` (the thread is left to die with the process), its own exception otherwise."""
    box = {}

    def run():
        try:
            box["v"] = fn(*args)
        except BaseException as exc:
            box["e"] = exc
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError
    if "e" in box:
        raise box["e"]
    return box["v"]


def decisions(state, project, session, cap=1400, limit=4, words="", as_of=None, relevance=True, budget=1.5, info=None):
    """After-compaction text: the decision/rejected records most relevant to the work at the compaction -> (text, record ids shown), ('', []) when none. Raises on any error (the caller falls back).
    Query = the project's newest card (did/why/open/next) + `words` (the owner's last messages and the summary's tail, built by the hook). Ranked by the recall ranking, newest as tie-break;
    with an empty query (under 2 distinct terms) or no match: the session's newest records padded with the project's newest (cards and 864 of 869 records carry no topic, so no topic key).
    `info` (a dict) gets rank="timeout" when the budget ran out. as_of / relevance=False are for the boundary eval (state as of a past time, the recency arm). Ranking is read-only and has `budget` seconds, then recency (stderr line)."""
    if os.environ.get("MEMROVE_CARD") == "0" or not project or not (Path(state) / "memory.sqlite3").exists():   # no store yet is a normal first run, not an error
        return "", []
    db = sqlite3.connect(f"file:{Path(state) / 'memory.sqlite3'}?mode=ro", uri=True, timeout=2)
    try:
        query = (_card_query(db, project, as_of) + "\n" + (words or "")).strip()
        try:
            recs = _within(budget, _relevant, state, project, query, limit, as_of) if relevance else []
        except TimeoutError:   # the hook is killed at 5 s with no output at all: past the budget, recency shows
            print(f"memrove: compact decision ranking over its {budget} s budget, newest decisions shown instead", file=sys.stderr)
            recs = []
            if info is not None:   # the caller leaves a trace a doctor can read
                info["rank"] = "timeout"
        if len(recs) < limit:   # nothing to match against, or fewer matches than slots: recency fills
            have = {r["id"] for r in recs}
            recs += [r for r in _recent(db, project, session, limit + len(recs), as_of) if r["id"] not in have][:limit - len(recs)]
    finally:
        db.close()
    head, out, used, ids = "decisions for the work at hand (full text: memrove show <id>):\n", [], 0, []
    for r in recs:
        why = _short(r.get("why") or "", 120)
        line = f"- [{r['kind']}] {_short(r.get('text') or '', 240)}" + (f" (why: {why})" if why else "") + f" | {r['id'][:12]}\n"
        if used + len(line.encode()) + len(head.encode()) > cap:
            break
        out.append(line)
        ids.append(r["id"])
        used += len(line.encode())
    return (head + "".join(out), ids) if out else ("", [])


def block(state, project=None, cap=CAP):
    """The newest card of the project as pushed text ('' when off, none or on any error). Over the cap: whole lines, then 'truncated, open <id>'."""
    if os.environ.get("MEMROVE_CARD") == "0" or not project:
        return ""
    try:
        db = sqlite3.connect(f"file:{Path(state) / 'memory.sqlite3'}?mode=ro", uri=True, timeout=2)
        try:
            row = db.execute("SELECT payload FROM records WHERE json_extract(payload,'$.kind')='card' AND json_extract(payload,'$.project')=? "
                             f"AND json_extract(payload,'$.status') IN ('active','review_required') AND {OPEN} ORDER BY json_extract(payload,'$.valid_from') DESC, "
                             "json_extract(payload,'$.updated_at') DESC LIMIT 1", (project,)).fetchone()
        finally:
            db.close()
        if not row:
            return ""
        r = json.loads(row[0])
        head = f"Last session in {project} ({r.get('valid_from', '')}), handoff card {r['id']}:\n"
        tail = f"truncated, open {r['id']}\n"
        lines = [l + "\n" for l in _fmt(r).split("\n") if l]
        body, used = "", len(head.encode())
        for i, l in enumerate(lines):
            if used + len(l.encode()) + (len(tail.encode()) if i < len(lines) - 1 else 0) > cap:
                room = cap - used - len(tail.encode())
                if not body and room > 20:   # a single huge first line: cut it on a character
                    body = l.encode()[:room - 1].decode("utf-8", "ignore").rstrip() + "…\n"
                return head + body + tail
            body += l
            used += len(l.encode())
        return head + body if body else ""
    except Exception:
        return ""
