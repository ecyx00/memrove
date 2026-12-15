"""Connection (docs/state/2026-12-14-model-written-memory-design.md, part C): the working agent says two records it opened share a structure although they sit in different projects or topics.
`connect` saves a record of kind `connection` (text = the shared structure, why = what it changes), no project, `bundle` = ["id@sha", ...] of both ends, `derived_from` = both ids (egress is
the strictest of them, read at read time), `inputs` (a hard forget of an end removes it), and a rests_on edge to each end, all in ONE BEGIN IMMEDIATE (infer's pattern, not its one-project rule).
Id = hash(sorted end ids): a second connect on an unchanged pair returns `exists`, on a changed or closed one `refreshed`; the basis is the text the agent last opened (its exposure sha). Read side: `serve` builds the line from both ends at read time (ends live, sha equal to the basis, reader may see both)
for `show` and `brief`; `candidates` is what `remember` offers (other projects' lessons and rejected records whose `why` shares distinctive terms). Never changed by code afterwards: the ends."""
import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import memrove_v3_graph as G
import memrove_v3_infer as infer
import memrove_v3_revise as revise

KIND, SHOWN_MAX, CANDIDATES = "connection", 2, 3
NOT_ENDS = (KIND, "card", "session", "thread")   # a connection joins two knowledge records, not a conclusion about conclusions, a handoff card or a thread
TERM_MIN, SHARED_MIN = 5, 2                       # candidate terms: 5+ letters, at least 2 shared distinctive ones
OPENED_AGAIN = ("show", "zoom", "why")   # opened = the connection itself shown to another session; the `connection` rows (a line under an end) are a log, not an open


def connection_id(a, b):
    """Id = hash(sorted ids): `how` is not in the key, so the same pair cannot be connected twice with different words."""
    item = hashlib.sha256("\0".join(sorted((a, b))).encode()).hexdigest()[:24]
    return item, "obs-" + hashlib.sha256(f"memrove-cli\0{KIND}\0{item}".encode()).hexdigest()[:24]


def _topics(db, rid):
    try:
        return {t for (t,) in db.execute("SELECT topic_id FROM topic_attach WHERE record_id=?", (rid,))}
    except sqlite3.OperationalError:   # a store without topics
        return set()


def _served(db, session):
    """Item ids this session was served, the table the use gates read (gates.SERVED paths)."""
    import memrove_v3_exposure as ex
    import memrove_v3_gates as gates
    try:
        return {gates.norm(i) for (i,) in db.execute(f"SELECT item_id FROM exposure WHERE session=? AND path IN ({','.join('?' * len(gates.SERVED))})", (ex.key(session), *gates.SERVED))}
    except sqlite3.OperationalError as e:
        if "no such table" in str(e):
            return set()
        raise


def connect(engine, a, b, how, why, session=None, agent="claude-code", ok=None):
    """Save one connection or refuse it whole. -> (id, 'created' | 'exists' | 'refreshed'): `exists` only for a live pair whose ends read as they did when it was written; a changed or closed pair is written again (`refreshed`). The record (file, row, event), both edges and both basis rows sit in ONE BEGIN IMMEDIATE:
    an error anywhere rolls the rows back and removes the file."""
    from memrove_v3 import _json, is_forgotten
    import memrove_v3_capture as capture
    import memrove_v3_sync as sync
    import memrove_v3_trust as trust
    how, why = " ".join(str(how or "").split()), " ".join(str(why or "").split())
    if not how or not why:
        raise ValueError("connect needs --how (the structure both records share) and --why (what it changes)")
    if capture.has_secret(how) or capture.has_secret(why):
        raise ValueError("text looks like it contains a secret; not saved")
    if not session:
        raise ValueError("connect needs a session: both records must have been served to it (search, show, brief); pass --session or run inside a Claude Code session")
    path = wrote = None
    try:
        with engine.store._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            G.ensure(db)
            served, ends = _served(db, session), {}
            for want in (a, b):
                rows = db.execute("SELECT id, payload FROM records WHERE id=? OR id LIKE ? LIMIT 2", (want, want + "%")).fetchall()
                exact = [r for r in rows if r[0] == want]
                if len(rows) != 1 and not exact:
                    raise ValueError(f"{want}: " + ("no such record" if not rows else "ambiguous prefix"))
                pid, rec = (exact or rows)[0][0], json.loads((exact or rows)[0][1])
                if ok and not ok(pid):
                    raise ValueError(f"{pid}: not visible to this reader")
                if not G.servable(rec):
                    raise ValueError(f"{pid}: not live (status {rec.get('status') or 'closed'}); a connection joins live records")
                if rec.get("kind") in NOT_ENDS:
                    raise ValueError(f"{pid} is a {rec.get('kind')}; a connection joins knowledge records")
                if pid not in served:
                    raise ValueError(f"{pid}: not served to this session; open it first (memrove show {pid}, or a search or brief that lists it), then connect")
                ends[pid] = rec
            if len(ends) != 2:
                raise ValueError("connect needs two different records")
            ids = list(ends)
            if infer._proj(ends[ids[0]]) == infer._proj(ends[ids[1]]):   # one project: the topics must differ, and both records need one
                ta, tb = _topics(db, ids[0]), _topics(db, ids[1])
                if not ta or not tb:
                    raise ValueError(f"both records are in project {infer._proj(ends[ids[0]]) or '(none)'} and {ids[0] if not ta else ids[1]} has no topic; attach one first "
                                     "(memrove remember --topic, or memrove topic), a connection joins different topics or projects")
                if ta & tb:
                    raise ValueError("both records are in one project and share a topic; that is a similarity, not a connection (a connection joins different topics or projects)")
            item, rid = connection_id(*ids)
            current = {i: revise.sha_of(ends[i]) for i in ids}
            opened = infer._opened(db, session)   # the sha of each end as this session last opened it; an end it only saw in a list has none: the live one
            shown = {i: opened.get(i) or current[i] for i in ids}
            old = db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
            if old:
                oldrec = json.loads(old[0])
                if oldrec.get("status") == "deleted_by_user":
                    raise ValueError(f"this pair was connected as {rid} and the owner deleted it; it is not saved again")
                if G.servable(oldrec) and dict(x.partition("@")[::2] for x in oldrec.get("bundle") or []) == current:
                    return rid, "exists"   # a true no-op: live, and both ends read as they did when it was written
            if is_forgotten(db, {"id": rid, "text": how}):
                raise ValueError("this text was forgotten by the owner; not saved")
            if old and shown != current:
                raise ValueError(f"{rid} is stored against an older text of an end, and an end changed since you read it; run memrove show on both ends again, then connect")
            bundle = [f"{i}@{shown[i]}" for i in sorted(ids)]   # the text the agent read, so an edit between its show and this connect reads as changed
            digest = rid.removeprefix("obs-")
            relative = f"notes/observed/{KIND}/{digest}.md"
            when = datetime.now(timezone.utc)
            if old:   # changed or closed: refresh it in place (new basis, how, why), same id
                return _refresh(engine, db, rid, ids, how, why, bundle, session, agent, when), "refreshed"
            meta = trust.stamp({"origin_type": "agent_inference", "source_item_id": item, "status": "active", "confidence": 0.7, "valid_from": when.date().isoformat(),
                                "key": capture.key_of(how), "why": why, "agent": agent, "id": rid, "kind": KIND, "source_system": "memrove-cli",
                                "recorded_at": when.isoformat(timespec="seconds"), "bundle": bundle, "derived_from": sorted(ids),
                                "inputs": infer._inputs(db, sorted(ids)), "session": session})
            content = sync.render(meta, how + "\n")
            path = engine._path(relative)
            if path.exists():
                raise ValueError("source exists; sync the vault and run again")
            path.parent.mkdir(parents=True, exist_ok=True)
            sync.atomic(path, content)
            wrote = path
            rec = engine._read(relative, db)
            rec["text"] = how
            rec.setdefault("first_seen", when.isoformat(timespec="seconds"))
            payload = _json(rec)
            db.execute("INSERT INTO records VALUES (?,?)", (rid, payload))
            db.execute("INSERT INTO events (event_type, record_id, revision, record) VALUES ('ingest',?,?,?)", (rid, rec["revision"], payload))
            db.execute("INSERT OR REPLACE INTO markdown_sources VALUES (?,?)", (rid, relative))
            prov = G.provenance("agent:memrove-cli", "agent", session=session)
            for pid in ids:
                if G.type_edge(db, rid, pid, "rests_on", why, prov) not in ("new", "updated"):
                    raise ValueError(f"{pid}: a higher-origin edge holds the pair; no link written")
                revise.on_link(db, rid, pid)
                if db.execute("SELECT sha FROM review_basis WHERE rid=? AND root=?", (rid, pid)).fetchone() is None:
                    raise ValueError(f"{pid}: review basis not written")
                if shown[pid] != current[pid]:   # the basis is what the agent read: a later edit opens its review row now
                    db.execute("UPDATE review_basis SET sha=? WHERE rid=? AND root=?", (shown[pid], rid, pid))
                    revise._savepoint(db, "connect_text", revise.text_step, [pid])
    except BaseException:
        if wrote is not None and wrote.exists():   # the rows are rolled back (the `with` left first): the file goes too, or a sync would index a connection without its links
            wrote.unlink()
        raise
    return rid, "created"


def _refresh(engine, db, rid, ids, how, why, bundle, session, agent, when):
    """The stored connection of this pair is changed or closed: write it again in the same transaction (new basis, how, why; live again). Edges and basis come first and the record last,
    so a failure leaves the note file as it was. Open review rows on the ends are answered (kept) because the agent read both ends now."""
    import memrove_v3_capture as capture
    from memrove_v3_projections import update_record
    prov = G.provenance("agent:memrove-cli", "agent", session=session)
    for pid in ids:
        if G.type_edge(db, rid, pid, "rests_on", why, prov) not in ("new", "updated"):
            raise ValueError(f"{pid}: a higher-origin edge holds the pair; no link written")
        revise.on_link(db, rid, pid)   # the basis is the current text of the end
        if revise.has_open(db, rid, pid):
            revise.keep(db, rid, pid, "connection written again after reading both ends")
    update_record(engine, rid, {"text": how, "why": why, "bundle": bundle, "inputs": infer._inputs(db, sorted(ids)), "key": capture.key_of(how), "agent": agent, "session": session,
                                "recorded_at": when.isoformat(timespec="seconds"), "status": "active", "valid_to": None}, db)
    return rid


# ---------------------------------------------------------------- read side
def _ends(db, c, ok):
    """(live, changed) of a connection's two ends, read now: live = both are live, not private and visible to the reader; changed = an end's sha differs from the bundle's."""
    changed = False
    for x in c.get("bundle") or []:
        pid, _, sha = x.partition("@")
        row = db.execute("SELECT payload FROM records WHERE id=?", (pid,)).fetchone()
        rec = json.loads(row[0]) if row else None
        if not rec or not G.servable(rec) or rec.get("visibility") == "private" or (ok and not ok(pid)):
            return False, False
        changed = changed or revise.sha_of(rec) != sha
    return True, changed


CHANGED = " (an end changed since this was written: read both again)"


def read_state(state, rid, ok=None):
    """'live' | 'changed' | 'hidden' for the connection record `rid` as `show <rid>` must treat it: the same read-time rule as `serve`'s line. Any trouble reading -> 'hidden'."""
    db = infer._ro(state)
    if db is None:
        return "hidden"
    try:
        row = db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
        c = json.loads(row[0]) if row else None
        if not c or not G.servable(c) or len(c.get("bundle") or []) != 2 or (ok and not ok(rid)):
            return "hidden"
        live, changed = _ends(db, c, ok)
        return "hidden" if not live else "changed" if changed else "live"
    except sqlite3.Error:
        return "hidden"
    finally:
        db.close()


def serve(state, rids, ok=None, session=None, cap=SHOWN_MAX):
    """The connection lines for records `rids`, newest first, at most `cap`: "connection (A <-> B; by <agent>): how". Built now from both ends: a retired or hidden end hides the line,
    an end whose text changed since the connection was written marks it, a reader that may not see both ends gets none. Each line shown is logged to exposure (path connection,
    slot = the record it stood under). Own read-only connection; a store without connections -> []. shortcut: scans every connection record, upgrade to an index at a few thousand."""
    import memrove_v3_exposure as ex
    rids = {str(r).removeprefix("rec:") for r in rids or ()}
    db = infer._ro(state)
    if db is None or not rids:
        return []
    try:
        conns = [json.loads(p) for (p,) in db.execute("SELECT payload FROM records WHERE json_extract(payload,'$.kind')=?", (KIND,))]
        out = []
        for c in sorted(conns, key=lambda c: str(c.get("recorded_at") or ""), reverse=True):
            ends = [x.partition("@") for x in c.get("bundle") or []]
            if len(ends) != 2 or not G.servable(c) or not rids & {e[0] for e in ends} or (ok and not ok(c["id"])):
                continue
            live, changed = _ends(db, c, ok)
            if live:
                how = " ".join(str(c.get("text") or "").split())
                out.append((c["id"], f"connection ({ends[0][0]} <-> {ends[1][0]}; by {c.get('agent') or 'agent'}): {how}"
                            + (CHANGED if changed else ""), next(iter(rids & {e[0] for e in ends}))))
        out = out[:cap]
    finally:
        db.close()
    for cid, _, rid in out:
        ex.log(state, "connection", [cid], rid, session)
    return [line for _, line, _ in out]


def terms(text):
    import memrove_v3_chatsearch as cs
    return {w for w in cs.WORD.findall(cs.fold(text or "")) if len(w) >= TERM_MIN and not w.isdigit()}


def candidates(state, rid, project, why, ok=None, n=CANDIDATES):
    """Up to `n` live lessons and rejected records of OTHER projects whose `why` (the mechanism) shares at least 2 distinctive terms with `why`: [(id, project, kind, text)], best first.
    A term is distinctive when few records of the pool carry it (document frequency <= max(2, 5% of the pool)). Code only; the agent judges, `connect` checks."""
    db = infer._ro(state)
    if db is None:
        return []
    try:
        pool = []
        for (p,) in db.execute("SELECT payload FROM records WHERE json_extract(payload,'$.kind') IN ('lesson','rejected')"):
            r = json.loads(p)
            if G.servable(r) and r.get("visibility") != "private" and r.get("why"):
                pool.append((r, terms(r["why"])))
    except sqlite3.Error:
        return []
    finally:
        db.close()
    df = {}
    for _, t in pool:
        for w in t:
            df[w] = df.get(w, 0) + 1
    cut, mine = max(2, math.ceil(0.05 * len(pool))), terms(why)
    scored = []
    for r, t in pool:
        proj = infer._proj(r)
        shared = {w for w in mine & t if df[w] <= cut}
        if r["id"] != rid and proj and proj != project and len(shared) >= SHARED_MIN and (not ok or ok(r["id"])):
            scored.append((len(shared), r))
    scored.sort(key=lambda x: str(x[1].get("valid_from") or ""), reverse=True)   # newer first, then (stable) more shared terms first
    scored.sort(key=lambda x: -x[0])
    return [(r["id"], infer._proj(r), r["kind"], " ".join(str(r.get("text") or "").split())[:160]) for _, r in scored[:n]]


def doctor(state, days=14, now=None):
    """One line: connections made in the last `days` days, and how many were later opened or cited in another session (an exposure row of another session on the connection,
    or another record resting on it)."""
    import memrove_v3_exposure as ex
    db = infer._ro(state)
    if db is None:
        return f"connections ({days}d): made 0, opened or cited in another session 0"
    try:
        cut = datetime.fromtimestamp((now or datetime.now().timestamp()) - days * 86400, timezone.utc).isoformat(timespec="seconds")
        made = [json.loads(p) for (p,) in db.execute("SELECT payload FROM records WHERE json_extract(payload,'$.kind')=?", (KIND,))]
        made = [c for c in made if str(c.get("recorded_at") or "") >= cut]
        later = 0
        for c in made:
            mine = ex.key(c.get("session"))
            try:
                seen = db.execute(f"SELECT 1 FROM exposure WHERE item_id=? AND session IS NOT NULL AND session IS NOT ? AND path IN ({','.join('?' * len(OPENED_AGAIN))}) LIMIT 1", (c["id"], mine, *OPENED_AGAIN)).fetchone()
            except sqlite3.OperationalError:   # no exposure table yet
                seen = None
            cited = db.execute("SELECT 1 FROM graph_edges WHERE dst=? AND type='rests_on' AND src!=? LIMIT 1", (c["id"], c["id"])).fetchone()
            later += bool(seen or cited)
    finally:
        db.close()
    return f"connections ({days}d): made {len(made)}, opened or cited in another session {later}"
