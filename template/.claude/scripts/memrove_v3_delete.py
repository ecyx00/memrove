"""`memrove delete`: take a record out of use, or erase it (Core.forget does the work; this adds the gates, the audit row and the undo).

tombstone  status deleted_by_user, valid_to set; reversible with --undo; its edges close, so what rests on it gets a `review:` line (graph._close_edges -> revise.walk_close).
hard       Core.forget(mode="hard"): text, derived copies and, later, backups. Owner data, cannot be undone: always needs the owner's quote.
Every run that changes something appends a `pending` row to `delete-audit.jsonl` in the state directory (ts, op, mode, actor, ids, why) BEFORE the change, then a marker row `{op, state: done|interrupted}`
after it; a kill between leaves `pending`, which --undo still honours when the record is a tombstone. `doctor` counts one entry per op."""
import contextlib
import fcntl
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

AUDIT = "delete-audit.jsonl"
KEYS = ("status", "valid_to", "invalid_recorded_at")   # what a tombstone changes in the payload; --undo puts these back


def _append(state, row):
    with open(Path(state) / AUDIT, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)   # released on close
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _begin(state, row):
    """The audit row, before the change. -> its op id (the key of the marker row `_end` appends)."""
    op = uuid.uuid4().hex[:12]
    _append(state, {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "op": op, "state": "pending", **row})
    return op


def _end(state, op, status, **extra):
    _append(state, {"op": op, "state": status, **extra})


def rows(state):
    """-> one dict per op, in order of first appearance, its marker rows folded in (state: pending | done | interrupted)."""
    p, ops = Path(state) / AUDIT, {}
    for line in (p.read_text(encoding="utf-8").splitlines() if p.exists() else []):
        if line.strip():
            r = json.loads(line)
            ops.setdefault(r["op"], {}).update(r)
    return list(ops.values())


def counts(state):
    """-> {by_mode, by_actor, by_state, line} for doctor."""
    r = rows(state)
    by = lambda k: {v: sum(1 for x in r if x.get(k) == v) for v in sorted({x.get(k) for x in r})}
    st = by("state")
    pend = [datetime.fromisoformat(x["ts"]) for x in r if x.get("state") == "pending"]
    age = int((datetime.now(timezone.utc) - min(pend)).total_seconds()) if pend else None   # a pending row of a dead process looks like a running one: its age says which
    return {"total": len(r), "by_mode": by("mode"), "by_actor": by("actor"), "by_state": st, "oldest_pending_age_s": age,
            "line": f"delete: {len(r)} audit rows; " + (", ".join(f"{m} {n}" for m, n in by("mode").items()) or "none") + "; by actor: " + (", ".join(f"{a} {n}" for a, n in by("actor").items()) or "none")
                    + "".join(f"; {n} {k}" for k, n in st.items() if k != "done") + (f"; oldest pending {age} s old" if age is not None else "")}


def _shares_span(texts, why, n=16):
    """Does `why` hold any run of n characters of an erased text (case and whitespace folded)? A text shorter than n counts when it is held whole (8+ characters)."""
    w, norm = " ".join(why.split()).casefold(), lambda t: " ".join(str(t).split()).casefold()
    for t in map(norm, texts):
        if len(t) >= 8 and (t in w if len(t) < n else any(t[i:i + n] in w for i in range(len(t) - n + 1))):
            return True
    return False


def run(core, state, args, actor, owner_ok):
    """args: id, why, hard, dry, undo, project, session. owner_ok: the owner's quote was found in the chat log. -> result dict. Raises ValueError (permanent: fix the command) or PermissionError."""
    import memrove_v3_access as access
    scope = {k: v for k, v in (("project", args.project), ("session", args.session)) if v}
    why = " ".join((args.why or "").split())
    if bool(args.id) == bool(scope):
        raise ValueError("delete needs one record id, or --project/--session with --hard --user --quote")
    if args.undo and (args.hard or scope or args.dry):
        raise ValueError("--undo restores one record's tombstone: no --hard, --dry or scope")
    if scope and not args.hard:
        raise ValueError("a scope delete (--project/--session) is only --hard (it needs --user --quote)")
    if not args.dry and not why and not args.undo:
        raise ValueError("delete needs --why \"<reason>\"")
    if not access.can_write(access.load(state), actor):
        raise PermissionError("access.json does not let this agent write; pass --agent or set MEMROVE_AGENT")
    if args.hard and not args.dry and not owner_ok:
        raise ValueError("--hard erases owner data and cannot be undone: it needs --user --quote \"<the owner's exact words>\", found in a user message of the chat log")
    with core.store._connect() as db:
        if scope:
            where = " AND ".join(f"json_extract(payload,'$.{k}')=?" for k in scope)
            raw = db.execute(f"SELECT id, payload FROM records WHERE {where}", list(scope.values())).fetchall()
        else:
            try:
                raw = [core._one(db, args.id)]
            except ValueError:
                if not args.hard or args.undo or args.dry:
                    raise
                t = args.id.removeprefix("rec:")
                if len(db.execute("SELECT DISTINCT id FROM forgotten WHERE id=? OR id LIKE ?", (t, t + "%")).fetchall()) != 1:
                    raise   # a typo or a short prefix is no resumed erase: refused before any audit row
                raw = []   # a hard erase that committed and then stopped: the row is gone, forget finds the id in `forgotten` and finishes the scan, vectors and backups
        if args.hard:
            raw = core._merged_from(db, raw)   # a merge stands for what it merged
        recs = [(i, json.loads(p)) for i, p in raw]
    if scope and not recs and args.hard and not args.dry and any(x["mode"] == "hard" and x["state"] in ("pending", "interrupted") and x.get("scope") == scope for x in rows(state)):
        pass   # a scope erase that committed and then stopped: its records are gone, forget (scope) finds the `forgotten` marks and finishes the scan, vectors and backups
    elif not recs and not (args.hard and args.id and not args.dry):
        raise ValueError("no record matches")
    ids = [i for i, _ in recs]
    if args.undo:
        return _undo(core, state, recs[0], actor, owner_ok, why)
    if args.dry:
        with core.store._connect() as db:
            n = {t: sum(db.execute(sql, (i,) * sql.count("?")).fetchone()[0] for i in ids)
                 for t, sql in (("records", "SELECT count(*) FROM records WHERE id=?"), ("events", "SELECT count(*) FROM events WHERE record_id=?"),
                                ("links", "SELECT count(*) FROM links WHERE src=? OR dst=?"), ("graph_edges", "SELECT count(*) FROM graph_edges WHERE src=? OR dst=?"))}
        return {"mode": "hard" if args.hard else "tombstone", "dry": True, "ids": ids, "would_delete": n, "also": "derived copies (chat log and import hiding, search rows, cards, vectors, wiki pages) and the older backups, by the worker"}
    if not args.hard:
        live = [(i, r) for i, r in recs if r.get("status") != "deleted_by_user"]
        if not live:
            return {"mode": "tombstone", "ids": ids, "already": True}
        if any(r.get("verified_by") == "user_quote" for _, r in live) and not owner_ok:
            raise ValueError("this record is the owner's own (verified_by user_quote): deleting it needs --user --quote \"<the owner's exact words>\", found in a user message of the chat log")
        rid, r0 = live[0]
        # `prior` and `rev0` here are the best guess for a run that is killed before its done marker; the done marker replaces them with the pre-image forget read in its own transaction
        op = _begin(state, {"mode": "tombstone", "actor": actor, "ids": [rid], "why": why, "owner": owner_ok, "prior": {rid: {k: r0[k] for k in KEYS if k in r0}}, "rev0": r0.get("revision")})
        marker = {}

        def tomb():
            with _pre_image(core, rid, marker):
                return core.forget(rid, "tombstone")
        return _do(state, op, tomb, marker)
    # the audit row must not keep the text it records the erasure of: why is withheld when it shares 16+ characters with it, or when the text is no longer known (a resumed erase)
    held = not recs or _shares_span([r.get("text") or "" for _, r in recs], why)
    op = _begin(state, {"mode": "hard", "actor": actor, "ids": ids or [args.id], "why": "[withheld: quotes the erased text, or the erase resumed]" if held else why, "owner": True, **({"scope": scope} if scope else {})})
    res = _do(state, op, lambda: core.forget(scope or args.id, "hard"))
    for x in rows(state):   # an earlier run of the same erase that stopped (interrupted: it raised; pending: it was killed): its rows are finished by this one
        if x["mode"] == "hard" and x["state"] in ("pending", "interrupted") and x["op"] != op and (set(x["ids"]) & set(res["ids"] + ids) or scope and x.get("scope") == scope):
            _end(state, x["op"], "done", by=op)
    return res


@contextlib.contextmanager
def _pre_image(core, rid, marker):
    """Fill `marker` with the record as the tombstone's own transaction read it (prior fields, and the revision the tombstone wrote), so a retire that lands between our read and the tombstone is in `prior`.
    shortcut: wraps the instance's `_tombstone`, which Core.forget calls with the row it read; Core.forget itself is unchanged. Upgrade: a pre-image in forget's result."""
    real = core.sync._tombstone

    def tombstone(db, i, payload):
        before = json.loads(payload)
        real(db, i, payload)
        if i == rid and before.get("status") != "deleted_by_user":
            marker["prior"] = {rid: {k: before[k] for k in KEYS if k in before}}
            marker["rev"] = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0]).get("revision")
    core.sync._tombstone = tombstone
    try:
        yield
    finally:
        del core.sync._tombstone


def _do(state, op, change, marker=None):
    try:
        res = change()
    except Exception as exc:   # the change may be half done (a hard erase after its commit): the row says so, a rerun finishes it
        _end(state, op, "interrupted", error=type(exc).__name__)
        raise
    _end(state, op, "done", **(marker or {}))
    return res


def _undo(core, state, rec, actor, owner_ok, why):
    rid, r = rec
    with core.store._connect() as db:
        last = (db.execute("SELECT event_type FROM events WHERE record_id=? ORDER BY sequence DESC LIMIT 1", (rid,)).fetchone() or [None])[0]

    def ours(x):   # is the record's current tombstone the one this delete-command row made? The revision says so: any later write (an undo, a retire, an owner's file delete) moved it on
        if x["mode"] != "tombstone" or rid not in x["ids"] or r.get("revision") is None:
            return False
        if x["state"] == "done":
            return x.get("rev") == r["revision"]
        return x["state"] == "pending" and x.get("rev0") is not None and r["revision"] == x["rev0"] + 1 and last == "deleted_by_user"   # killed before its done marker: the tombstone is the record's newest write (interrupted: forget raised, nothing was written)
    made = [x for x in rows(state) if ours(x)]
    if r.get("status") != "deleted_by_user" or not made:
        raise ValueError(f"{rid} has no delete-command tombstone to restore (a hard delete cannot be undone; a note the owner deleted stays deleted; a record changed since its delete stays as it is)")
    made = made[-1:]
    if made[-1].get("owner") and not owner_ok:
        raise ValueError("this tombstone was made with the owner's quote: restoring it needs --user --quote \"<the owner's exact words>\"")
    prior = made[-1]["prior"][rid]
    import memrove_v3_graph as graph
    op = _begin(state, {"mode": "undo", "actor": actor, "ids": [rid], "why": why, "owner": owner_ok})
    def restore():
        with core.store._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            cur = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])
            if cur.get("revision") != r["revision"] or cur.get("status") != "deleted_by_user":
                raise ValueError(f"{rid} changed while the undo was starting; run it again")
            for k in KEYS:
                cur.pop(k, None)
            cur.update(prior)
            cur["revision"] = cur.get("revision", 1) + 1
            body = json.dumps(cur, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            db.execute("UPDATE records SET payload=? WHERE id=?", (body, rid))
            db.execute("INSERT INTO events(event_type,record_id,revision,record) VALUES ('undelete',?,?,?)", (rid, cur["revision"], body))
            graph.ensure(db)
            return cur, graph.reopen_edges(db)   # the edges closed since (a global repair: it reopens what any servable record's close listed); review lines on what rests on it go (the read predicate sees a servable root)
    cur, reopened = _do(state, op, restore)
    return {"mode": "undo", "ids": [rid], "restored_status": cur.get("status"), "edges_reopened": reopened}
