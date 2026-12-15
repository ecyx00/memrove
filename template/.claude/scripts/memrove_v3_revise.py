"""Revision: when the basis of a record changes, the records that rest on it get a review row; nothing is retired or changed by code, and no model decides.

Root events (a root = the record a dependent rests on; the table is `review`, defined in memrove_v3_graph.SCHEMA):
  close     any close of the root (memrove_v3_graph._close_edges walks it): ref = record_closes.seq; the walk goes up to MAX_DEPTH hops through rests_on edges
  text      the root's text differs from the text when the link was made (review_basis): ref = text sha; one hop
  check     the root's executable check turned from ok to failing (state/check-results.json): ref = the `since` stamp; one hop
  reassess  the root carries a reassess tag (model-advised): ref = the tag's `by`; one hop, never walked further
Allowed edges: rests_on written by an agent, the owner or save-time code. near, model-typed and consulted edges never raise a row.
A row is resolved, never deleted: open -> kept (settle --keep, a barrier for that root event) | retired | revised | void (the walk no longer reaches it).
Whether a row prints is a read predicate (`_applies`), so a restored root makes the line vanish with no reopen hook."""
import hashlib
import json
import os
import re
import shlex
import sqlite3
import sys
import time
from pathlib import Path

import memrove_v3_graph as G

MAX_DEPTH = 5
ORIGINS = ("agent", "owner", "auto")   # rests_on origins the walk follows (auto = save-time code)
ORIGIN_SQL = ",".join(repr(o) for o in ORIGINS)
EDGE = f"type='rests_on' AND valid_to IS NULL AND coalesce(origin,'model') IN ({ORIGIN_SQL})"
READ = ("close", "text", "check", "reassess")
OPENED = ("show", "zoom", "why")   # exposure paths that mean "the session opened this record"
CAND_KINDS = ("decision", "rejected", "lesson", "preference")
WINDOW, CANDIDATES, DAY = 2 * 3600, 5, 86400
MARKER = "revise-scan.json"
SHOWN_CLOSE = ("superseded_by:", "status:rejected", "status:superseded", "reflect:reject")   # a close cause the read paths print; dropped_llm and retired are `why` only


def _row(db, rid):
    r = db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
    return json.loads(r[0]) if r else None


def premise_text(r):
    """The text a dependent rests on: the `text` field (the J1 job rewrites `rule`, a short name, so rule and quote stay out); a record without text (a papercut) has its four fields."""
    return str(r.get("text") or "") or " ".join(str(r.get(k) or "") for k in ("situation", "approach", "result", "why"))


def sha_of(r):
    return hashlib.sha256(" ".join(premise_text(r).split()).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- the walk
def _deps(db, node):
    return [s for (s,) in db.execute(f"SELECT src FROM graph_edges WHERE dst=? AND {EDGE}", (node,))]


def _logged(db, root, hit):
    """The dependents a close's logged edges name: rests_on edges into the root whose origin is still an allowed one."""
    out = []
    for src, dst, type in hit:
        if dst == root and type == "rests_on" and src != root:
            row = db.execute("SELECT origin FROM graph_edges WHERE src=? AND dst=? AND type='rests_on'", (src, root)).fetchone()
            if row and (row[0] or "model") in ORIGINS:
                out.append(src)
    return out


def reach(db, first, root, barriers=(), deep=True):
    """-> {rid: [depth, via, truncated]}: reverse reachability from the root, `first` = its direct dependents. Each node once (cycles end), a barrier is reached but not expanded,
    a node at MAX_DEPTH that still has dependents is marked truncated (the scan continues from it). deep=False: direct dependents only."""
    found, seen, layer, depth = {}, {root}, [(s, root) for s in dict.fromkeys(first) if s != root], 1
    while layer:
        nxt = []
        for node, via in layer:
            if node in seen:
                continue
            seen.add(node)
            found[node] = [depth, via, 0]
            if node in barriers or not deep:
                continue
            more = [d for d in _deps(db, node) if d not in seen]
            if depth >= MAX_DEPTH:
                found[node][2] = int(bool(more))
            else:
                nxt += [(d, node) for d in more]
        layer, depth = nxt, depth + 1
    return found


def reconcile(db, root, kind, ref, first, deep=True):
    """Make the rows of one root event equal the walk: missing rows open, a void one the walk reaches again reopens, an open one it no longer reaches goes void. kept, retired and
    revised rows stay (a kept row is a barrier). Idempotent. -> rows opened"""
    rows = dict(db.execute("SELECT rid, state FROM review WHERE root=? AND kind=? AND ref=?", (root, kind, ref)))
    found, ts, n = reach(db, first, root, {r for r, s in rows.items() if s == "kept"}, deep), G.now(), 0
    for rid, (depth, via, trunc) in found.items():
        if rid not in rows:
            db.execute("INSERT INTO review(rid,root,kind,ref,depth,via,truncated,ts) VALUES (?,?,?,?,?,?,?,?)", (rid, root, kind, ref, depth, via, trunc, ts))
            n += 1
        elif rows[rid] in ("void", "open"):
            db.execute("UPDATE review SET state='open', depth=?, via=?, truncated=?, resolved_at=NULL WHERE rid=? AND root=? AND kind=? AND ref=?", (depth, via, trunc, rid, root, kind, ref))
    for rid, st in rows.items():
        if st == "open" and rid not in found:
            db.execute("UPDATE review SET state='void', resolved_at=? WHERE rid=? AND root=? AND kind=? AND ref=?", (ts, rid, root, kind, ref))
    return n


def _first_of(db, root, kind, ref):
    if kind == "close":
        row = db.execute("SELECT edges FROM record_closes WHERE seq=?", (ref,)).fetchone()
        # the edges logged at the close plus the open ones made since: reconcile voids every open row of the root that `first` misses
        return list(dict.fromkeys((_logged(db, root, json.loads(row[0])) if row else []) + _deps(db, root)))
    if kind == "text":   # as text_step: only a dependent that linked to the older text; one linked after the edit rests on the new text
        return [s for s in _deps(db, root) if _basis(db, s, root) != ref]
    return _deps(db, root)


def walk_close(db, root, seq, hit):
    """Called by graph._close_edges inside the closer's transaction (savepoint): the dependents of the closed root get rows keyed by this close's seq."""
    first = _logged(db, root, hit)
    if first:
        reconcile(db, root, "close", str(seq), first)
    db.execute("INSERT OR IGNORE INTO review_seen VALUES (?)", (seq,))


def _savepoint(db, name, fn, *a):
    """fn(db, *a) in a savepoint; a failure rolls back only that and is printed (retryable: the scan runs the step again). -> fn's result, or None"""
    try:
        db.execute(f"SAVEPOINT {name}")
        try:
            return fn(db, *a)
        except BaseException:
            db.execute(f"ROLLBACK TO {name}")
            raise
        finally:
            db.execute(f"RELEASE {name}")
    except Exception as exc:
        print(f"memrove: review step {name} failed ({type(exc).__name__}: {exc}); the next scan retries it", file=sys.stderr)
        return None


# ---------------------------------------------------------------- root events other than a close
def _basis(db, src, root):
    """The premise text sha when `src` was linked to `root`; a link older than the table gets the root's text as of src's first save (events)."""
    row = db.execute("SELECT sha FROM review_basis WHERE rid=? AND root=?", (src, root)).fetchone()
    if row:
        return row[0]
    sha = _sha_at_link(db, src, root)
    db.execute("INSERT OR IGNORE INTO review_basis(rid,root,sha) VALUES (?,?,?)", (src, root, sha))
    return sha


def _sha_at_link(db, src, root):
    ev = db.execute("SELECT record FROM events WHERE record_id=? AND sequence <= (SELECT min(sequence) FROM events WHERE record_id=?) ORDER BY sequence DESC LIMIT 1", (root, src)).fetchone() \
        or db.execute("SELECT record FROM events WHERE record_id=? ORDER BY sequence LIMIT 1", (root,)).fetchone()
    return sha_of(json.loads(ev[0])) if ev else sha_of(_row(db, root))


def rebase_shas(db):
    """One-shot at the upgrade that made the premise sha cover `text` (graph.migrate adds review_basis.sha_v, then calls this): every stored basis is re-hashed with the new rule.
    A basis equal to the old-rule sha of the root's current text means the text was unchanged since the link: it becomes the new-rule sha of the current text, so the upgrade opens no row.
    Any other basis was already a changed one (or has no current root text): it is re-derived from the events as _basis does. -> rows rewritten"""
    n = 0
    for src, root, sha in db.execute("SELECT rid, root, sha FROM review_basis").fetchall():
        rec = _row(db, root)
        if rec is None:
            continue
        old = " ".join((G.record_text(rec) or " ".join(str(rec.get(k) or "") for k in ("situation", "approach", "result", "why"))).split())
        new = sha_of(rec) if hashlib.sha256(old.encode()).hexdigest()[:16] == sha else _sha_at_link(db, src, root)
        db.execute("UPDATE review_basis SET sha=? WHERE rid=? AND root=?", (new, src, root))
        n += 1
    return n


def text_step(db, roots=None):
    """A root whose text now differs from the text a dependent linked to: one hop, ref = the new sha. A text edited back voids the row. -> rows opened"""
    q = f"SELECT DISTINCT dst FROM graph_edges WHERE {EDGE}"
    todo = [r for (r,) in db.execute(q)] if roots is None else [r for r in roots if db.execute(f"SELECT 1 FROM graph_edges WHERE dst=? AND {EDGE}", (r,)).fetchone()]
    n = 0
    for root in todo:
        rec = _row(db, root)
        if not rec or not G.servable(rec):
            continue
        cur = sha_of(rec)
        changed = [s for s in _deps(db, root) if _basis(db, s, root) != cur]
        db.execute("UPDATE review SET state='void', resolved_at=? WHERE root=? AND kind='text' AND state='open' AND ref!=?", (G.now(), root, cur))
        if changed:
            n += reconcile(db, root, "text", cur, changed, deep=False)
    return n


def reassess_step(db, roots=None):
    """A root with a reassess tag (model-advised): its direct dependents, ref = the tag's `by`. -> rows opened"""
    where, args = ("", ()) if roots is None else (f" AND id IN ({','.join('?' * len(roots))})", tuple(roots))
    n = 0
    for root, by in db.execute(f"SELECT id, json_extract(payload,'$.reassess.by') FROM records WHERE json_extract(payload,'$.reassess.by') IS NOT NULL{where}", args).fetchall():
        rec = _row(db, root)
        if G.servable(rec) and (deps := _deps(db, root)):
            n += reconcile(db, root, "reassess", str(by), deps, deep=False)
    return n


def sync_checks(db, cache):
    """Checks that fail now (cache = check-results.json): one hop, ref = the `since` stamp of the failure; a check that passes again voids its rows. -> rows opened"""
    failing = {rid: v for rid, v in cache.items() if v.get("ok") is False}   # ok None = the run timed out: unknown, not a failure
    n = 0
    for rid, v in failing.items():
        rec = _row(db, rid)
        if rec and G.servable(rec) and (deps := _deps(db, rid)):
            ref = str(v.get("since") or v.get("at") or 0)
            db.execute("UPDATE review SET state='void', resolved_at=? WHERE root=? AND kind='check' AND state='open' AND ref!=?", (G.now(), rid, ref))   # a new stamp is the same failure, not a second one
            n += reconcile(db, rid, "check", ref, deps, deep=False)
    marks = ",".join("?" * len(failing))
    db.execute("UPDATE review SET state='void', resolved_at=? WHERE kind='check' AND state='open'" + (f" AND root NOT IN ({marks})" if failing else ""), (G.now(), *failing))
    return n


def on_update(db, node, changes):
    """update_record's hook: a changed premise text or a new reassess tag raises its rows at once (the scan catches an edit that reached the store another way)."""
    if any(k in changes for k in ("text", "situation", "approach", "result", "why")):   # the fields premise_text covers
        _savepoint(db, "revise_text", text_step, [node])
        import memrove_v3_propose as propose
        propose.void_premise(db, node)   # an open T3 proposal built on this premise is void at once
    if "reassess" in changes:
        _savepoint(db, "revise_reassess", reassess_step, [node])


def on_link(db, new, old):
    """A rests_on link was written: remember the premise text it rests on; a premise that is already closed gets its row at once (a link to a dead root is never walked otherwise)."""
    rec = _row(db, old)
    if rec is None:
        return
    db.execute("INSERT OR REPLACE INTO review_basis(rid,root,sha) VALUES (?,?,?)", (new, old, sha_of(rec)))
    if not G.servable(rec):
        last = db.execute("SELECT max(seq) FROM record_closes WHERE rid=?", (old,)).fetchone()[0]
        reconcile(db, old, "close", str(last or 0), _first_of(db, old, "close", str(last or 0)) + [new])


# ---------------------------------------------------------------- answers
def keep(db, rid, root, why):
    """settle <rid> <root> --keep: the owner or an agent says the record still holds. The row answers that root event only; downstream rows reached only through it clear."""
    if not (why or "").strip():
        raise ValueError("--keep needs --why-link: why the record still holds")
    rows = db.execute("SELECT kind, ref FROM review WHERE rid=? AND root=? AND state='open'", (rid, root)).fetchall()
    if not rows:
        raise ValueError(f"{rid} has no open review on {root}")
    db.execute("UPDATE review SET state='kept', why=?, resolved_at=? WHERE rid=? AND root=? AND state='open'", (" ".join(why.split())[:200], G.now(), rid, root))
    for kind, ref in rows:
        reconcile(db, root, kind, ref, _first_of(db, root, kind, ref), deep=kind == "close")


def unkeep(db, rid, root):
    """settle --undo of a keep. -> True when there was a kept row"""
    rows = db.execute("SELECT kind, ref FROM review WHERE rid=? AND root=? AND state='kept'", (rid, root)).fetchall()
    if not rows:
        return False
    db.execute("UPDATE review SET state='open', why=NULL, resolved_at=NULL WHERE rid=? AND root=? AND state='kept'", (rid, root))
    for kind, ref in rows:
        reconcile(db, root, kind, ref, _first_of(db, root, kind, ref), deep=kind == "close")
    return True


def has_open(db, rid, root):
    return db.execute("SELECT 1 FROM review WHERE rid=? AND root=? AND state='open'", (rid, root)).fetchone() is not None


def resolve_closed(db, rid):
    """A reviewed record that closed itself: its open rows end as revised (a replacer exists) or retired."""
    rec = _row(db, rid)
    if rec and not G.servable(rec):
        db.execute("UPDATE review SET state=?, resolved_at=? WHERE rid=? AND state='open'", ("revised" if G.as_list(rec.get("superseded_by")) else "retired", G.now(), rid))


# ---------------------------------------------------------------- read side
def _applies(db, rid, root, kind, ref):
    """-> (applies, label, shown): does the row describe the root now, the cause words, and whether a read path prints it (a retired or dropped root: `why` only)."""
    rec = _row(db, root)
    if rec is None:   # a hard forget deleted the root: only the close row drop_record wrote (ref '0') says so; a text/check/reassess row of a root that left the store (a source file gone, it may come back) goes void
        return (True, "removed", True) if kind == "close" and ref == "0" else (False, None, False)
    if kind == "close":
        if G.servable(rec):
            return False, None, False
        row = db.execute("SELECT seq, cause FROM record_closes WHERE rid=? ORDER BY seq DESC LIMIT 1", (root,)).fetchone()
        if str(row[0] if row else 0) != ref:
            return False, None, False
        cause = row[1] if row else G.cause_of(rec)
        if rec.get("status") == "deleted_by_user":
            return True, "removed", True
        return True, cause, cause.startswith(SHOWN_CLOSE)
    if not G.servable(rec):
        return False, None, False
    if kind == "text":
        return sha_of(rec) == ref, "text changed", True
    if kind == "check":
        return True, "check failing", True
    by = (rec.get("reassess") or {}).get("by")
    return str(by) == ref, f"weakened by {by}: {(rec.get('reassess') or {}).get('reason', '')}".rstrip(": "), True


def _cause_words(label, ok):
    if label.startswith("superseded_by:"):
        ids = [i for i in label.split(":", 1)[1].split(",") if not ok or ok(i)]
        return "superseded" + (f" by {', '.join(ids)}" if ids else "")
    return {"status:rejected": "rejected", "status:superseded": "superseded", "reflect:reject": "rejected by verdict"}.get(label, label.removeprefix("status:"))


def line(db, rid, ok=None):
    """The review line of a record, or ''. Only a servable record prints one; a root the reader may not see prints nothing, a removed root prints without id or cause.
    One fragment, `+N more` when several roots (`memrove why` lists all)."""
    try:
        rows = db.execute("SELECT root, kind, ref FROM review WHERE rid=? AND state='open' ORDER BY (kind='close') DESC, depth, ts", (rid,)).fetchall()
        rec = _row(db, rid) if rows else None
        if not rows or not rec or not G.servable(rec):
            return ""
        frags = []
        for root, kind, ref in rows:
            applies, label, shown = _applies(db, rid, root, kind, ref)
            if not applies or not shown:
                continue
            if label == "removed":
                if "removed" not in frags:   # several rows of one deleted root are one fragment
                    frags.append("removed")
            elif ok and not ok(root):
                continue
            elif kind == "close":
                frags.append(f"rests on {root} (closed: {_cause_words(label, ok)}) - settle {rid} {root} --keep | --retire, or save a replacement")
            elif kind == "reassess":
                frags.append(f"(model-advised) rests on {root}, {label} - settle {rid} {root} --keep | --retire, or save a replacement")
            else:
                frags.append(f"rests on {root} ({label}) - settle {rid} {root} --keep | --retire, or save a replacement")
        if not frags:
            return ""
        head = "review: its basis was removed - see memrove why " + rid if frags[0] == "removed" else "review: " + frags[0]
        return head + (f" (+{len(frags) - 1} more: memrove why {rid})" if len(frags) > 1 else "")
    except sqlite3.Error:   # a store from before the review tables
        return ""


def flags(state, rids, ok=None):
    """{rid: review line} for the records that have one; its own read-only connection; any trouble -> {} (a flag never costs a read)."""
    path = Path(state) / "memory.sqlite3"
    rids = [str(r).removeprefix("rec:") for r in rids]
    if not rids or not path.is_file():
        return {}
    try:
        db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=1)
        try:
            return {r: l for r in dict.fromkeys(rids) if (l := line(db, r, ok))}
        finally:
            db.close()
    except sqlite3.Error:
        return {}


def all_lines(db, rid, ok=None):
    """Every open row of a record as a line, for `memrove why` (ids the reader may see)."""
    out = []
    try:
        for root, kind, ref in db.execute("SELECT root, kind, ref FROM review WHERE rid=? AND state='open' ORDER BY (kind='close') DESC, depth, ts", (rid,)).fetchall():
            applies, label, _ = _applies(db, rid, root, kind, ref)
            if applies and label and label != "removed" and (not ok or ok(root)):
                out.append(f"review: rests on {root} ({'closed: ' + _cause_words(label, ok) if kind == 'close' else label}) - settle {rid} {root} --keep | --retire, or save a replacement")
    except sqlite3.Error:
        pass
    return out


def open_for_project(db, project, ok=None):
    """Ids of the project's servable records that print a review line (the card's `basis changed` group)."""
    try:
        ids = [r for (r,) in db.execute("SELECT DISTINCT v.rid FROM review v CROSS JOIN records r ON r.id=v.rid WHERE v.state='open' AND json_extract(r.payload,'$.project')=? ORDER BY v.rid", (project,))]
    except sqlite3.Error:
        return []
    return [i for i in ids if line(db, i, ok)]


def start_line(state, project, ids_max=5):
    """SessionStart line for the local reader: 'N under review in <project>: ids (memrove why <id>)'; '' when none. Own read-only connection; any trouble -> ''."""
    path = Path(state) / "memory.sqlite3"
    if not project or not path.is_file():
        return ""
    try:
        db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=1)
        try:
            ids = open_for_project(db, project)
        finally:
            db.close()
    except sqlite3.Error:
        return ""
    return f"{len(ids)} under review in {project}: {' '.join(ids[:ids_max])}{' ...' if len(ids) > ids_max else ''} (memrove why <id>)\n" if ids else ""


# ---------------------------------------------------------------- capture
def candidates(state, session, now=None):
    """Records this session opened (show, zoom, why) in the 2 h before now, newest first, servable, a kind a decision can rest on; at most CANDIDATES. -> [(id, kind, title)]"""
    path = Path(state) / "memory.sqlite3"
    if not session or not path.is_file():
        return []
    import memrove_v3_exposure as ex
    since = (now or time.time()) - WINDOW
    try:
        db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)
        try:
            ids = [r[0] for r in db.execute(f"SELECT item_id FROM exposure WHERE session=? AND path IN ({','.join('?' * len(OPENED))}) AND ts>=? GROUP BY item_id ORDER BY max(ts) DESC",
                                            (ex.key(session), *OPENED, since))]
            out = []
            for i in ids:
                rec = _row(db, i.removeprefix("rec:"))
                if rec and G.servable(rec) and rec.get("kind") in CAND_KINDS:
                    out.append((rec["id"], rec["kind"], G.first_sentence(G.record_text(rec) or rec.get("title") or "", 70)))
                if len(out) == CANDIDATES:
                    break
            return out
        finally:
            db.close()
    except sqlite3.Error:   # no exposure table yet: nothing was opened that code knows of
        return []


def refusal(args, cands):
    """The text of a refused save: why, the candidates and the full command (with the record's text) to run again with an answer."""
    flags_ = [("--kind", args.kind), ("--why", args.why), ("--project", args.project), ("--session", args.session), ("--span", args.span), ("--check", args.check), ("--scope", args.scope),
              ("--topic", args.topic), ("--trigger", args.trigger), ("--trigger-cwd", args.trigger_cwd)]
    cmd = ["memrove", "remember", shlex.quote(args.text)]
    cmd += [f"{f} {shlex.quote(str(v))}" for f, v in flags_ if v not in (None, "")]
    if args.user:
        cmd += ["--user", f"--quote {shlex.quote(str(args.quote))}"]
    if args.from_msg is not None:
        cmd.append(f"--from {args.from_msg}")
    cmd += [f"--trigger-tool {shlex.quote(t)}" for t in args.trigger_tool] + (["--trigger-deny"] if args.trigger_deny else []) + ([f"--cwd {shlex.quote(args.cwd)}"] if args.cwd != "." else [])
    base = " ".join(cmd)
    listed = "\n".join(f"  {i}  {k}  {t}" for i, k, t in cands)
    first = cands[0][0]
    return (f"memrove: not saved yet. This {args.kind} follows {len(cands)} record{'s' if len(cands) > 1 else ''} this session opened in the last 2 hours:\n{listed}\n"
            "Say what it rests on, or that it replaces one, and run it again (the text below is kept):\n"
            f"  rests on one:     {base} --rests-on {first} --why-link \"<why it builds on it>\"\n"
            f"  replaces one:     {base} --replaces {first}\n"
            f"  rests on nothing: {base} --rests-on none")


# ---------------------------------------------------------------- the scan
def _due(state, now):
    try:
        return not 0 <= now - float(json.loads((Path(state) / MARKER).read_text(encoding="utf-8"))["at"]) < DAY
    except (OSError, ValueError, KeyError, TypeError):
        return True   # no marker, a torn one or one from the future: due


def scan(engine, state, now=None, force=False):
    """The repair and backfill pass, idempotent, at most once a day (marker state/revise-scan.json, written after a pass with no failed step). Runs from the worker drain and from the
    nightly `memrove reflect --apply`: walks every record_closes row no walk saw, raises text / reassess / check rows, voids rows the root no longer backs, resolves rows of records that
    closed themselves. -> counts, or None when not due. A failed step is printed and raised after the others ran; the marker then stays unwritten."""
    state, now = Path(state), now or time.time()
    if not force and not _due(state, now):
        return None
    out, errors = {"closes": 0, "rows": 0, "text": 0, "reassess": 0, "check": 0, "void": 0, "resolved": 0, "proposals": 0}, []
    with engine.store._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        G.ensure(db)

        def step(name, fn, *a):
            r = _savepoint(db, "revise_" + name, fn, *a)
            if r is None:
                errors.append(name)
            return r or 0
        out["closes"] = step("closes", _closes)
        out["text"] = step("text", text_step)
        out["reassess"] = step("reassess", reassess_step)
        try:
            cache = json.loads((state / "check-results.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = None   # no cache yet: no check state to compare
        if cache is not None:
            out["check"] = step("check", sync_checks, cache)
        out["void"] = step("void", _void_stale)
        out["resolved"] = step("resolved", _resolve_all)
        out["proposals"] = step("proposals", _reap_proposals)
        out["rows"] = db.execute("SELECT count(*) FROM review WHERE state='open'").fetchone()[0]
    if errors:
        raise RuntimeError("revise scan: step failed: " + ", ".join(errors))
    tmp = state / f"{MARKER}.{os.getpid()}.{time.time_ns()}.tmp"   # unique per call: two scans never share a temp file
    tmp.write_text(json.dumps({"at": now, **out}), encoding="utf-8")
    tmp.replace(state / MARKER)
    return out


def _closes(db):
    n = 0
    for seq, rid, edges in db.execute("SELECT seq, rid, edges FROM record_closes WHERE seq NOT IN (SELECT seq FROM review_seen) ORDER BY seq").fetchall():
        walk_close(db, rid, seq, json.loads(edges))
        n += 1
    # a row cut at MAX_DEPTH continues from its node: the walk of that root event runs again (reconcile is idempotent)
    for root, kind, ref in db.execute("SELECT DISTINCT root, kind, ref FROM review WHERE truncated=1 AND state='open' AND root IN (SELECT id FROM records)").fetchall():
        reconcile(db, root, kind, ref, _first_of(db, root, kind, ref), deep=kind == "close")
    return n


def _void_stale(db):
    n = 0
    for rid, root, kind, ref in db.execute("SELECT rid, root, kind, ref FROM review WHERE state='open'").fetchall():
        if _row(db, rid) is None or not _applies(db, rid, root, kind, ref)[0]:   # a dependent deleted itself has nothing left to review
            db.execute("UPDATE review SET state='void', resolved_at=? WHERE rid=? AND root=? AND kind=? AND ref=?", (G.now(), rid, root, kind, ref))
            n += 1
    return n


def _reap_proposals(db):
    """T3 upkeep (memrove_v3_propose.reap): proposals past 14 days expire, ones whose premise changed or closed are deleted. -> number touched"""
    import memrove_v3_propose as propose
    r = propose.reap(db)
    return r["void"] + r["expired"]


def _resolve_all(db):
    before = db.execute("SELECT count(*) FROM review WHERE state='open'").fetchone()[0]
    for (rid,) in db.execute("SELECT DISTINCT rid FROM review WHERE state='open'").fetchall():
        resolve_closed(db, rid)
    return before - db.execute("SELECT count(*) FROM review WHERE state='open'").fetchone()[0]
