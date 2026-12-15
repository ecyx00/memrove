#!/usr/bin/env python3
"""One-time reopen of records a background model closed (design docs/state/2026-12-14-model-written-memory-design.md, builder-check 6, state-audit fix 10).

A record is reopened when its author is an agent or the owner (source_system in AGENT_SOURCES, or verified_by user_quote) and the LATEST close in its event history is a
model's: J1 or the lesson judge (status dropped_llm), reflect stale (valid_to + reflect.verdict stale), reflect merge (valid_to + superseded_by a merged record).
A record whose latest close is anything else (an agent set valid_to later, decay retired it, a revise) stays closed; so does a record Haiku itself wrote (verified_by llm).
The old verdict stays on the record in its advice field (j1_proposal, lesson_proposal, reflect_proposal). A merge is undone whole: all its predecessors must qualify, then the
merged record is marked stale (the existing give_back state) so the pair is not served twice.

Default is --dry: counts only, store opened read-only, nothing written. --apply needs --backup-dir (an empty or missing path): it backs up vault + state first
(memrove_v3_backup.backup), then holds the store write lock (BEGIN IMMEDIATE) for the whole pass and appends every reopened id to <state>/reopen-model-closed.jsonl.
Usage: reopen_model_closed.py --vault V --state S [--apply --backup-dir DIR]"""
import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "template/.claude/scripts"))
from memrove_v3_graph import as_list  # noqa: E402
from memrove_v3_kinds import NON_SERVABLE  # noqa: E402
from memrove_v3_trust import AGENT_SOURCES  # noqa: E402

LOG = "reopen-model-closed.jsonl"


def _closed(r):
    return bool(r.get("valid_to")) or (r.get("status") or "") in NON_SERVABLE


def author_ok(r):
    return r.get("source_system") in AGENT_SOURCES or r.get("verified_by") == "user_quote"


def latest_close(db, rid):
    """-> (record before, record after) of the newest event that moved status or valid_to into a closed state, or None."""
    prev, last = None, None
    for (body,) in db.execute("SELECT record FROM events WHERE record_id=? ORDER BY sequence", (rid,)):
        r = json.loads(body)
        if prev is not None and (r.get("status") or "", r.get("valid_to") or "") != (prev.get("status") or "", prev.get("valid_to") or "") and _closed(r):
            last = (prev, r)
        prev = r
    return last


def close_kind(db, before, after):
    """Who closed: 'j1' | 'lesson_judge' | 'reflect_stale' | 'reflect_merge', or None for any other closer."""
    if after.get("status") == "dropped_llm" and before.get("status") != "dropped_llm" and (after.get("valid_to") or "") == (before.get("valid_to") or ""):
        return "lesson_judge" if after.get("kind") == "lesson" else "j1"
    if after.get("valid_to") and after.get("valid_to") != before.get("valid_to"):
        if (after.get("reflect") or {}).get("verdict") == "stale" and (before.get("reflect") or {}).get("verdict") != "stale":
            return "reflect_stale"
        by = as_list(after.get("superseded_by"))
        if by and all(_merged(db, m) is not None for m in by):
            return "reflect_merge"
    return None


def _merged(db, mid):
    row = db.execute("SELECT payload FROM records WHERE id=?", (mid,)).fetchone()
    m = json.loads(row[0]) if row else {}
    return m if (m.get("reflect") or {}).get("verdict") == "merged" else None


def plan(db):
    """-> (changes {id: (kind, record, change)}, stale_merges {merged id: payload}, counts). Reads only."""
    n = {"candidates": 0, "skipped_not_agent_or_owner": 0, "skipped_latest_close_not_model": 0, "skipped_partial_merge": 0}
    found = {}
    for rid, body in db.execute("SELECT id, payload FROM records WHERE json_extract(payload,'$.status')='dropped_llm' OR coalesce(json_extract(payload,'$.valid_to'),'')!=''").fetchall():
        r = json.loads(body)
        if not (r.get("status") == "dropped_llm" or (r.get("reflect") or {}).get("verdict") == "stale" or as_list(r.get("superseded_by"))):
            continue
        n["candidates"] += 1
        if not author_ok(r):
            n["skipped_not_agent_or_owner"] += 1
            continue
        lc = latest_close(db, rid)
        kind = close_kind(db, *lc) if lc else None
        if kind is None:
            n["skipped_latest_close_not_model"] += 1
            continue
        before, after = lc
        if kind in ("j1", "lesson_judge"):
            back = before.get("status") if (before.get("status") or "") not in NON_SERVABLE and before.get("status") else "active"
            advice = {"lesson_proposal": "not_reusable"} if kind == "lesson_judge" else {"j1_proposal": "not_standing_rule"}
            change = {"status": back, **{k: v for k, v in advice.items() if not r.get(k)}}
        elif kind == "reflect_stale":
            change = {"valid_to": None, "invalid_recorded_at": None, "reflect": None,
                      "reflect_proposal": {k: v for k, v in (r.get("reflect") or {}).items() if k in ("day", "verdict")}}   # no quote, no why: they hold chat text a forget would have to chase
        else:
            by = as_list(r.get("superseded_by"))
            change = {"valid_to": None, "invalid_recorded_at": None, "superseded_by": [], "reflect_proposal": {"verdict": "duplicates", "merge": by, "reopened": True}}
        found[rid] = (kind, r, change)
    merges, eligible = {}, {rid for rid, v in found.items() if v[0] == "reflect_merge"}   # a merge is undone whole: every predecessor must qualify, or none is reopened
    for rid in sorted(eligible):
        ms = {mid: _merged(db, mid) for mid in as_list(found[rid][1].get("superseded_by"))}
        if all(set((m.get("reflect") or {}).get("from") or []) <= eligible for m in ms.values()):
            merges.update(ms)
        else:
            del found[rid]
            n["skipped_partial_merge"] += 1
    n["to_reopen"] = {k: sum(1 for v in found.values() if v[0] == k) for k in ("j1", "lesson_judge", "reflect_stale", "reflect_merge")}
    n["merged_records_marked_stale"] = len(merges)
    return found, merges, n


def _log(path, rows):
    """Append rows to the id log and fsync, so they are on disk before the caller goes on."""
    with path.open("a", encoding="utf-8") as f:
        f.write("".join(json.dumps(row) + "\n" for row in rows))
        f.flush()
        os.fsync(f.fileno())


def apply(engine, log=None):
    """The store pass under one BEGIN IMMEDIATE: plan, the changes (one SAVEPOINT per record: a record that cannot be written is skipped and counted, the rest go on),
    the edges of the reopened records (graph.reopen_edges), and, before the commit, a `pending` line per reopened id in `log` (fsynced; a log that cannot be written
    rolls the pass back, so no reopened id is ever unlogged). After the commit, store first (the order stale.give_back uses), the vault files lose their close lines
    (a merge gets its stale status), then a `done` line. A pass killed between commit and `done` leaves its pending lines: those ids are reopened.
    -> ([(id, close kind)], counts, [(id, why)] skipped)"""
    import memrove_v3_graph as graph
    from memrove_v3_projections import update_record
    done, files, skipped, pass_id = [], [], [], f"{int(time.time())}-{os.getpid()}"
    with engine.store._connect() as db:
        db.execute("BEGIN IMMEDIATE")   # the store write lock: the plan is read inside it, so a concurrent writer's change is not overwritten
        found, merges, counts = plan(db)
        for rid, (kind, r, change) in found.items():
            db.execute("SAVEPOINT reopen_one")
            try:
                ok = update_record(engine, rid, change, db=db, expect={k: r.get(k) for k in ("revision", "status", "valid_to")})
            except (ValueError, OSError) as e:   # permanent for this record (its source file is gone or outside the vault): skip it, keep the rest; the next run meets it again
                db.execute("ROLLBACK TO reopen_one")
                skipped.append((rid, f"{type(e).__name__}: {e}"))
                ok = False
            db.execute("RELEASE reopen_one")
            if ok:
                done.append((rid, kind))
                if "valid_to" in change:   # the close lines of the vault file go too, or a store rebuilt from the vault closes it again
                    files.append((rid, {**r, **change}, r.get("source_sha256"), (), ("valid_to", "invalid_recorded_at", "superseded_by")))
        for mid, m in merges.items():
            if m.get("status") == "active":
                change = {"status": "stale", "stale_why": ["predecessors reopened (model closes undone)"]}
                db.execute("SAVEPOINT reopen_one")
                try:
                    ok = update_record(engine, mid, change, db=db, expect={k: m.get(k) for k in ("revision", "status", "valid_to")})
                except (ValueError, OSError) as e:
                    db.execute("ROLLBACK TO reopen_one")
                    skipped.append((mid, f"{type(e).__name__}: {e}"))
                    ok = False
                db.execute("RELEASE reopen_one")
                if ok:   # the status goes into the file too, or a store rebuilt from the vault serves the merge and closes its predecessors again
                    files.append((mid, {**m, **change}, m.get("source_sha256"), ("status",), ()))
        graph.ensure(db)
        graph.reopen_edges(db)
        counts["skipped_no_file"] = len(skipped)
        if log is not None and done:
            _log(log, [{"ts": time.time(), "pass": pass_id, "state": "pending", "id": rid, "close": kind} for rid, kind in done])
    for rid, moved, sha, keys, drop in files:
        engine.fields_to_file(moved, keys, drop=drop)
        if moved.get("source_sha256") != sha:
            update_record(engine, rid, {"source_sha256": moved["source_sha256"]})   # a crash before this leaves the new file read as a hand edit by the next sync: harmless
    if log is not None and done:
        _log(log, [{"ts": time.time(), "pass": pass_id, "state": "done", "n": len(done)}])
    return done, counts, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vault", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--apply", action="store_true", help="reopen (default: --dry, counts only)")
    ap.add_argument("--dry", action="store_true", help="the default; counts only")
    ap.add_argument("--backup-dir", help="with --apply: empty or missing directory for the backup taken first")
    args = ap.parse_args(argv)
    if args.apply and args.dry:
        ap.error("--apply and --dry exclude each other")
    state = Path(args.state)
    if not args.apply:
        db = sqlite3.connect(f"file:{(state / 'memory.sqlite3').resolve()}?mode=ro", uri=True, timeout=10)
        try:
            counts = plan(db)[2]
        finally:
            db.close()
        print(json.dumps({"dry": True, **counts}, ensure_ascii=False))
        return 0
    if not args.backup_dir:
        ap.error("--apply needs --backup-dir")
    import memrove_v3_backup as backup
    from memrove_v3_sync import SyncEngine
    bk = backup.backup(args.vault, args.state, args.backup_dir)
    engine = SyncEngine(Path(args.vault), state)
    done, counts, skipped = apply(engine, state / LOG)
    print(json.dumps({"dry": False, "backup": bk["dest"], "planned": counts, "reopened": len(done), "backup_missing_files": len(bk["consistency"]["missing"]), "skipped": [{"id": i, "why": w} for i, w in skipped]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
