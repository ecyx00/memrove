"""Size control for memory.sqlite3 that loses no history anyone reads. Runs on a given db path.
`python3 memrove_v3_tidy.py --db <path> [--dry-run]` is the one-time step the install runs after a backup (it prints the counts before and after);
sweep_daily is the worker's once-a-day end of life for typer rows.

drop_duplicate_updates: an `update` event whose record equals the previous event's record apart from `revision` carries nothing: it goes. A create (`ingest`), a
`delete`, the newest event of a record, and an event after a `delete` stay: sync reads the latest delete snapshot, the audit reads the creates and the ends.
Pruned stubs are never compared. drop_old_typer_rows: the Haiku typer is off, so queue rows older than `days` will never be read."""
import argparse
import itertools
import json
import sqlite3
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone

CHUNK = 900  # under SQLite's 999-variable limit


def _same(a, b):
    if a.startswith('{"_pruned"') or b.startswith('{"_pruned"'):
        return False
    try:
        a, b = json.loads(a), json.loads(b)
    except ValueError:  # a torn event is never a duplicate: keep it, and keep going
        return False
    a.pop("revision", None), b.pop("revision", None)
    return a == b


def _delete(db, table, col, keys):
    for i in range(0, len(keys), CHUNK):
        part = keys[i:i + CHUNK]
        db.execute(f"DELETE FROM {table} WHERE {col} IN ({','.join('?' * len(part))})", part)


def drop_duplicate_updates(db_path, dry_run=False):
    """-> {"dropped": n, "bytes": length of the dropped payloads}. One transaction: a failure leaves the log as it was. dry_run: count, change nothing."""
    db = sqlite3.connect(db_path, timeout=30)
    try:
        db.execute("BEGIN IMMEDIATE")
        drop, freed = [], 0
        rows = db.execute("SELECT sequence, event_type, record_id, record FROM events ORDER BY record_id, sequence")
        for _, group in itertools.groupby(rows, key=lambda r: r[2]):
            events = list(group)
            for prev, ev in zip(events, events[1:-1]):  # events[0] (the first) and events[-1] (the newest) never go
                if ev[1] == "update" and prev[1] in ("ingest", "update") and _same(prev[3], ev[3]):
                    drop.append(ev[0])
                    freed += len(ev[3])
        if not dry_run:
            _delete(db, "events", "sequence", drop)
        db.commit()
        return {"dropped": len(drop), "bytes": freed}
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def drop_old_typer_rows(db_path, days=7, dry_run=False):
    """Rows of typer_queue queued before now - days, whatever their state. -> n dropped (n counted when dry_run)"""
    cut = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    db = sqlite3.connect(db_path, timeout=30)
    try:
        with db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='typer_queue'").fetchone():
                return 0
            if dry_run:
                return db.execute("SELECT count(*) FROM typer_queue WHERE ts < ?", (cut,)).fetchone()[0]
            return db.execute("DELETE FROM typer_queue WHERE ts < ?", (cut,)).rowcount
    finally:
        db.close()


DAY = 86400


def sweep_daily(state, now=None):
    """The worker's end of life for typer rows: at most one sweep per day (marker state/typer-sweep.json). The marker is written after the sweep, so a failed sweep (locked db)
    raises to the caller and the next worker run tries again; an unreadable marker counts as due. -> rows dropped, or None when not due."""
    state, now = Path(state), now or time.time()
    marker = state / "typer-sweep.json"
    try:
        if 0 <= now - float(json.loads(marker.read_text(encoding="utf-8"))["at"]) < DAY:
            return None
    except (OSError, ValueError, KeyError, TypeError):
        pass  # no marker yet, or a torn one: due
    import memrove_v3_queue as q
    if q.flag(state, 'graph_typer'):
        return None
    n = drop_old_typer_rows(state / "memory.sqlite3")
    marker.write_text(json.dumps({"at": now, "dropped": n}), encoding="utf-8")
    return n


def _sizes(db_path):
    with sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True) as db:  # as_uri escapes # and ? in the path
        return db.execute("SELECT count(*), coalesce(sum(length(record)), 0) FROM events").fetchone()


def main(argv=None):
    ap = argparse.ArgumentParser(description="drop exact-duplicate update events and old typer rows from memory.sqlite3 (take a backup first)")
    ap.add_argument("--db", required=True)
    ap.add_argument("--dry-run", action="store_true", help="count what would go, change nothing")
    ap.add_argument("--typer-days", type=int, default=7)
    args = ap.parse_args(argv)
    if not Path(args.db).is_file():
        raise SystemExit(f"no such db: {args.db}")
    rows, size = _sizes(args.db)
    dup = drop_duplicate_updates(args.db, args.dry_run)
    typer = drop_old_typer_rows(args.db, args.typer_days, args.dry_run)
    after = (rows - dup["dropped"], size - dup["bytes"]) if args.dry_run else _sizes(args.db)
    print(json.dumps({"dry_run": args.dry_run, "events_before": rows, "events_after": after[0], "bytes_before": size, "bytes_after": after[1], "typer_rows_dropped": typer}))


if __name__ == "__main__":
    main()
