#!/usr/bin/env python3
"""Catch-up nightly audit. launchd runs this hourly and at load (`install_v3 --launch-agent`), so a machine that is off at 04:30 still gets its night.
The entry exits unless the last completed night is over 20 hours old and no hook event came in the last 30 minutes; then it runs `reflect --apply --day D`
(reflect calls T3 itself) for each missed day, oldest first, at most 3. The stamp and the lock are shared with a manual `memrove reflect --apply`."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path

STALE_S, QUIET_S, MAX_DAYS = 20 * 3600, 30 * 60, 3
BACKOFF_AFTER, BACKOFF_S = 3, 6 * 3600   # a day that failed 3 times in a row is retried only every 6 hours
RUN_TIMEOUT_S = 3 * 3600   # one day's audit; a hung model call must not hold the lock for ever


def read_stamp(state):
    try:
        s = json.loads((Path(state) / "night-done.json").read_text(encoding="utf-8"))
        return s if isinstance(s, dict) and isinstance(s.get("day"), str) and isinstance(s.get("at"), (int, float)) else None
    except (OSError, ValueError):
        return None


def _write(path, obj):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


def completed(state, res, revised=None, t3=None):
    """reflect's own result says the whole night finished: no error in the audit, the stale-merge rebuild, revise or T3, and no stop but a clean finish
    (or "no-records": nothing to audit). "no-messages" counts only when the chat log holds a message of a later day, so an ingest that lags behind retries the day."""
    err = lambda r: isinstance(r, dict) and r.get("error")
    if res["errors"] or err(revised) or err(t3) or (res.get("regenerated") or {}).get("stop"):
        return False
    if res["stop"] == "no-messages":
        import memrove_v3_chatlog as chatlog
        files = chatlog._files(chatlog.root(state))   # day files are named by ingest day, so the newest message's own date is the test
        last = chatlog._last_record(files[-1]) if files else None
        return bool(last) and str(last["date"])[:10] > res["until"]
    return res["stop"] in (None, "no-records")


def write_stamp(state, until, first=None, now=None):
    """The nights `first`..`until` completed (the caller holds the lock and `completed` said so). Only the next night after the stamp (or any when there is
    none) and never today, so a manual run of a later day cannot mark the days between as done. -> written"""
    first = first or until
    old = read_stamp(state)
    try:
        if until >= time.strftime("%Y-%m-%d") or until < first or (old and first != (date.fromisoformat(old["day"]) + timedelta(days=1)).isoformat()):
            return False
    except ValueError:   # a --day that is no ISO date: reflect ran, but it is no night to stamp
        return False
    _write(Path(state) / "night-done.json", {"day": until, "at": time.time() if now is None else now})
    return True


@contextmanager
def lock(state):
    """Non-blocking exclusive lock on <state>/night.lock; yields False when another night runs. The OS frees it on death."""
    path = Path(state) / "night.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        yield True
    finally:
        f.close()


def quiet(state, now):
    """No hook event (queued or done) in the last QUIET_S: the owner is not working."""
    newest = 0.0
    for sub in ("hook-queue", "hook-done"):
        try:
            newest = max([newest, *(e.stat().st_mtime for e in os.scandir(Path(state) / sub))])
        except FileNotFoundError:
            pass
    return now - newest >= QUIET_S


def missed_days(stamp, today):
    """ISO days after the last completed night up to yesterday, the oldest MAX_DAYS (the stamp only ever moves to the next day). No stamp: yesterday only."""
    yesterday = today - timedelta(days=1)
    try:
        first = date.fromisoformat(stamp["day"]) + timedelta(days=1) if stamp else yesterday
    except ValueError:
        first = yesterday
    days = [first + timedelta(days=i) for i in range((yesterday - first).days + 1)]
    return [d.isoformat() for d in days[:MAX_DAYS]]


def catch_up(vault, state, now=None, today=None, run=None):
    """-> list of (day, ok) it ran; [] when nothing is due. `run(day)` -> bool is the test seam."""
    now = time.time() if now is None else now
    stamp = read_stamp(state)
    if stamp and now - stamp["at"] <= STALE_S or not quiet(state, now):
        return []
    run = run or (lambda day: _reflect(vault, state, day))
    out, retry = [], _read_retry(state)
    for day in missed_days(stamp, today or date.fromtimestamp(now)):
        if retry.get("day") == day and retry["fails"] >= BACKOFF_AFTER and now - retry["at"] < BACKOFF_S:
            break   # failed again and again: asked every BACKOFF_S, not every hour
        ok = run(day)
        out.append((day, ok))
        path = Path(state) / "night-retry.json"
        if ok:
            path.unlink(missing_ok=True)
        else:
            _write(path, {"day": day, "fails": retry["fails"] + 1 if retry.get("day") == day else 1, "at": now})
        if not ok:   # busy, failed or stopped by a cap: a later day must not be stamped over it; the next hour asks again
            break
    return out


def _read_retry(state):
    try:
        r = json.loads((Path(state) / "night-retry.json").read_text(encoding="utf-8"))
        return r if isinstance(r, dict) and isinstance(r.get("day"), str) and isinstance(r.get("fails"), int) and isinstance(r.get("at"), (int, float)) else {}
    except (OSError, ValueError):
        return {}


def _reflect(vault, state, day):
    cli = Path(vault) / ".claude/scripts/memrove_v3_cli.py"
    try:
        r = subprocess.run([sys.executable, str(cli), "--vault", str(vault), "--state", str(state), "reflect", "--apply", "--day", day],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=RUN_TIMEOUT_S)   # on a timeout run() kills the child, the OS frees its flock
    except subprocess.TimeoutExpired:
        print(f"night {day}: not completed (timed out after {RUN_TIMEOUT_S}s)", file=sys.stderr)
        return False
    stamp = read_stamp(state)   # reflect writes it only when its own result says completed
    if r.returncode or not stamp or stamp["day"] < day:
        print(f"night {day}: not completed (exit {r.returncode}) {r.stderr.strip()[-300:]}", file=sys.stderr)
        return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vault", required=True, type=Path)
    ap.add_argument("--state", required=True, type=Path)
    args = ap.parse_args(argv)
    ran = catch_up(args.vault, args.state)
    print(json.dumps({"ran": [{"day": d, "ok": ok} for d, ok in ran]}))
    return 0 if all(ok for _, ok in ran) else 1


if __name__ == "__main__":
    raise SystemExit(main())
