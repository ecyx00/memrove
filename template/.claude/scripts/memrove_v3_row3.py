"""Phase 3 row 3 gate (docs/state/2026-12-13-phase3-inference-design.md, Revision item 4), read-only, for `memrove doctor`.
Gate: more than 0 inferences whose premises come from 2 or more different sessions, within 4 weeks of the install (cross-session premises are new from what is stored; same-session ones restate).
Also: `reason` calls per week, and the share of those calls followed by an `infer` save in the same session. No labels, no model."""
import json
import sqlite3
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

INSTALL, WINDOW_DAYS = date(2026, 12, 13), 28


def _epoch(iso):
    t = datetime.fromisoformat(str(iso))
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()


def report(state, now=None):
    """-> dict with the three numbers, the window and one `line`. now: epoch seconds (tests)."""
    import memrove_v3_exposure as ex
    import memrove_v3_servegate as servegate
    now = now or time.time()
    end = INSTALL + timedelta(days=WINDOW_DAYS)
    path = Path(state) / "memory.sqlite3"
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)
    try:
        infs = [json.loads(p) for (p,) in db.execute("SELECT payload FROM records WHERE json_extract(payload,'$.kind')='inference'")]
        cross, made = 0, []   # made: (session key, recorded epoch) of every inference
        for r in infs:
            sessions = set()
            for b in r.get("bundle") or []:
                row = db.execute("SELECT json_extract(payload,'$.session') FROM records WHERE id=?", (b.partition("@")[0],)).fetchone()
                if row and row[0]:
                    sessions.add(row[0])
            cross += len(sessions) >= 2
            when = r.get("recorded_at") or r.get("first_seen")
            made.append((ex.key(r.get("session")), _epoch(when) if when else None))
        try:
            calls = db.execute("SELECT session, ts FROM exposure WHERE path='reason' GROUP BY session, ts ORDER BY ts").fetchall()   # one row per listed record, one ts per call
        except sqlite3.OperationalError:   # no exposure table yet: no reason call was logged
            calls = []
    finally:
        db.close()
    followed = sum(1 for s, ts in calls if s and any(k == s and t is not None and t + 1 >= ts for k, t in made))   # recorded_at has whole-second resolution
    weeks = max(1.0, (now - calls[0][1]) / 604800) if calls else 1.0
    first = min((t for _, t in made if t), default=None)
    left = (end - datetime.fromtimestamp(now, timezone.utc).date()).days
    status = "met" if cross else "open" if left >= 0 else "missed"
    out = {"inferences": len(infs), "cross_session": cross, "first_inference": datetime.fromtimestamp(first, timezone.utc).date().isoformat() if first else None,
           "window_ends": end.isoformat(), "days_left": left, "gate": status, "reason_calls": len(calls), "reason_calls_per_week": round(len(calls) / weeks, 1),
           "reason_calls_followed_by_infer": followed, "serving": servegate.status(state)}
    out["line"] = (f"row 3 gate {status}: {cross} of {len(infs)} inferences rest on premises from 2+ sessions" + (f" (first inference {out['first_inference']})" if first else "")
                   + f"; window ends {end.isoformat()}" + (f" ({left} days left)" if left >= 0 else " (passed)")
                   + f"; reason {len(calls)} calls, {out['reason_calls_per_week']}/week, "
                   + (f"{round(100 * followed / len(calls))}% followed by an infer in the same session" if calls else "none followed"))
    return out
