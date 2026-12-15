"""`memrove remember` nudge: open records of the same project that look like near-duplicates of the new text. Deterministic, no LLM, never raises."""
import contextlib
import json
import sqlite3
from pathlib import Path

from memrove_v3_kinds import NON_SERVABLE

KINDS = ("decision", "rejected", "preference")  # kinds that take part in supersede chains
GONE = NON_SERVABLE


def overlap(mine, theirs):
    """Shared share of the smaller term set when the nudge rule fires (3 or more shared terms, ratio 0.4), else 0."""
    small = min(len(mine), len(theirs))
    shared = len(mine & theirs)
    return shared / small if shared >= 3 and shared >= 0.4 * small else 0


def neighbours(state, project, text, exclude=None, n=3):
    """Up to n [(id, day, snippet)] open same-project records close to text; [] when nothing shares enough terms or on any error."""
    try:
        from memrove_v3_recall import terms
        path = Path(state) / "memory.sqlite3"
        mine = set(terms(text))
        if not mine or not path.exists():
            return []
        with contextlib.closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT payload FROM records WHERE json_extract(payload,'$.project')=? AND json_extract(payload,'$.kind') IN (?,?,?)", (project, *KINDS)).fetchall()
        recs = [json.loads(r) for (r,) in rows]
        gone = {o for p in recs for o in (p.get("supersedes") or [])}
        scored = []
        for p in recs:
            theirs = set(terms(p.get("text") or ""))
            if p["id"] == exclude or p["id"] in gone or p.get("status") in GONE or not theirs:
                continue
            ratio = overlap(mine, theirs)
            if ratio:
                day = str(p.get("valid_from") or p.get("recorded_at") or "")[:10]
                scored.append((-ratio, day, p["id"], " ".join(str(p["text"]).split())[:70]))
        return [(i, d, t) for _, d, i, t in sorted(scored)[:n]]
    except Exception:
        return []


def line(neighbour, new):
    """One line per neighbour with its ready `memrove settle` command; the meaning of each answer is said once, in HOW (offer prints it after the lines).
    A neighbour from a near edge carries its score (a fourth item)."""
    i, d, t, *score = neighbour
    return f"neighbour rec:{i} ({d} {t}){f' near {score[0]:.2f}' if score else ''} -> memrove settle {new} {i} --replaces | --rests-on | --refines | --contradicts | --unrelated"


HOW = ('  answer each: --replaces = the new record stands in for it everywhere; --rests-on = builds on it; --refines = narrows it; --contradicts = they disagree '
       '(these three need --why-link "<why>"); --unrelated = no link')
