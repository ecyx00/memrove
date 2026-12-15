"""Link-graph neighbours for `memrove search` and `memrove show`: read-only over graph_edges, no model call.

`neighbours(state, ids)` -> {rec id: [line, ...]}: at most PER_HIT compact lines per hit, `> type handle summary - why`, edges that
replace, contradict or answer first, then part_of, then relates. `newer(state, ids)` -> {old id: newer live id} from supersedes edges.
`topic_lines(state, ids)` -> {hit: [line]}: the newest verified positions of a verified-topic hit (search expansion).
`edges_of(state, id)` -> every edge of one record with its why (for `memrove show`). Missing tables or store -> nothing.
"""
import json
import sqlite3
from datetime import datetime, timezone

import memrove_v3_chatlog as chatlog
from memrove_v3_kinds import NON_SERVABLE
from memrove_v3_nudge import GONE

PER_HIT = 2
SUMMARY = 70
WHY = 50
ORDER = {"supersedes": 0, "contradicts": 0, "answers": 0, "part_of": 1, "refines": 1, "rests_on": 1, "relates": 2}
OFF = frozenset(NON_SERVABLE) - {"superseded"}   # a replaced record is shown as its REPLACED boundary line, not dropped


def _clip(text, n):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n - 1] + "…"


def _edges(db, rid):
    """-> [(type, direction, other id, why)], direction 'out' when rid is the source."""
    rows = db.execute("SELECT src,dst,type,why FROM graph_edges WHERE (src=? OR dst=?) AND type!='consulted'", (rid, rid)).fetchall()   # consulted: code's record of what a session had open, not a relation to show
    return [(t, "out" if s == rid else "in", d if s == rid else s, w) for s, d, t, w in rows]


def replaced_line(db, rid):
    """The fixed boundary line for a record a live record replaces (its `supersedes` holds it), else ''. Ids and a date only, no record text."""
    from memrove_v3_nudge import GONE
    rows = [json.loads(p) for (p,) in db.execute("SELECT payload FROM records WHERE id<>? AND EXISTS (SELECT 1 FROM json_each(payload,'$.supersedes') j WHERE j.value=?)", (rid, rid))]
    live = sorted((str(r.get("valid_from") or r.get("created_at") or "")[:10], r["id"]) for r in rows if r.get("status") not in GONE)
    return f"REPLACED by {', '.join(i for _, i in live)} on {live[0][0]}: history, do not use as current." if live else ""


def _node(db, oid, ok=None):
    """-> (handle, summary) of a live record or a concept, else None (missing, retired, private, expired). ok: the ids search itself may show (`_live`: kind, source, scope);
    a record outside it shows only its fixed REPLACED line, else nothing."""
    if oid.startswith("concept:"):
        row = db.execute("SELECT name FROM graph_nodes WHERE id=?", (oid,)).fetchone()
        return (oid, row[0]) if row else None
    if oid.startswith("doc:"):   # a write-up: shown while it is in the doc index, opened with `memrove doc <path>`
        import memrove_v3_near as near
        try:
            h = near.doc_handle(db, oid)
        except sqlite3.Error:
            return None
        return (h[0], _clip(h[1], SUMMARY)) if h else None
    row = db.execute("SELECT payload FROM records WHERE id=?", (oid,)).fetchone()
    if not row:
        return None
    r = json.loads(row[0])
    if r.get("status") in OFF or r.get("verdict") == "reject" or r.get("visibility") == "private" or r.get("kind") == "connection":   # a connection is shown only as its read-time line (memrove_v3_connect.serve)
        return None
    if str(r.get("valid_to") or "") and str(r["valid_to"]) <= datetime.now(timezone.utc).replace(tzinfo=None).isoformat():
        return None
    if ok is not None and oid not in ok:
        line = replaced_line(db, oid)
        return ("rec:" + oid, line) if line else None
    sup = getattr(db, "sup", None)   # ids some record's `supersedes` names, scanned once per _run (a bare connection checks every record)
    return "rec:" + oid, (sup is None or oid in sup) and replaced_line(db, oid) or _clip(r.get("title") or r.get("text") or r.get("approach"), SUMMARY)   # a replaced record shows the boundary line, not its text


def _label(t, d):
    return "replaced-by" if (t, d) == ("supersedes", "in") else t


class _DB(sqlite3.Connection):
    sup = None


def _run(state, fn):
    path = chatlog.root(state).parent / "memory.sqlite3"
    if not path.exists():
        return None
    try:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30, factory=_DB)
        try:
            db.sup = {v for (v,) in db.execute("SELECT j.value FROM records, json_each(records.payload,'$.supersedes') j")}
            return fn(db)
        finally:
            db.close()
    except sqlite3.Error:   # no graph tables yet
        return None


def _hit_record(db, hit, ok):
    """The record whose edges a hit shows: the record itself, or for a chat message the live record whose evidence it is (content_msg, else source_msg_id)."""
    hit = str(hit)
    if hit.startswith("rec:"):
        return hit[4:]
    for rid, p in db.execute("SELECT id, payload FROM records WHERE CAST(json_extract(payload,'$.content_msg') AS TEXT)=?1 OR CAST(json_extract(payload,'$.source_msg_id') AS TEXT)=?1", (hit,)):
        if json.loads(p).get("status") not in GONE and (ok is None or rid in ok):
            return rid
    return None


def _topic_of(db, rid):
    try:
        row = db.execute("SELECT topic_id FROM topic_attach WHERE record_id=? AND status='verified'", (rid,)).fetchone()
    except sqlite3.Error:   # no topic tables
        return None
    return row[0] if row else None


def _read_edges(db, rid):
    """-> [(type, direction, other id, why, class, score)] of the edges the reader may see, class typed | ? | near. Hidden: a model-made `candidate` edge from the old jobs, a closed
    edge, an edge whose other end is replaced (a `supersedes` edge stays: it says why). Edges of an unmigrated store (no origin column) count as typed unless the model made them."""
    have = {r[1] for r in db.execute("PRAGMA table_info(graph_edges)")}
    col = lambda c, default="NULL": c if c in have else f"{default} AS {c}"
    rows = db.execute(f"SELECT src,dst,type,why,{col('status')},{col('origin')},{col('score')},{col('valid_to')},prov FROM graph_edges WHERE (src=? OR dst=?) AND type!='consulted'", (rid, rid)).fetchall()
    out = []
    for s, d, t, w, status, origin, score, valid_to, prov in rows:
        if valid_to and t != "supersedes":
            continue
        oid = d if s == rid else s
        if t != "supersedes" and (oid.removeprefix("rec:") in (db.sup or ()) or _status(db, oid) in GONE):
            continue
        if origin is None:   # legacy: from the provenance; no basis at all (a hand-written fixture, the relate job) is shown as typed
            try:
                origin = {"user": "owner", "agent": "agent", "model": "model"}.get(json.loads(prov or "{}").get("basis"), "agent")
            except ValueError:
                origin = "agent"
        cls = "near" if t == "near" else "typed" if origin in ("agent", "owner") or status == "verified" else "?" if origin in ("typed", "gardener") else None
        if cls:
            out.append((t, "out" if s == rid else "in", oid, w, cls, score))
    return out


def _status(db, oid):
    row = None if oid.startswith(("concept:", "project:")) else db.execute("SELECT json_extract(payload,'$.status') FROM records WHERE id=?", (oid,)).fetchone()
    return row[0] if row else None


def neighbours(state, ids, per_hit=PER_HIT, known=(), ok=None, shown=None):
    """-> {hit: [edge line]}. Under each hit: up to per_hit typed lines (agent, owner, verified edges, then `?` lines of the Haiku typer), those into another topic first,
    then at most one `~ near` line (coverage by score, not a relation). `shown` (a dict): gets {(hit, line): (src, dst, type, target handle)} of every line returned, for the exposure log."""
    def run(db):
        out = {}
        for hit in ids:
            rid = _hit_record(db, hit, ok)
            if not rid:
                continue
            mine, typed, near, docs = _topic_of(db, rid), [], [], []
            for t, d, oid, why, cls, score in _read_edges(db, rid):
                node = _node(db, oid, ok)
                if not node or node[0] in ids or node[0] in known or (t == "supersedes" and d == "in"):   # a newer record is shown as a hit, not a neighbour
                    continue
                edge = (rid, oid, t) if d == "out" else (oid, rid, t)
                if cls == "near" and oid.startswith("doc:"):
                    docs.append(((-(score or 0), oid), f"  > ~ write-up {node[0]} {node[1]} ({score or 0:.2f})", edge, node[0]))
                    continue
                if cls == "near":
                    near.append(((-(score or 0), oid), f"  > ~ near {node[0]} {node[1]} ({score or 0:.2f})", edge, node[0]))
                    continue
                other = _topic_of(db, oid)
                key = (not (other is not None and mine is not None and other != mine), cls == "?", ORDER.get(t, 3), d != "in", oid)   # into another topic first, then verified before `?`, then by type
                typed.append((key, f"  > {'? ' if cls == '?' else ''}{_label(t, d)} {node[0]} {node[1]} - {_clip(why, WHY)}", edge, node[0]))
            typed.sort(key=lambda x: x[0])
            near.sort(key=lambda x: x[0])
            docs.sort(key=lambda x: x[0])
            picked = typed[:per_hit] + [n for n in near if n[3] not in {x[3] for x in typed}][:1] + docs[:1]   # one line per pair: a near edge never repeats a typed one; at most one write-up line
            if picked:
                out[hit] = [x[1] for x in picked]
                if shown is not None:
                    shown.update({(hit, x[1]): (*x[2], x[3]) for x in picked})
        return out
    return _run(state, run) or {}


TOPIC_POS = 3


def _topic(db, hit):
    """The topic row of a record whose attach is `verified`, if the topic is a candidate or active one, else None."""
    import memrove_v3_topics as topics
    row = db.execute("SELECT topic_id FROM topic_attach WHERE record_id=? AND status='verified'", (hit.removeprefix("rec:"),)).fetchone()
    t = topics.eff(db, row[0])[0] if row else None
    return t if t and t[5] in ("candidate", "active") else None


def topic_id(state, ids):
    """-> the id of the first verified topic any of the record hits `ids` sits on, else None (for the next-command line)."""
    def run(db):
        return next((t[0] for t in (_topic(db, h) for h in ids) if t), None)
    return _run(state, run)


def topic_lines(state, ids, known=(), per_hit=TOPIC_POS, ok=None):
    """-> {hit: [line]}: under a record hit whose topic attach is `verified`, the newest PER_HIT live positions of that topic, `  ~ t<id> <name> <day> rec:<id> <summary>`.
    Only verified attaches count, on the hit and on each position; a topic is shown once per answer; ids in `known` and replaced records are skipped;
    ok: the ids search may show (same kind, source and scope checks as a hit). Read-only, no model call."""
    import memrove_v3_topics as topics

    def run(db):
        out, seen, done = {}, {i.removeprefix("rec:") for i in (*ids, *known)}, set()
        for hit in ids:
            t = _topic(db, hit)
            if not t or t[0] in done:
                continue
            done.add(t[0])
            fam = sorted(topics.descendants(db, t[0]))
            att = db.execute(f"SELECT a.record_id, r.payload FROM topic_attach a JOIN records r ON r.id=a.record_id WHERE a.status='verified' AND a.topic_id IN ({','.join('?' * len(fam))})", fam).fetchall()
            found = []
            for rid, day in sorted(((rid, topics._day(json.loads(p))) for rid, p in att if rid not in seen and rid not in db.sup), key=lambda x: (x[1], x[0]), reverse=True):
                node = _node(db, rid, ok)
                if node:
                    found.append(f"  ~ t{t[0]} {t[2]} {day} {node[0]} {node[1]}")
                    seen.add(rid)
                if len(found) == per_hit:
                    break
            if found:
                out[hit] = found
        return out
    return _run(state, run) or {}


def newer(state, ids):
    def run(db):
        out = {}
        for hit in ids:
            for t, d, oid, _ in _edges(db, hit.removeprefix("rec:")):
                if (t, d) == ("supersedes", "in") and _node(db, oid):
                    out[hit] = "rec:" + oid
        return out
    return _run(state, run) or {}


def edges_of(state, rid):
    def run(db):
        out = []
        for t, d, oid, why in sorted(_edges(db, rid), key=lambda e: (ORDER.get(e[0], 3), e[2])):
            if t == "near" and (oid in (db.sup or ()) or _status(db, oid) in GONE):   # coverage of a record that is replaced or retired: nothing to say
                continue
            if not oid.startswith(("concept:", "project:", "doc:")) and db.execute("SELECT 1 FROM records WHERE id=? AND json_extract(payload,'$.kind')='connection'", (oid,)).fetchone():
                continue   # a connection is read as its own line (memrove_v3_connect.serve), not as an edge whose summary or id bypasses its read-time checks
            node = _node(db, oid)
            out.append({"type": t, "dir": d, "id": node[0] if node else oid, "summary": node[1] if node else "(gone)", "why": why})
        return out
    return _run(state, run) or []


def replaced(state, rid):
    """replaced_line of one record (for `memrove show`), '' when it has no live replacer or on any error."""
    return _run(state, lambda db: replaced_line(db, rid.removeprefix("rec:"))) or ""


def record_row(state, rid):
    """-> (id, valid_from, kind, text) of a record, as a search row."""
    def run(db):
        r = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid.removeprefix("rec:"),)).fetchone()[0])
        return rid, str(r.get("valid_from") or "")[:10], r.get("kind") or "", str(r.get("text") or r.get("title") or r.get("approach") or "")
    return _run(state, run)
