"""Topic spine: a short persistent topic list per project, one current attach per record, and the walk that reads them back.
Design: docs/state/2026-11-27-graph-synthesis.md (+ state audit invariants I1-I7). Tables are in memrove_v3.TABLES; no text lives in them.

topics         id, (project, name) unique, aliases, status candidate|active|merged|retired, `rev` (bumped by a merge or a revert), merged_into
topic_attach   record -> topic, `via` rank backfill < j2 < cli < sync, status candidate|verified; compare-and-set under BEGIN IMMEDIATE (never goes down in rank)
topic_merge    one row per merge, `prior` status; a revert moves rows back by merge_id
topic_ledger   per record: queued | attached | unknown (outage or stale list: requeued) | failed (3 verdicts without an answer) | none (final: the answer said `none: true`; topic 0 with neither `nofit` nor `none` is no answer, a try)
               | nofit (not final: the closed list held no topic; a new topic of the project reopens it to queued, and it is the pool the list-building pass reads)
Attach is closed-list only (a topic id, `nofit` or `none`); topics are made by the list-building pass (origin `list`, candidate), never by an attach answer.
Positions are a view over topic_attach + records + write-ups, never stored. A model attach is `candidate`; code makes it `verified` (the quote is in the record's own
text, and its content_msg resolves in the chat log when it has one). An author's own key (remember --topic, front matter) is attached at once, via cli or sync."""
import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import memrove_v3_alias as alias
from memrove_v3_kinds import NON_SERVABLE
from memrove_v3_recall import fold

RANK = {"backfill": 1, "j2": 2, "cli": 3, "sync": 4}
KINDS = ("decision", "rejected", "lesson", "preference")
DEAD = (*NON_SERVABLE, "merged", "untrusted")  # topics also hide these two
MAX_TRIES, BATCH, BUDGET_TOKENS = 3, 40, 1500
LIST_CAP = 300  # a project's whole list goes into the attach prompt (about 8 tokens a topic); a longer one is reported and skipped, never cut
# Chosen before any run. CEILING: records one topic may hold = what a default `topic <query>` walk (1500 tokens, about 35 lines) shows whole.
# NOFIT_RATE: a batch whose no-fit share is over this says the list does not describe the project; MIN_POOL: fewer no-fit records than this are not worth a list call.
CEILING, NOFIT_RATE, MIN_POOL, SAMPLE, MAX_ROUNDS = 25, 0.4, 5, 150, 2
NOT_FOUND = "no such table"


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def norm(name):
    """Topic name key: folded ASCII words joined by '-' (the same text heads.slug gives an ASCII slug)."""
    return re.sub(r"[^a-z0-9]+", "-", fold(str(name or ""))).strip("-")


def _begin(db):
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")


def _aliases(row):
    try:
        return [a for a in json.loads(row) if isinstance(a, str)]
    except ValueError:
        return []


def _topic(db, tid):
    return db.execute("SELECT id, project, name, title, aliases, status, merged_into, rev FROM topics WHERE id=?", (tid,)).fetchone()


def eff(db, tid):
    """The topic a (possibly merged) id stands for now, following merged_into. -> (row, first merge id or None); row None when the id is unknown."""
    t, mid = _topic(db, tid), None
    for _ in range(20):  # a merge never closes a cycle (merge() refuses), the bound only guards a damaged table
        if not t or t[5] != "merged" or t[6] is None:
            break
        if mid is None:
            r = db.execute("SELECT id FROM topic_merge WHERE from_id=? AND reverted=0 ORDER BY id DESC LIMIT 1", (t[0],)).fetchone()
            mid = r[0] if r else None
        t = _topic(db, t[6])
    return t, mid


def get_or_create(db, project, name, origin, title="", status="candidate", parent=None):
    """The topic (project, norm(name)): the existing one, else a new row (`parent`: the broader topic it was split from). Unique key, so two writers racing on a name get one id. -> (id, created)"""
    key = norm(name)
    if not key:
        raise ValueError(f"empty topic name {name!r}")
    _begin(db)
    cur = db.execute("INSERT OR IGNORE INTO topics (project, name, title, status, origin, ts, parent) VALUES (?,?,?,?,?,?,?)", (project or "", key, title or str(name).strip(), status, origin, _now(), parent))
    if cur.rowcount:
        reopen_nofit(db, project)
    return db.execute("SELECT id FROM topics WHERE project=? AND name=?", (project or "", key)).fetchone()[0], bool(cur.rowcount)


def reopen_nofit(db, project):
    """The project's list changed: its `nofit` records are asked again (queued, no try counted)."""
    db.execute("UPDATE topic_ledger SET state='queued', tries=0, ts=? WHERE state='nofit' AND EXISTS "
               "(SELECT 1 FROM records r WHERE r.id=topic_ledger.record_id AND coalesce(json_extract(r.payload,'$.project'),'')=?)", (_now(), project or ""))


def descendants(db, tid):
    """The topic and every topic merged into it (directly or through others)."""
    out, edges = {tid}, db.execute("SELECT id, merged_into FROM topics WHERE merged_into IS NOT NULL AND status='merged'").fetchall()
    while True:
        more = {i for i, into in edges if into in out and i not in out}
        if not more:
            return out
        out |= more


# ---- merge and revert -----------------------------------------------------------------------------------------------

def merge(db, from_id, into_id):
    """Fold topic `from_id` into `into_id`: its attach rows move, `rev` of both rises, a merge row remembers it. -> merge id. Reversible by revert()."""
    _begin(db)
    a, b = _topic(db, from_id), _topic(db, into_id)
    if not a or not b or a[1] != b[1] or from_id == into_id or a[5] == "merged" or b[5] in ("merged", "retired"):
        raise ValueError("merge needs two different live topics of one project")
    mid = db.execute("INSERT INTO topic_merge (from_id, into_id, prior, ts) VALUES (?,?,?,?)", (from_id, into_id, a[5], _now())).lastrowid
    db.execute("UPDATE topics SET status='merged', merged_into=?, rev=rev+1 WHERE id=?", (into_id, from_id))
    db.execute("UPDATE topics SET rev=rev+1 WHERE id=?", (into_id,))
    db.execute("UPDATE topic_attach SET topic_id=?, merge_id=? WHERE topic_id=? AND merge_id IS NULL", (into_id, mid, from_id))
    return mid


def revert(db, merge_id):
    """Undo one merge: every row it moved (and every row attached to the merged topic while it was merged) goes back to that topic."""
    _begin(db)
    m = db.execute("SELECT from_id, into_id, prior, reverted FROM topic_merge WHERE id=?", (merge_id,)).fetchone()
    if not m or m[3]:
        raise ValueError(f"merge {merge_id} is unknown or already reverted")
    db.execute("UPDATE topic_attach SET topic_id=?, merge_id=NULL WHERE merge_id=?", (m[0], merge_id))
    # a row attached to a topic inside from_id (A in A->B->C) is stored at the final topic with the merge of its first hop: it belongs under from_id again
    sub = descendants(db, m[0]) - {m[0]}
    if sub:
        db.execute(f"UPDATE topic_attach SET topic_id=? WHERE merge_id IN (SELECT id FROM topic_merge WHERE reverted=0 AND from_id IN ({','.join('?' * len(sub))}))", (m[0], *sub))
    db.execute("UPDATE topics SET status=?, merged_into=NULL, rev=rev+1 WHERE id=?", (m[2], m[0]))
    reopen_nofit(db, _topic(db, m[0])[1])
    db.execute("UPDATE topics SET rev=rev+1 WHERE id=?", (m[1],))
    db.execute("UPDATE topic_merge SET reverted=1 WHERE id=?", (merge_id,))


# ---- matching -------------------------------------------------------------------------------------------------------

def match(db, query, project=None):
    """Topics a query or a --topic value names: by id (`12`, `t12`), by exact name, title or alias, else by the folded and stemmed words of
    memrove_v3_subcard.query_keys. Merged topics answer as the topic they were merged into. -> [topic rows], at most one per topic."""
    q = str(query or "").strip()
    rows = [t for t in db.execute("SELECT id, project, name, title, aliases, status, merged_into, rev FROM topics" + (" WHERE project=?" if project is not None else ""), (project,) if project is not None else ())]
    keys = lambda t: {k for k in ({norm(t[2]), norm(t[3])} | {norm(a) for a in _aliases(t[4])}) if k}
    if m := re.fullmatch(r"t?(\d+)", q):
        hit = [t for t in rows if t[0] == int(m[1])]
    else:
        hit = [t for t in rows if norm(q) in keys(t)]
        if not hit:
            import memrove_v3_subcard as subcard
            names = {}
            for t in rows:
                for k in keys(t):
                    names.setdefault(k.replace("-", " "), set()).add(t[0])
            got = subcard.query_keys(q, set(names))
            ids = set().union(*(names[k] for k in got)) if got else set()
            hit = [t for t in rows if t[0] in ids]
    out = {}
    for t in hit:
        e, _ = eff(db, t[0])
        if e:
            out.setdefault(e[0], e)
    return list(out.values())


def resolve_flag(store, project, value):
    """`remember --topic X`: the name of the one existing topic X names (id, name, alias, fold and stem), else X as a slug (a new topic of its own, made by the sync that reads it)."""
    try:
        with store._connect() as db:
            hit = match(db, value, project or "")
    except sqlite3.OperationalError as exc:
        if NOT_FOUND not in str(exc):
            raise
        hit = []  # a store that has not created the tables yet
    return hit[0][2] if len(hit) == 1 else norm(value)


# ---- attach ---------------------------------------------------------------------------------------------------------

def set_ledger(db, rid, state, tries=None):
    db.execute("INSERT INTO topic_ledger VALUES (?,?,?,?) ON CONFLICT(record_id) DO UPDATE SET state=excluded.state, tries=coalesce(?, tries), ts=excluded.ts", (rid, state, tries or 0, _now(), tries))


def queue(db, rid):
    """A record with no topic yet waits for the worker. Never downgrades a ledger row that already decided."""
    db.execute("INSERT OR IGNORE INTO topic_ledger VALUES (?,'queued',0,?)", (rid, _now()))


def _record_gone(db, rid):
    return not db.execute("SELECT 1 FROM records WHERE id=?", (rid,)).fetchone() or bool(db.execute("SELECT 1 FROM forgotten WHERE hash=?", ("id:" + rid,)).fetchone())


def queue_new(db, rec):
    """Every writer's new record (sync indexing a file, MemoryStore.ingest) passes here: a live decision, rejected, lesson or preference waits for the worker unless an
    attach or a decided ledger row exists (queue never downgrades)."""
    if rec.get("kind") in KINDS and _live(rec):
        queue(db, rec["id"])


def attach(db, rid, tid, via, status="candidate", rev_seen=None, q_ok=0):
    """Attach record `rid` to topic `tid` (a merged topic redirects). One transaction: the read of the current row and the write sit together.
    -> attached | kept (a row of a higher rank, or any row when via=backfill, stays) | stale (rev_seen differs: ask again with a fresh list) | gone (record, topic or hard-forget)."""
    _begin(db)
    if _record_gone(db, rid):
        return "gone"
    t = _topic(db, tid)
    if not t or t[5] == "retired":
        return "gone"
    if rev_seen is not None and t[7] != rev_seen:
        return "stale"
    t, mid = eff(db, tid)
    old = db.execute("SELECT topic_id, via, status FROM topic_attach WHERE record_id=?", (rid,)).fetchone()
    if old and (RANK[via] < RANK[old[1]] or via == "backfill"):
        return "kept"
    if old and old[0] != t[0]:
        db.execute("INSERT INTO topic_attach_log (record_id, topic_id, via, ts) VALUES (?,?,?,?)", (rid, old[0], old[1], _now()))
    if old and old[0] == t[0] and old[2] == "verified":
        status = "verified"
    db.execute("INSERT OR REPLACE INTO topic_attach VALUES (?,?,?,?,?,?,?,?)", (rid, t[0], via, status, int(q_ok), t[7], mid, _now()))
    if via in ("cli", "sync") and t[5] == "candidate":
        db.execute("UPDATE topics SET status='active' WHERE id=?", (t[0],))  # an author's own choice makes the topic real
    set_ledger(db, rid, "attached")
    return "attached"


def drop_record(db, rid, hard=False):
    """A record gone for good (hard forget, deleted source): its attach, attach log and ledger rows go with it. hard=True (the owner's forget) also removes the topics
    only that record kept alive (forget_names). -> {table: rows}"""
    row = db.execute("SELECT topic_id FROM topic_attach WHERE record_id=?", (rid,)).fetchone()
    out = {t: db.execute(f"DELETE FROM {t} WHERE record_id=?", (rid,)).rowcount for t in ("topic_attach", "topic_attach_log", "topic_ledger")}
    if hard and row:
        out["topics"] = forget_names(db, row[0])
    return out


def forget_names(db, tid, origins=("model", "list", "cli", "sync")):
    """After a hard forget: the topic the record was filed under, and the topics merged into it, are text the owner asked to lose when no record holds them any more
    and a writer made their names from record text (origin model, list, cli, sync; thread and write-up names come from their own files). Such topics are deleted with their
    merge rows; a survivor that was merged into one is live again. Aliases and titles go with the row. -> topics deleted"""
    group = descendants(db, tid)
    marks = ",".join("?" * len(group))
    if db.execute(f"SELECT 1 FROM topic_attach WHERE topic_id IN ({marks})", tuple(group)).fetchone():
        return 0  # another record still holds the topic (or one merged into it)
    gone = [i for (i,) in db.execute(f"SELECT id FROM topics WHERE id IN ({marks}) AND origin IN ({','.join('?' * len(origins))})", (*group, *origins))]
    if not gone:
        return 0
    marks = ",".join("?" * len(gone))
    db.execute(f"UPDATE topics SET status='active', merged_into=NULL WHERE merged_into IN ({marks}) AND id NOT IN ({marks})", (*gone, *gone))
    db.execute(f"DELETE FROM topic_merge WHERE from_id IN ({marks}) OR into_id IN ({marks})", (*gone, *gone))
    return db.execute(f"DELETE FROM topics WHERE id IN ({marks})", tuple(gone)).rowcount


def sweep(db):
    """Invariant I1: no attach, log or ledger row outlives its record. -> rows removed"""
    return sum(db.execute(f"DELETE FROM {t} WHERE record_id NOT IN (SELECT id FROM records)").rowcount for t in ("topic_attach", "topic_attach_log", "topic_ledger"))


def sync_front(db):
    """The author's key in a record's payload (remember --topic writes it into the front matter, a hand edit may change it) is the attach: a missing row is made,
    a row of the same or a lower rank that names another topic is replaced (invariant I5). A record from remember or ingest (it has source_system) is via cli, the rest via sync.
    -> rows written"""
    n = 0
    rows = db.execute("SELECT r.id, json_extract(r.payload,'$.topic'), coalesce(json_extract(r.payload,'$.project'),''), json_extract(r.payload,'$.source_system'), "
                      "coalesce(json_extract(r.payload,'$.status'),''), a.topic_id, a.via FROM records r LEFT JOIN topic_attach a ON a.record_id=r.id "
                      "WHERE json_extract(r.payload,'$.topic') IS NOT NULL AND json_extract(r.payload,'$.kind') IN (?,?,?,?)", KINDS).fetchall()
    for rid, topic, project, src, status, have, via in rows:
        if status in DEAD or not norm(topic):
            continue
        new_via = "cli" if src else "sync"
        have_t = eff(db, have)[0] if have is not None else None
        known = db.execute("SELECT id FROM topics WHERE project=? AND name=?", (project, norm(topic))).fetchone()
        if have_t is not None and known and eff(db, known[0])[0][0] == have_t[0]:
            continue  # the row already names this topic
        if have_t is None or RANK[via] <= RANK[new_via]:
            want = known[0] if known else get_or_create(db, project, topic, new_via, status="active")[0]
            n += attach(db, rid, want, new_via, "verified") == "attached"
    return n


# ---- evidence: the code checks that make an attach verified ---------------------------------------------------------

def quote_ok(text, quote):
    """The quote is copied from the record's own text: whitespace and case aside, a run of at least min(3, words of the text) words."""
    words = " ".join(str(quote or "").split()).casefold()
    own = " ".join(str(text or "").split()).casefold()
    return bool(words) and len(words.split()) >= min(3, len(own.split())) and words in own


def pointer_key(ptr):
    """A record's message pointer as a chat-log lookup: an int id, or the `k` key (transcript:<sid>#<uuid> is chat-log key c:<uuid>)."""
    s = str(ptr)
    if s.isdigit():
        return int(s)
    return "c:" + s.rpartition("#")[2] if s.startswith("transcript:") else s


def evidence_ptrs(rec):
    return [p for p in ([rec.get("content_msg")] + [e.get("ref") for e in rec.get("evidence_refs") or [] if isinstance(e, dict)]) if p not in (None, "")]


def resolve_msgs(state, ptrs):
    """{pointer: chat-log message} for the pointers that resolve in the chat log (ids by one read per day file, `k` keys by one scan that stops when all are found)."""
    import memrove_v3_chatlog as chatlog
    import memrove_v3_imports as imports
    imp = {p: {"i": x, **m} for p in ptrs if str(p).startswith("imports:") and (m := imports.get(state, x := str(p).rpartition("#")[2]))}  # a chat export (imports.db) is chat log too
    keys = {p: pointer_key(p) for p in ptrs if not str(p).startswith("imports:")}
    ids = [k for k in keys.values() if isinstance(k, int)]
    found = chatlog.get_many(state, ids) if ids else {}
    want = {k for k in keys.values() if isinstance(k, str)}
    byk = {}
    if want:
        for m in chatlog.messages(state):
            if m.get("k") in want:
                byk[m["k"]] = m
                if len(byk) == len(want):
                    break
    return {**imp, **{p: (found.get(k) if isinstance(k, int) else byk.get(k)) for p, k in keys.items() if (found.get(k) if isinstance(k, int) else byk.get(k))}}


def reverify(db, state):
    """Candidate attaches whose quote check passed and whose message lagged the chat log: now resolved -> verified. -> n"""
    n = 0
    for rid, payload in db.execute("SELECT r.id, r.payload FROM records r JOIN topic_attach a ON a.record_id=r.id WHERE a.status='candidate' AND a.q_ok=1 AND a.via IN ('j2','backfill')").fetchall():
        ptr = json.loads(payload).get("content_msg")
        if ptr and resolve_msgs(state, [ptr]):
            n += db.execute("UPDATE topic_attach SET status='verified' WHERE record_id=? AND status='candidate'", (rid,)).rowcount
    return n


# ---- the model step (backfill, daily queue, J2) ---------------------------------------------------------------------

# Backfill files records only under topics list-building made. Seed topics (author keys, write-up and thread names) are task or product names and keep only their own
# records: gate 2026-11-28, Codex-blind, backfill picks were right on list topics 114 of 124, on seed topics 60 of 76 (docs/state/2026-11-28-topic-gates.md).
BACKFILL_ORIGINS = ("list",)


def topic_list(db, project, cap=LIST_CAP, origins=None):
    """-> [(id, name, aliases, rev, full)] of the project's live topics (of `origins` when given), the most used first; full = it holds CEILING records and takes no more.
    LIST_CAP is above any list a project may keep, so every topic reaches the prompt."""
    only = f" AND t.origin IN ({','.join('?' * len(origins))})" if origins else ""
    return [(i, n, _aliases(a)[:3], rev, c >= CEILING) for i, n, a, rev, c in db.execute(
        "SELECT t.id, t.name, t.aliases, t.rev, (SELECT count(*) FROM topic_attach a WHERE a.topic_id=t.id) c FROM topics t WHERE t.project=? AND t.status IN ('candidate','active')"
        + only + " ORDER BY c DESC, t.id LIMIT ?", (project or "", *(origins or ()), cap))]


FULL = " [FULL: takes no more records; if it is the only fit, answer topic 0 and nofit]"


def list_block(shown):
    return "TOPICS (closed list; ids are the answer):\n" + ("\n".join(f"T{i} {n}" + (f" | also: {', '.join(a)}" if a else "") + (FULL if full else "") for i, n, a, _, full in shown) or "(none yet)")


def _verdict(db, rid, rec, ans, shown, state, msgs, via):
    """One record's answer -> ledger state. `shown` {topic id: rev at the time the list was read}. Closed list: a topic id the list held, `nofit` (a lasting subject the list
    lacks), `none` (no lasting subject); a name in `new` is never read. A topic already at CEILING records takes no more (nofit: the list needs a narrower topic). Never calls the model."""
    if not isinstance(ans, dict):
        return "invalid"
    tid = ans.get("topic")
    if isinstance(tid, str) and re.fullmatch(r"T\d+", tid):
        tid = int(tid[1:])
    if isinstance(tid, int) and not isinstance(tid, bool) and tid != 0:
        if tid not in shown:
            return "invalid"  # an id the list did not hold
        rev, t = shown[tid], eff(db, tid)[0]
        if t and db.execute("SELECT count(*) FROM topic_attach WHERE topic_id=? AND record_id<>?", (t[0], rid)).fetchone()[0] >= CEILING:
            return "nofit"
    elif ans.get("nofit") is True:
        return "nofit"
    elif ans.get("none") is True:
        return "none"  # only the explicit fields are verdicts; topic 0 with neither is no answer: a try
    else:
        return "invalid"
    ptr = rec.get("content_msg")
    ok = quote_ok(rec.get("text"), ans.get("quote"))
    r = attach(db, rid, tid, via, "verified" if ok and (not ptr or msgs.get(ptr)) else "candidate", rev, ok)
    return "unknown" if r == "stale" else "attached" if r in ("attached", "kept") else "gone"


def apply_answer(db, state, items, data, shown, via):
    """items [(rid, rec)] in the order shown (numbered from 1); data the model's JSON. One write transaction. -> {state: n}"""
    ans = {x.get("n"): x for x in (data or {}).get("items", []) if isinstance(x, dict)} if isinstance(data, dict) else {}
    msgs = resolve_msgs(state, [p for _, r in items if (p := r.get("content_msg"))])
    _begin(db)
    out = {}
    project = items[0][1].get("project") or "" if items else ""
    grown = bool({i for i, *_ in topic_list(db, project, origins=BACKFILL_ORIGINS if via == "backfill" else None)} - set(shown))  # compare like with like: backfill is shown list topics only
    for n, (rid, rec) in enumerate(items, 1):
        s = _verdict(db, rid, rec, ans.get(n), shown, state, msgs, via)
        if s == "nofit" and grown:
            s = "unknown"  # a topic was made while the model answered: it may fit, ask again with the fresh list (the reopen only reaches rows written before it)
        if s == "gone":
            if _record_gone(db, rid):  # a retired topic is not the record's end: its other rows stay, the next ask uses a list without that topic
                drop_record(db, rid)
        elif s in ("none", "nofit"):
            set_ledger(db, rid, s)
        elif s in ("unknown", "invalid"):  # unknown: the list was stale (no try); invalid: no answer, or an id it was not shown (a try)
            tries = (db.execute("SELECT tries FROM topic_ledger WHERE record_id=?", (rid,)).fetchone() or (0,))[0] + (s == "invalid")
            s = "failed" if tries >= MAX_TRIES else "unknown"
            set_ledger(db, rid, s, tries)
        out[s] = out.get(s, 0) + 1
    return out


def _payload(items, shown):
    return list_block(shown) + "\n\nRECORDS:\n" + "\n".join(f"[{n}] {r.get('kind')}: {' '.join(str(r.get('text') or '').split())[:300]}" for n, (_, r) in enumerate(items, 1))


def spread(db, rows, n=SAMPLE):
    """At most n of rows [(rid, rec)], taken one per session in turn (a session count over n is thinned evenly), so no session and no period fills the sample: `eligible` is newest first."""
    by = {}
    for x in rows:
        by.setdefault(alias.canon(db, x[1].get("session")), []).append(x)
    groups = sorted(by.values(), key=lambda g: min(str(r.get("valid_from") or "") for _, r in g))
    if len(groups) > n:
        groups = [groups[i * len(groups) // n] for i in range(n)]
    out, k = [], 0
    while len(out) < n and any(k < len(g) for g in groups):
        out += [g[k] for g in groups if k < len(g)]
        k += 1
    return out[:n]


def build_list(connect, project, pool, call):
    """One list-building call over a project's unplaced pool: Haiku reads short titles (a sample spread over the sessions) and proposes subjects, each with the numbers of the
    titles it holds. Code keeps a proposal that holds 2 to CEILING of the sample's titles (fewer is a singleton, more is an area: dropped and counted, never split into
    numbered pieces) and stores it as a candidate topic with origin `list`; a name already in the list is not made twice.
    call(payload, n_titles) -> the model's JSON or None. -> {"made": [topic id], "dropped": {why: n}}, or None when the call gave no answer"""
    with connect() as db:
        sample = spread(db, pool)
        shown = topic_list(db, project, origins=BACKFILL_ORIGINS)
        have = [n + (" [FULL]" if f else "") for _, n, _, _, f in shown]
        full = {n for _, n, _, _, f in shown if f}
    payload = ("EXISTING TOPICS (do not repeat):\n" + ("\n".join(have) or "(none)") + "\n\nTITLES:\n"
               + "\n".join(f"[{n}] {_one(r.get('text'), 90)}" for n, (_, r) in enumerate(sample, 1)))
    data = call(payload, len(sample))
    if data is None:
        return None
    out = {"made": [], "dropped": {}}
    with connect() as db:
        _begin(db)
        for t in (data.get("topics") if isinstance(data, dict) else None) or []:
            name = str(t.get("name") or "").strip() if isinstance(t, dict) else ""
            nums = {x for x in (t.get("records") if isinstance(t, dict) and isinstance(t.get("records"), list) else []) if isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= len(sample)}
            why = "name" if not norm(name) or len(name) > 60 else "broad" if len(nums) > CEILING else "thin" if len(nums) < 2 else ""
            under = norm(t.get("under")) if isinstance(t, dict) else ""  # the full topic this subject was split from: only a topic that was shown full counts
            if why:
                out["dropped"][why] = out["dropped"].get(why, 0) + 1
            else:
                parent = (db.execute("SELECT id FROM topics WHERE project=? AND name=? AND status IN ('candidate','active')", (project or "", under)).fetchone() or (None,))[0] if under in full else None
                tid, created = get_or_create(db, project, name, "list", parent=parent)
                out["made"] += [tid] * created
    return out


def usable(db, rows):
    """rows [(rid, rec)] without the projects a list cannot be built for: `unknown` or no project, and projects whose records come from fewer than 2 sessions (a topic is
    a position over sessions; one session's titles only summarise it). -> (kept rows, {project: reason})"""
    out = {}
    for p in {r.get("project") or "" for _, r in rows}:
        if p in ("", "unknown"):
            out[p] = "no project name"
            continue
        sess = {alias.canon(db, s) for (s,) in db.execute("SELECT DISTINCT json_extract(payload,'$.session') FROM records WHERE json_extract(payload,'$.project')=? AND json_extract(payload,'$.kind') IN (?,?,?,?)", (p, *KINDS)) if s}
        if len(sess) < 2:
            out[p] = f"{len(sess)} session"
    return [x for x in rows if (x[1].get("project") or "") not in out], out


def run_batches(engine, vault, state, rows, via="backfill", root=None, budget=None, stop_after=None):
    """rows [(rid, rec)]: one model call per project and BATCH records, the project's whole topic list in the prompt. Stops on a cap or a disabled model (the rest stay as they were).
    An outage marks the batch `unknown` (requeued, no try counted); a refused or unparsable answer splits the batch in halves and asks again, and only a batch of one
    counts a try (one bad record must not fail its neighbours).
    The list comes first: a project with no topic (cold start) gets a list-building call over its rows; a batch whose no-fit share is over NOFIT_RATE stops the project's
    attaching, builds on the project's no-fit pool and resumes (the new topics reopen those records). At most MAX_ROUNDS list calls per project and run; a project that still
    does not fit is left (`needs_list`), its records stay `nofit`.
    -> {"calls", "stopped", "lists", "topics_made", "dropped", state: n, "needs_list": [project], "list_failed": [project], "list_too_long": [project]}"""
    import memrove_v3_llm as llm
    import memrove_v3_queue as queue_
    res = {"calls": 0, "stopped": ""}
    by_project = {}
    for rid, rec in rows:
        by_project.setdefault(rec.get("project") or "", []).append((rid, rec))

    def ask(job, payload, meta, st):
        data = llm.call(state, vault, job, payload, root, budget=budget, system=llm.SYSTEM[job], status=st, meta=meta)
        res["calls"] += st.get("reason") not in ("disabled", "budget", "cap", "reserved")
        if data is None and st.get("reason") != "failed":
            res["stopped"] = st.get("reason", "")
        return data

    def capped():
        if stop_after and res["calls"] >= stop_after:
            res["stopped"] = "calls"
        return bool(res["stopped"])

    for project, group in sorted(by_project.items()):
        with engine.store._connect() as db:
            if len(topic_list(db, project, LIST_CAP + 1)) > LIST_CAP:
                res.setdefault("list_too_long", []).append(project)
                continue
            cold = not topic_list(db, project, origins=BACKFILL_ORIGINS)
        st = {"rounds": 0, "todo": [group[i:i + BATCH] for i in range(0, len(group), BATCH)], "made": []}

        def build(pool):
            """-> True when the project goes on (new topics exist), False when it is left."""
            if len(pool) < MIN_POOL:
                return False
            if st["rounds"] >= MAX_ROUNDS:
                res.setdefault("needs_list", []).append(project)
                return False
            st["rounds"] += 1
            got = build_list(engine.store._connect, project, pool, lambda payload, n: ask("topiclist", payload, {"titles": n, "pool": len(pool)}, {}))
            if got is None:
                if not res["stopped"]:
                    res.setdefault("list_failed", []).append(project)
                return False
            res["lists"] = res.get("lists", 0) + 1
            res["topics_made"] = res.get("topics_made", 0) + len(got["made"])
            dropped = res.setdefault("dropped", {})  # the right side of an assignment runs first: res["dropped"] must exist before it is read
            for k, v in got["dropped"].items():
                dropped[k] = dropped.get(k, 0) + v
            st["made"] += got["made"]
            if not got["made"]:
                res.setdefault("needs_list", []).append(project)
                return False
            with engine.store._connect() as db:  # the no-fit records the new topics reopened join what is left to ask
                asked = {rid for c in st["todo"] for rid, _ in c}
                back = [(i, r) for i, r in pool if i not in asked and (db.execute("SELECT state FROM topic_ledger WHERE record_id=?", (i,)).fetchone() or ("",))[0] == "queued"]
            left = [x for c in st["todo"] for x in c] + back
            st["todo"] = [left[i:i + BATCH] for i in range(0, len(left), BATCH)]
            return True

        go = not cold or build(group)
        if res["stopped"] or capped():
            return res
        while go and st["todo"]:
            items = st["todo"].pop(0)
            with engine.store._connect() as db:
                shown = topic_list(db, project, origins=BACKFILL_ORIGINS)
            call_st = {}
            data = ask("topic", _payload(items, shown), {"records": len(items)}, call_st)
            if data is None:
                if call_st.get("reason") != "failed":
                    return res
                verdict = queue_.verdict(call_st.get("err"))
                if verdict and len(items) > 1:  # the answer was refused or unparsable: find the record that causes it; the calls stay under the caps llm.call enforces
                    half = len(items) // 2
                    st["todo"][:0] = [items[:half], items[half:]]
                else:
                    with engine.store._connect() as db:
                        _begin(db)
                        for rid, _ in items:
                            tries = (db.execute("SELECT tries FROM topic_ledger WHERE record_id=?", (rid,)).fetchone() or (0,))[0] + verdict
                            set_ledger(db, rid, "failed" if tries >= MAX_TRIES else "unknown", tries)
                        res["unknown"] = res.get("unknown", 0) + len(items)
                    if not verdict:
                        res["stopped"] = "outage"  # every later call would hit the same wall
                        return res
                if capped():
                    return res
                continue
            with engine.store._connect() as db:
                got = apply_answer(db, state, items, data, {i: rev for i, _, _, rev, _ in shown}, via)
            for k, v in got.items():
                res[k] = res.get(k, 0) + v
            if capped():
                return res
            if len(items) >= MIN_POOL and got.get("nofit", 0) / len(items) > NOFIT_RATE:  # a tail or a halved retry under MIN_POOL is no signal; the list does not describe this project: build before more attaching
                with engine.store._connect() as db:
                    pool = eligible(db, project, states=("nofit",))
                go = build(pool)
                if res["stopped"] or capped():
                    return res
        if st["made"]:  # a topic the list call made and no record ended up under is clutter, not a subject
            with engine.store._connect() as db:
                _begin(db)
                db.execute(f"DELETE FROM topics WHERE id IN ({','.join('?' * len(st['made']))}) AND status='candidate' AND NOT EXISTS (SELECT 1 FROM topic_attach WHERE topic_id=topics.id)", st["made"])
    return res


def _live(rec):
    return rec.get("status") not in DEAD and rec.get("visibility") != "private" and not rec.get("valid_to")


def eligible(db, project=None, states=None):
    """Live decision/rejected/lesson/preference records with no attach row and no final ledger row (states=('queued','unknown') -> only those). -> [(id, payload)], newest first.
    Two IN-subqueries over small tables: the records scan runs once (checked by EXPLAIN in tests)."""
    final = "('none','attached','failed','nofit')" if states is None else None
    q = ("SELECT r.id, r.payload FROM records r WHERE json_extract(r.payload,'$.kind') IN (?,?,?,?) AND json_extract(r.payload,'$.valid_to') IS NULL "
         "AND r.id NOT IN (SELECT record_id FROM topic_attach) AND ")
    q += f"r.id NOT IN (SELECT record_id FROM topic_ledger WHERE state IN {final})" if states is None else f"r.id IN (SELECT record_id FROM topic_ledger WHERE state IN ({','.join('?' * len(states))}))"
    out = [(i, json.loads(p)) for i, p in db.execute(q, (*KINDS, *(states or ())))]
    out = [(i, r) for i, r in out if _live(r) and project in (None, r.get("project") or "")]
    return sorted(out, key=lambda x: (str(x[1].get("valid_from") or ""), x[0]), reverse=True)


def run_queue(engine, vault, state, root=None):
    """Daily worker: records the writers queued (remember without a topic, J2 windows the model left out) and the ones an outage left unknown. One call per project at most 2 projects."""
    with engine.store._connect() as db:
        _begin(db)
        alias.rebuild(db, state)
        rows = usable(db, eligible(db, states=("queued", "unknown")))[0][:BATCH * 2]  # before the cut: a left-out project's rows must not fill it
    res = run_batches(engine, vault, state, rows, "backfill", root) if rows else {}
    with engine.store._connect() as db:
        _begin(db)
        res["verified"] = reverify(db, state)
    return res


def backfill(engine, vault, state, dry_run=False, limit=None, project=None, root=None, max_calls=None, reseed=False):
    """`memrove topic backfill`: attach the live records that have no topic. Seeds the spine once first. Under llm.lock; the daily cap applies unless max_calls gives
    the run its own. dry_run writes nothing and calls nothing. -> counts"""
    import memrove_v3_llm as llm

    def plan():
        with engine.store._connect() as db:
            every = eligible(db, project)
            rows, left_out = usable(db, every)
            count = lambda rs: {p: sum(1 for _, r in rs if (r.get("project") or "") == p) for p in {r.get("project") or "" for _, r in rs}}
            per, nofit = count(rows), count(eligible(db, project, states=("nofit",)))
            by = {}
            for p, n in sorted(per.items(), key=lambda kv: -kv[1]):
                topics = len(topic_list(db, p, LIST_CAP + 1, origins=BACKFILL_ORIGINS))
                small = topics == 0 and n < MIN_POOL  # run_batches builds no list from fewer than MIN_POOL records and asks no one against an empty list
                attach_calls = 0 if small else -(-n // BATCH)
                list_calls = int(topics == 0 and n >= MIN_POOL)  # an estimate: a trigger on a poor list may add rounds, at most MAX_ROUNDS
                by[p] = {"unplaced": n + nofit.get(p, 0), "nofit": nofit.get(p, 0), "topics": topics, "list_building": f"cold start, under {MIN_POOL} records: left" if small else "cold start" if topics == 0 else f"on trigger (batch no-fit rate over {NOFIT_RATE})",
                         "list_calls": list_calls, "attach_calls": attach_calls, "calls_needed": list_calls + attach_calls}
            excluded = {p: {"records": count(every)[p], "why": why} for p, why in sorted(left_out.items())}
            counts = {"topics": db.execute("SELECT count(*) FROM topics").fetchone()[0], "attached": db.execute("SELECT count(*) FROM topic_attach").fetchone()[0]}
        rows = rows[:limit] if limit else rows
        return rows, {"to_attach": len(rows), "by_project": by, "excluded": excluded, "batch": BATCH, "calls_needed": sum(v["calls_needed"] for v in by.values()), **counts}
    rows, out = plan()
    if dry_run or not rows and not reseed:
        return {**out, "dry_run": dry_run}
    lock = llm._locked(state)
    if not lock:
        raise RuntimeError("another memrove worker holds llm.lock; run backfill when it has finished")
    try:
        seeded = seed(engine, vault, state, force=reseed)  # first: it attaches records and makes topics, so the rows and the first lists are read after it
        rows, out = plan()
        out["seed"] = seeded
        out["run"] = run_batches(engine, vault, state, rows, "backfill", root, {"left": max_calls, "calls": 0, "cost": 0.0} if max_calls else None)
        with engine.store._connect() as db:
            _begin(db)
            out["verified"] = reverify(db, state)
    finally:
        lock.release()
    return out


def undo_model(db, via="backfill", dry_run=False, origin="model"):
    """`memrove topic undo-model --via backfill`: take back the attaches a model wrote to topics a model named (origin=model, the open `new` field this build removed).
    Each such attach row goes (logged in topic_attach_log as the row it was, via `undo:<via>`), its ledger row is queued again so the record can be asked again, and a
    topic nothing else holds is deleted (forget_names: merge rows included). Attaches to thread, write-up, list, cli and sync topics stay, so do attaches of any other via.
    Idempotent: a second run finds nothing. dry_run only counts. -> {"attaches", "topics", "ledger_rows", "kept": {origin: attaches left}}"""
    if via not in ("backfill", "j2"):
        raise ValueError("--via is backfill or j2 (the two writers a model answer can come from)")
    if origin not in ("model", "cli", "writeup", "thread"):  # seed origins: backfill no longer files under them (BACKFILL_ORIGINS); the topics stay, the records are asked again
        raise ValueError("--origin is model, cli, writeup or thread")
    rows = db.execute("SELECT a.record_id, a.topic_id FROM topic_attach a JOIN topics t ON t.id=a.topic_id WHERE a.via=? AND t.origin=?", (via, origin)).fetchall()
    tids = sorted({t for _, t in rows})
    kept = dict(db.execute("SELECT t.origin, count(*) FROM topic_attach a JOIN topics t ON t.id=a.topic_id WHERE NOT (a.via=? AND t.origin=?) GROUP BY t.origin", (via, origin)).fetchall())
    if dry_run:  # the topics forget_names would delete: a touched topic whose group holds no attach once these rows are gone, and the model-made topics of that group
        gone, taken = set(), {rid for rid, _ in rows}
        for t in tids:
            group = descendants(db, t)
            if not any(r not in taken for (r,) in db.execute(f"SELECT record_id FROM topic_attach WHERE topic_id IN ({','.join('?' * len(group))})", tuple(group))):
                gone |= {i for (i,) in db.execute(f"SELECT id FROM topics WHERE id IN ({','.join('?' * len(group))}) AND origin='model'", tuple(group))} if origin == "model" else set()
        return {"attaches": len(rows), "topics": len(gone), "ledger_rows": len(rows), "kept": kept, "dry_run": True}
    _begin(db)
    for rid, tid in rows:
        db.execute("INSERT INTO topic_attach_log (record_id, topic_id, via, ts) VALUES (?,?,?,?)", (rid, tid, "undo:" + via, _now()))
        db.execute("DELETE FROM topic_attach WHERE record_id=?", (rid,))
        set_ledger(db, rid, "queued", 0)
    return {"attaches": len(rows), "topics": sum(forget_names(db, t, ("model",)) for t in tids) if origin == "model" else 0, "ledger_rows": len(rows), "kept": kept, "dry_run": False}


# ---- J2: a topic per record the window writes -----------------------------------------------------------------------

def j2_snapshot(engine, project):
    """The topic list shown to one J2 window -> [(id, name, aliases, rev, full)]; [] when the store has no topics table or no topic."""
    try:
        with engine.store._connect() as db:
            return topic_list(db, project)
    except sqlite3.OperationalError as exc:
        if NOT_FOUND not in str(exc):
            raise
        return []


def j2_apply(engine, state, project, shown, made, attach_answers):
    """made [(rid, kind, n)] the records the window wrote (n = index in the model's own list); attach_answers the `attach` list of its JSON.
    Each made record gets the model's topic from the closed list (candidate or verified by code); no answer, topic 0 or a name -> queued for the backfill worker, which owns the lists.
    A topic at CEILING records answers nofit: that record waits as `nofit` for a narrower topic."""
    ci = lambda n: int(n) if isinstance(n, int) and not isinstance(n, bool) or isinstance(n, str) and n.isascii() and n.isdigit() else None
    ans = {(a.get("kind"), ci(a.get("n"))): {"topic": a.get("topic"), "quote": a.get("span")} for a in attach_answers or [] if isinstance(a, dict)}
    rev = {i: r for i, _, _, r, _ in shown}
    with engine.store._connect() as db:
        _begin(db)
        for rid, kind, n in made:
            rec = _rec(db, rid)
            if rec is None or db.execute("SELECT 1 FROM topic_attach WHERE record_id=?", (rid,)).fetchone():
                continue  # a recurrence of an earlier inference keeps the topic it has
            s = _verdict(db, rid, rec, ans.get((kind, n)), rev, state, resolve_msgs(state, [p for p in [rec.get("content_msg")] if p]), "j2")
            if s == "nofit":
                set_ledger(db, rid, "nofit")
            elif s in ("unknown", "invalid") and not db.execute("SELECT 1 FROM topic_attach WHERE record_id=?", (rid,)).fetchone():
                queue(db, rid)  # the window left it out, or the list moved: the worker asks again


# ---- seed -----------------------------------------------------------------------------------------------------------

def seed(engine, vault, state, force=False):
    """Once: topics from the threads (threads-index.json and Threads.md), the keys records already carry (heads topics) and the write-up topics that recur;
    the J3 doc keyword tags (links rel=topic) are counted against them, not imported (they are free words, up to 5 per doc). Idempotent, marked in `metadata`."""
    with engine.store._connect() as db:
        _begin(db)
        if not force and db.execute("SELECT 1 FROM metadata WHERE key='topic_seed'").fetchone():
            return {"already": True}
        res = {"threads": 0, "thread_records": 0, "heads": 0, "writeups": 0}
        bad = []  # inputs that exist but could not be read: the seed is then not marked done (`topic backfill --reseed` runs it again; its writes are idempotent)
        try:
            idx = json.loads((Path(state) / "threads-index.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            idx = {}  # no index yet: nothing to seed from it
        except (OSError, ValueError):
            idx, bad = {}, bad + ["threads-index.json"]
        threads = {tid: (t.get("project") or "", t.get("title") or "", t.get("status")) for tid, t in (idx.get("threads") or {}).items() if isinstance(t, dict)}
        try:
            import memrove_v3_threads as th
            import memrove_v3_llm as llm
            path = llm._companion_file(vault, "Threads.md")
            text = path.read_text(encoding="utf-8") if path and path.exists() else ""
            for *_, d, _t in th.threads(text) if text else ():
                m = th.THREAD_RE.search(d["mark"]) if d else None
                if m:
                    threads.setdefault(m[1], (th._proj(m), d["title"], None))
        except (OSError, ValueError, KeyError) as exc:
            print(f"memrove: Threads.md not read for the topic seed: {type(exc).__name__}", file=sys.stderr)
            bad.append("Threads.md")
        made = {}
        for tid, (project, title, _status) in threads.items():
            if norm(title):
                made[tid], created = get_or_create(db, project, title, "thread", title)
                res["threads"] += created
                row = _topic(db, made[tid])
                if tid not in _aliases(row[4]):
                    db.execute("UPDATE topics SET aliases=? WHERE id=?", (json.dumps(_aliases(row[4]) + [tid]), made[tid]))
        for rid, tid in (idx.get("records") or {}).items():
            if tid in made and db.execute("SELECT 1 FROM records WHERE id=?", (rid,)).fetchone() and attach(db, rid, made[tid], "j2", "candidate") == "attached":
                res["thread_records"] += 1
        res["heads"] = sync_front(db)
        res["writeups"] = _seed_writeups(db, state, bad)
        res["links_topic_overlap"] = _links_overlap(db)
        res["aliases_added"] = alias.rebuild(db, state)
        if bad:
            res["partial"] = bad
        else:
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('topic_seed', ?)", (_now(),))
    return res


def _seed_writeups(db, state, bad):
    """Write-up front-matter topics (keyed, at least two write-ups of one project) become topics of their own."""
    try:
        import memrove_v3_heads as heads
        import memrove_v3_docsearch as ds
        entries = [e for e in heads.entries(state) if e["kind"] == "writeup" and e["keyed"] and e["topic"]]
        missing = [r.name for r in ds.repos() if not r.is_dir()]  # a configured docs repo that is not mounted reads as "no write-ups"
        bad += [f"docs repo {n} missing" for n in missing]
    except Exception as exc:  # an unreadable docs repo: the other seeds stand, the marker does not
        print(f"memrove: write-up topics not read for the seed: {type(exc).__name__}", file=sys.stderr)
        bad.append("write-ups")
        return 0
    count = {}
    for e in entries:
        count[(e["project"], e["topic"])] = count.get((e["project"], e["topic"]), 0) + 1
    return sum(get_or_create(db, p, t, "writeup", status="active")[1] for (p, t), n in count.items() if n >= 2 and norm(t))


def _links_overlap(db):
    """How many J3 doc keyword tags (links rel=topic, dst `topic:<word>`) equal a topic name: the read that decides whether the two are one thing. They are not: they tag docs, with free words."""
    try:
        tags = {r[0].partition(":")[2] for r in db.execute("SELECT DISTINCT dst FROM links WHERE rel='topic'")}
    except sqlite3.OperationalError:
        return {"tags": 0, "equal_to_a_topic": 0}
    names = {r[0] for r in db.execute("SELECT name FROM topics")}
    return {"tags": len(tags), "equal_to_a_topic": len(tags & names)}


# ---- the walk -------------------------------------------------------------------------------------------------------

def _day(r):
    return str(r.get("valid_from") or r.get("recorded_at") or r.get("updated_at") or "")[:10]


def _one(text, n=110):
    t = " ".join(str(text or "").split())
    return t if len(t) <= n else t[:n - 1] + "…"


def _rec(db, rid):
    row = db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
    return json.loads(row[0]) if row else None


def positions(db, state, topic):
    """Dated positions of a topic and the topics merged into it: attached records (and the records they replace, found through `supersedes`), plus the write-ups
    whose front-matter topic is one of its names. -> sorted [dict]"""
    ids = descendants(db, topic[0])
    names = set()
    for t in (_topic(db, i) for i in ids):
        names |= {t[2]} | {norm(a) for a in _aliases(t[4])}
    seen, out = set(), []
    marks = db.execute(f"SELECT a.record_id, a.status, a.via FROM topic_attach a WHERE a.topic_id IN ({','.join('?' * len(ids))})", tuple(ids)).fetchall()
    todo = [(rid, st, via, False) for rid, st, via in marks]
    while todo:
        rid, st, via, chain = todo.pop()
        rec = None if rid in seen else _rec(db, rid)
        seen.add(rid)
        if not rec or rec.get("status") in ("deleted_by_user", "source_missing"):
            continue
        out.append({"day": _day(rec), "kind": rec.get("kind"), "id": rid, "text": rec.get("text"), "closed": rec.get("valid_to"), "by": rec.get("superseded_by") or [],
                    "status": st, "via": via, "chain": chain, "rec": rec})
        todo += [(s.removeprefix("rec:"), "chain", "chain", True) for s in rec.get("supersedes") or [] if s.removeprefix("rec:") not in seen]
    try:
        import memrove_v3_heads as heads
        for e in heads.entries(state, topic[1] or None):
            if e["kind"] == "writeup" and e["project"] == topic[1] and e["keyed"] and norm(e["topic"]) in names:
                out.append({"day": e["day"], "kind": "writeup", "id": e["ref"], "text": e["decision"], "closed": None, "by": [], "status": e["status"], "via": "writeup", "chain": False, "rec": {}})
    except Exception as exc:  # write-ups are files outside the snapshot; an unreadable docs repo costs those lines only, and the output says so
        out.append({"day": "", "kind": "note", "id": "", "text": f"write-ups not read ({type(exc).__name__})", "closed": None, "by": [], "status": "", "via": "", "chain": False, "rec": {}})
    return sorted(out, key=lambda p: (p["day"], p["id"]))


def _fit(head, lines, tokens, hint):
    """head + as many lines as fit in `tokens` (4 characters a token): the oldest line and the newest ones, each gap said in one line."""
    room = tokens * 4 - sum(len(x) + 1 for x in head) - 90
    if sum(len(x) + 1 for x in lines) <= room:
        return head + lines
    keep = {0} if lines else set()
    room -= len(lines[0]) + 1 if lines else 0
    for i in range(len(lines) - 1, 0, -1):
        if room < len(lines[i]) + 1:
            break
        keep.add(i)
        room -= len(lines[i]) + 1
    out, prev = [], -1
    for i in sorted(keep) + [len(lines)]:
        if i - prev > 1:
            out.append(f"  … {i - prev - 1} positions left out ({hint})")
        if i < len(lines):
            out.append(lines[i])
        prev = i
    return head + out


def _pos_line(p, msgs):
    ptrs = evidence_ptrs(p["rec"])
    ids = [str(m["i"]) for m in (msgs.get(x) for x in ptrs) if m][:2]
    mark = "" if p["status"] in ("verified", "", "open", "done", "chain") or p["via"] == "writeup" else " (candidate)"
    gone = (f" [replaced by {', '.join('rec:' + b.removeprefix('rec:') for b in p['by'][:2])} {p['closed'] or ''}]" if p["by"] else f" [closed {p['closed']}]" if p["closed"] else "")
    return f"  {p['day']} {str(p['kind'])[:8]:8} {('rec:' + p['id']) if p['kind'] != 'writeup' else p['id']} {_one(p['text'])}{mark}{gone}" + (f" | msg {' '.join(ids)}" if ids else "")


def _pool(db, project):
    """Live topics with the ids of the records attached to them -> [(id, project, name, title, [record id])]: the project's, or every project's when it has none."""
    rows = db.execute("SELECT id, project, name, title FROM topics WHERE status IN ('candidate','active')").fetchall()
    rows = [t for t in rows if project is None or t[1] == project] or rows
    att = {}
    for rid, tid in db.execute("SELECT record_id, topic_id FROM topic_attach"):
        att.setdefault(tid, []).append(rid)
    return [(*t, att.get(t[0], [])) for t in rows]


def closest(pool, state, query, embedder=None, k=5):
    """The topics nearest the query by meaning, for a query whose words match no topic name (the owner asks in Turkish, names are English). The query is embedded by the model
    `memrove search` uses (EmbeddingGemma 2 behind the daemon) and compared with the vectors of each topic's attached records (the cache `sync` keeps): a topic's score is the mean
    cosine of its 3 nearest records. A topic with no vectored record is scored by its name and title, embedded now.
    shortcut: names of topics that hold records are not embedded (the daemon needs about 0.2 s a text); cache name vectors in vectors.sqlite3 when a name must match without its records.
    -> [(score, id, name, project, n records)] best first, or None when the embedder does not answer."""
    import memrove_v3_embed as E
    emb = embedder or E.DaemonEmbedder(timeout=3)
    try:
        qv = emb.embed_query([query])[0]
        vecs = E.VecStore(state, readonly=True).load(emb.name)
        score = {t[0]: sorted((E.cosine(qv, vecs[r]) for r in t[4] if r in vecs), reverse=True)[:3] for t in pool}
        bare = [t for t in pool if not score[t[0]]]
        for t, v in zip(bare, emb.embed([" ".join(dict.fromkeys([t[2].replace("-", " "), t[3]])) for t in bare]) if bare else []):
            score[t[0]] = [E.cosine(qv, v)]
    except (OSError, ValueError, KeyError):  # the daemon is off or slow: the caller says so
        return None
    return sorted(((sum(score[t[0]]) / len(score[t[0]]), t[0], t[2], t[1], len(t[4])) for t in pool), reverse=True)[:k]


def walk(store, state, query, project=None, budget=BUDGET_TOKENS, between=None, embedder=None):
    """`memrove topic <query>`: the matched topics, aliases, and their positions over time with the message ids `memrove zoom <id> 1` opens. One read transaction.
    No name matches: the topics nearest by meaning (`closest`) are listed with their ids and the nearest is walked."""
    pool = []
    with store._connect() as db:
        db.execute("BEGIN")
        try:
            hit = match(db, query, project)
            if not hit and project is not None:
                hit = match(db, query)
            if not hit:
                pool = _pool(db, project)
        except sqlite3.OperationalError as exc:
            if NOT_FOUND not in str(exc):
                raise
            return "no topics yet: run `memrove sync`, then `memrove topic backfill`"
        if between:
            between()  # tests: a writer commits here; the reads below must still see the snapshot taken above
        shown = []
        for t in hit[:3]:
            pos = positions(db, state, t)
            sessions = {alias.canon(db, p["rec"]["session"]) for p in pos if p["rec"].get("session")}
            fam = tuple(descendants(db, t[0]))
            kids = db.execute(f"SELECT id, name, (SELECT count(*) FROM topic_attach a WHERE a.topic_id=topics.id) c FROM topics WHERE parent IN ({','.join('?' * len(fam))}) "
                              "AND status IN ('candidate','active') ORDER BY c DESC, id", fam).fetchall()  # the narrower topics split off a full one
            shown.append((t, pos, len(sessions), [_topic(db, i)[2] for i in fam if i != t[0]], kids))
    if not hit:
        near = closest(pool, state, query, embedder) if pool else []
        if not near:
            return f"no topic matches {query!r}" + (" (the model daemon is off, so meaning search did not run)" if near is None else "") + "; `memrove topic --list` shows them"
        lines = [f"no topic name matches {query!r}; closest by meaning:"] + [f"  t{i} {n} [{p or '-'}] {c} records" for _, i, n, p, c in near]
        return "\n".join(lines + ["", walk(store, state, f"t{near[0][1]}", None, budget)])
    msgs = resolve_msgs(state, [p for _, pos, _, _, _ in shown for x in pos for p in evidence_ptrs(x["rec"])])
    blocks = []
    for t, pos, nsess, merged_names, kids in shown:
        days = [p["day"] for p in pos if p["day"]]
        head = [f"topic t{t[0]} {t[2]} [{t[5]}] project {t[1] or '-'}  aliases: {', '.join(_aliases(t[4]) + merged_names) or '-'}",
                f"  {len(pos)} positions, {nsess} sessions" + (f", {min(days)}..{max(days)}" if days else "")]
        if kids:
            head.append("  narrower: " + ", ".join(f"t{i} {n} ({c})" for i, n, c in kids[:8]) + (f", {len(kids) - 8} more" if len(kids) > 8 else ""))
        blocks += _fit(head, [_pos_line(p, msgs) for p in pos], max(budget // min(len(shown), 3), 200), f"memrove topic t{t[0]} --budget N")
    return "\n".join(blocks)


def listing(store, project=None, budget=BUDGET_TOKENS):
    """`memrove topic --list`: id, name, status, project, positions (attached records) and aliases; the biggest first, under the budget."""
    with store._connect() as db:
        try:
            rows = db.execute("SELECT t.id, t.name, t.status, t.project, t.aliases, (SELECT count(*) FROM topic_attach a WHERE a.topic_id=t.id) c FROM topics t "
                              "WHERE t.status IN ('candidate','active')" + (" AND t.project=?" if project is not None else "") + " ORDER BY c DESC, t.id", (project,) if project is not None else ()).fetchall()
        except sqlite3.OperationalError as exc:
            if NOT_FOUND not in str(exc):
                raise
            return "no topics yet"
    lines = [f"t{i} {n} [{s}] {p or '-'} {c} records" + (f" | also: {', '.join(_aliases(a)[:3])}" if _aliases(a) else "") for i, n, s, p, a, c in rows]
    out, room = [], budget * 4
    for ln in lines:
        if room < len(ln) + 40:
            out.append(f"… {len(lines) - len(out)} more topics (--project <name> narrows)")
            break
        out.append(ln)
        room -= len(ln) + 1
    return "\n".join([f"{len(lines)} topics"] + out)


def why(store, state, rid, budget=BUDGET_TOKENS, raw=0, ok=None):
    """`memrove why <record id>`: the record, the records it replaces (back, as far as the chain goes) and the ones that replaced it (forward), what it rests on and
    answers (graph edges), its topic, and for each the source chat message. One read transaction. raw: print the source messages in full after the answer, `raw` characters at most."""
    rid = rid.removeprefix("rec:")
    with store._connect() as db:
        db.execute("BEGIN")
        rows = db.execute("SELECT id FROM records WHERE id=? OR id LIKE ? LIMIT 3", (rid, rid + "%")).fetchall()
        exact = [r[0] for r in rows if r[0] == rid]
        if len(rows) != 1 and not exact:
            raise ValueError(f"no unique record for {rid!r}")
        rid = (exact or [rows[0][0]])[0]
        recs, lines = {}, []

        def note(i, label, depth):
            r = _rec(db, i)
            if r is None or i in recs:
                return None
            recs[i] = r
            lines.append((depth, label, i))
            return r
        root = note(rid, "", 0)
        back = [(s.removeprefix("rec:"), 1) for s in root.get("supersedes") or []]
        while back:
            i, d = back.pop(0)
            r = note(i, "replaces", d) if d <= 6 else None
            if r:
                back += [(s.removeprefix("rec:"), d + 1) for s in r.get("supersedes") or []]
        fwd = [(s.removeprefix("rec:"), 1) for s in root.get("superseded_by") or []]
        try:
            fwd += [(s, 1) for (s,) in db.execute("SELECT src FROM graph_edges WHERE dst=? AND type='supersedes'", (rid,))]
            ties = db.execute("SELECT type, dst, why FROM graph_edges WHERE src=? AND type IN ('rests_on','answers')", (rid,)).fetchall()
        except sqlite3.OperationalError:
            ties = []  # a store without the record graph
        while fwd:
            i, d = fwd.pop(0)
            r = note(i, "replaced by", d) if d <= 6 else None
            if r:
                fwd += [(s.removeprefix("rec:"), d + 1) for s in r.get("superseded_by") or []]
        for typ, dst, w in ties:
            note(dst.removeprefix("rec:"), f"{typ.replace('_', ' ')} ({_one(w, 80)})", 1)
        topic = db.execute("SELECT t.id, t.name, a.via, a.status FROM topic_attach a JOIN topics t ON t.id=a.topic_id WHERE a.record_id=?", (rid,)).fetchone()
        import memrove_v3_revise as revise
        reviews = revise.all_lines(db, rid, ok)   # every open review row of the record, not only the first one a read path prints
    msgs = resolve_msgs(state, [p for r in recs.values() for p in evidence_ptrs(r) + [r.get("authority_msg")] if p not in (None, "")])
    out = []
    import memrove_v3_evidence as evidence
    for depth, label, i in lines:
        r = recs[i]
        ids = [(x, msgs[x]) for x in evidence_ptrs(r) if x in msgs][:2]
        out.append(("  " * min(depth, 3)) + (f"{label}: " if label else "") + f"rec:{i} {r.get('kind')} {_day(r)} {_one(r.get('text'), 140)}"
                    + (f" (why: {_one(r.get('why'), 80)})" if r.get("why") else "") + (f" [closed {r['valid_to']}]" if r.get("valid_to") else ""))
        for x, m in ids:  # the stored quote is checked against the message it points at; a mismatch is marked, never hidden
            ck = evidence.check_quote(r, m, msgs.get(r.get("authority_msg"))) if x == r.get("content_msg") else None
            out.append(("  " * min(depth, 3)) + f"    <- msg {m['i']} {m.get('date', '')} {m.get('kind', '')}: {_one(m.get('text'), 100)}" + (f" [QUOTE {ck.upper()}]" if ck and ck != "ok" else ""))
        if not ids:
            out.append(("  " * min(depth, 3)) + "    <- no chat message resolves for this record")
    head = f"why rec:{rid}" + (f" | topic t{topic[0]} {topic[1]} ({topic[2]}, {topic[3]})" if topic else " | no topic yet")
    import memrove_v3_infer as infer
    text = "\n".join([head, *infer.labels(state, [rid]).values(), *reviews] + out)
    text = text if len(text) <= budget * 4 else text[:budget * 4 - 40].rsplit("\n", 1)[0] + "\n… cut at the budget (--budget N)"
    if not raw:
        return text
    shown, parts, room = set(), [], raw  # --raw: the source messages in full, verbatim, until `raw` characters of message text are printed
    for _, _, i in lines:
        for x in evidence_ptrs(recs[i]):
            m = msgs.get(x)
            if not m or m["i"] in shown:
                continue
            shown.add(m["i"])
            if room <= 0:
                parts.append(f"--- msg {m['i']} not shown: --raw-chars is spent")
                continue
            body = str(m.get("text") or "")
            parts.append(f"--- msg {m['i']} | {m.get('kind', '')} | {m.get('date', '')} | rec:{i}\n" + (body[:max(room, 0)] + (f"\n… {len(body) - max(room, 0)} more characters (memrove zoom {m['i']} 1)" if len(body) > room else "")))
            room -= len(body)
    return "\n".join([text, f"=== raw source messages ({len(shown)}, cap {raw} characters) ==="] + parts) if parts else text + "\n=== raw source messages: none resolve ==="
