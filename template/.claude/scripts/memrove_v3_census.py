"""Provenance integrity, by code only (no model): a census of the live decision/lesson/rejected/preference records, a pointer backfill, and `first_seen`.

census      per live record: pointer present -> resolves to a chat-log message (chat log or chat export) -> its content_span / quote found in that message
            (evidence.check_quote) -> reachable (`memrove search` on the record's 3 rarest words puts it in the answer). Every line is `n of N`, failing ids listed.
backfill    a live record with no content_msg gets one only when its text (or its quote) is found in ONE message of its own session: verbatim, else a run of
            words covering at least 80% of the text (near-verbatim). Several candidate messages = ambiguous, none = unmatched: both stay empty and are counted.
            The owner's message wins over an agent echo. Plan first (dry), `apply` writes the plan under a journal, `undo` reads the journal back. Nothing is deleted
            and a non-empty content_msg is never touched. The same pass stamps `content_sha` on pointers whose span checks out, and `first_seen` on rows without one.
first_seen  write once (set on insert in memrove_v3_sync / MemoryStore.ingest, carried by every rewrite): when the store first held the record, because as-of replay
            must not see the future. Legacy rows: the record's own recorded_at/created_at (the earlier), else the time of the pass (never the chat date, never valid_from).
            A pass-time stamp is an upper bound, not a birth date (2026-11-28 live pass: 7,579 of 9,757 rows share 2026-11-28T14:16:03+00:00, listed in its journal):
            an as-of reader must treat first_seen equal to a pass stamp as unknown and fall back to recorded_at / valid_from (memrove_v3_pack._before), never hide the row."""
import difflib
import hashlib
import json
import math
import os
import random
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import memrove_v3_chatsearch as cs
import memrove_v3_evidence as evidence
import memrove_v3_msgbridge as bridge
import memrove_v3_topics as topics
from memrove_v3 import _json

WORDS = re.compile(r"\w+")
NEAR = 0.8          # share of the record's words a message must hold in one run
MIN_RUN = 6         # ... and at least this many words
RARE = 3            # words of a record's own text that make its reachability query
EVENT = "provenance"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def iso(value):
    """UTC ISO seconds for a day or a datetime (naive = UTC), None when it is neither."""
    d = bridge._when(value) if value else None
    return d.astimezone(timezone.utc).isoformat(timespec="seconds") if d else None


def live(db):
    out = []
    for rid, p in db.execute("SELECT id, payload FROM records WHERE json_extract(payload,'$.kind') IN (?,?,?,?) ORDER BY id", topics.KINDS):
        r = json.loads(p)
        if topics._live(r):
            out.append((rid, r))
    return out


def _ptr(r):
    return r.get("content_msg") not in (None, "")


# ---- census ---------------------------------------------------------------------------------------------------------

def rare_query(text, df):
    """The record's RARE rarest words (fewest live records hold them), the way a person would search for it."""
    words = {w for w in WORDS.findall(cs.fold(text)) if len(w) >= 4 and not w.isdigit()}
    return " ".join(sorted(words, key=lambda w: (df.get(w, 0), -len(w), w))[:RARE])


def reachable(state, recs):
    """-> {rid: query or None} of the records `memrove search "<rare words>"` does not return (the answer's own `rec:` ids); None = the record has no usable word.
    One live-record read for all queries (cs._live is held constant for the run: the store is not written while it counts)."""
    df = {}
    for _, r in recs:
        for w in {w for w in WORDS.findall(cs.fold(r.get("text") or "")) if len(w) >= 4}:
            df[w] = df.get(w, 0) + 1
    keep, cs_live = {}, cs._live
    cs._live = lambda *a, **k: keep.setdefault("live", cs_live(*a, **k))
    try:
        miss = {}
        for rid, r in recs:
            q = rare_query(r.get("text") or "", df)
            hit = {str(row[0]) for row in cs.merged(state, q, cs.TOP)} if q else set()
            if "rec:" + rid not in hit:
                miss[rid] = q or None
        searchable = {rid for rid, _, _ in keep.get("live", [])}
    finally:
        cs._live = cs_live
    return miss, searchable


def census(state, db, reach=True):
    """-> {"counts": {name: [n, N]}, "failing": {name: [ids]}, "notes": {...}}. A pass is its own denominator: see the name of each line."""
    recs = live(db)
    ptr = [(i, r) for i, r in recs if _ptr(r)]
    msgs = topics.resolve_msgs(state, [p for _, r in ptr for p in (r["content_msg"], r.get("authority_msg")) if p not in (None, "")])
    counts, failing = {}, {}

    def line(name, ids_ok, ids_all):
        counts[name] = [len(ids_ok), len(ids_all)]
        failing[name] = sorted(set(ids_all) - set(ids_ok))
    ids = [i for i, _ in recs]
    line("pointer_present (of live records)", [i for i, _ in ptr], ids)
    line("pointer_resolves (of records with a pointer)", [i for i, r in ptr if r["content_msg"] in msgs], [i for i, _ in ptr])
    chk = {i: evidence.check_quote(r, msgs[r["content_msg"]], msgs.get(r.get("authority_msg"))) for i, r in ptr if r["content_msg"] in msgs}
    spans = [i for i, r in ptr if r.get("content_span") is not None and i in chk]
    line("span_found (of resolved pointers with a content_span)", [i for i in spans if chk[i] == "ok"], spans)
    quoted = [i for i, c in chk.items() if c is not None]
    line("quote_or_span_ok (of resolved pointers with anything to check)", [i for i in quoted if chk[i] == "ok"], quoted)
    line("span_hash_stored (of pointers with a content_span)", [i for i, r in ptr if r.get("content_sha") and r.get("content_span") is not None], [i for i, r in ptr if r.get("content_span") is not None])
    rows = list(db.execute("SELECT id, json_extract(payload,'$.first_seen') FROM records"))
    line("first_seen_present (of all rows)", [i for i, f in rows if f], [i for i, _ in rows])
    notes = {"pointer_kinds": {k: sum(1 for _, r in ptr if k == ("int" if isinstance(r["content_msg"], int) else str(r["content_msg"]).split(":")[0])) for k in ("int", "transcript", "imports")}}
    if reach:
        miss, searchable = reachable(state, recs)
        line("reachable (of live records)", [i for i in ids if i not in miss], ids)
        notes["unreachable"] = {"outranked or not matched (searchable lane)": sum(1 for i in miss if i in searchable), "outside the search lane (source/status filter)": sum(1 for i in miss if i not in searchable),
                                "no usable word": sum(1 for q in miss.values() if q is None)}
        notes["unreachable_query"] = {i: q for i, q in list(miss.items())[:50]}
    return {"counts": counts, "failing": failing, "notes": notes}


# ---- backfill -------------------------------------------------------------------------------------------------------

def _tokens_span(text, tokens):
    """[start, end) of the word run in the message as written (any punctuation between the words), None when it is under bridge.MINWORDS words or not found."""
    if len(tokens) < bridge.MINWORDS:
        return None
    m = re.search(r"\W+".join(re.escape(t) for t in tokens), text, re.I | re.S)
    return [m.start(), m.end()] if m else None


def match(chat, r, cache):
    """-> ("matched", message number, how, words) | ("ambiguous", None, why, None) | ("unmatched", None, why, None). Own session, the owner's messages only (an agent line that echoes the record is not its source).
    verbatim: the record's own words (its text, else its `quote`), punctuation and case aside, as a run of words in the message. near: see NEAR."""
    sid = chat.session(r)
    ids = [i for i in (chat.ids(sid) if sid else []) if i < bridge.FALLBACK_BASE and chat.msg[i]["kind"] == "user"]
    if not ids:
        return "unmatched", None, "no session messages in the chat log", None
    tok = lambda t: WORDS.findall(evidence.norm(t))
    pad = lambda ws: " " + " ".join(ws) + " "  # a padded string: a run of whole words is a substring
    msg = lambda i: cache.setdefault(i, (lambda ws: (ws, pad(ws)))(tok(chat.msg[i]["text"])))
    rw = tok(r.get("text") or "")
    for n in dict.fromkeys(tuple(w) for w in (rw, tok(r.get("quote") or "")) if len(pad(w)) > evidence.MIN):
        hit = [i for i in ids if pad(n) in msg(i)[1]]
        if hit:
            return ("matched", hit[0], "verbatim", list(n)) if len(hit) == 1 else ("ambiguous", None, f"{len(hit)} messages hold the text", None)
    if len(rw) < MIN_RUN:
        return "unmatched", None, "text too short for a near match", None
    need, hit = max(MIN_RUN, math.ceil(NEAR * len(rw))), []
    for i in ids:
        mw = msg(i)[0]
        if len(set(rw) & set(mw)) < NEAR * len(set(rw)):
            continue
        m = difflib.SequenceMatcher(None, rw, mw, autojunk=False).find_longest_match(0, len(rw), 0, len(mw))
        if m.size >= need:
            hit.append((i, rw[m.a:m.a + m.size]))
    both = [i for i, _ in hit]
    if not both:
        return "unmatched", None, "no message close enough", None
    return ("matched", both[0], "near", dict(hit)[both[0]]) if len(both) == 1 else ("ambiguous", None, f"{len(both)} messages are close", None)


def text_sha(r):
    """Hash of a record's text as sync compares it (stripped): what a pointer was matched to."""
    return hashlib.sha256(str(r.get("text") or "").strip().encode()).hexdigest()


def plan(state, db, chat=None, home=None):
    """The whole dry run. -> {"set": {rid: {field: value}}, "text_sha": {rid: hash of the text the fields were matched to}, "ambiguous": {rid: why}, "unmatched": {rid: why}, "basis": {rid: own|migration}, "proposals": {rid: (message number, how)}}.
    set holds pointer fields for records with none, content_sha for pointers that check out, and first_seen for rows without one."""
    chat = chat or bridge.Chat(state, home)
    recs = live(db)
    out = {"set": {}, "text_sha": {}, "ambiguous": {}, "unmatched": {}, "basis": {}, "proposals": {}}
    cache = {}
    have = topics.resolve_msgs(state, [p for _, r in recs if _ptr(r) for p in (r["content_msg"], r.get("authority_msg")) if p not in (None, "")])
    for rid, r in recs:
        if _ptr(r):
            m = have.get(r["content_msg"])
            if m is None:
                continue
            if r.get("content_span") is not None and not r.get("content_sha") and evidence.check_quote(r, m, have.get(r.get("authority_msg"))) == "ok":
                out["set"].setdefault(rid, {})["content_sha"] = evidence.span_sha(m["text"], r["content_span"])
                out["text_sha"][rid] = text_sha(r)
            continue
        status, i, how, tokens = match(chat, r, cache)
        if status != "matched":
            out[status][rid] = how
            continue
        text = chat.msg[i]["text"]
        span = _tokens_span(text, tokens)
        out["proposals"][rid] = (i, how)
        out["text_sha"][rid] = text_sha(r)
        out["set"][rid] = {"content_msg": chat.pointer(i), "prov_stage": "census-" + how, "prov_source": "census",
                           **({"content_span": span, "content_sha": evidence.span_sha(text, span)} if span else {})}
    stamp = now()
    for rid, p in db.execute("SELECT id, payload FROM records WHERE json_extract(payload,'$.first_seen') IS NULL"):
        r = json.loads(p)
        own = [d for d in (iso(r.get(k)) for k in ("recorded_at", "created_at")) if d]
        out["set"].setdefault(rid, {})["first_seen"] = min(own) if own else stamp
        out["basis"][rid] = "own" if own else "migration"
    return out


def _write(db, rid, event, fn):
    """One record, one event, inside the caller's transaction (_run holds the write lock, so a concurrent writer's fields are kept). fn(payload dict) -> True when it changed it. -> that."""
    row = db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
    changed = False
    if row:
        rec = json.loads(row[0])
        if changed := fn(rec):
            body = _json(rec)  # same canonical form as every other writer; no revision change (the text is untouched), the event row keeps the record as written
            db.execute("UPDATE records SET payload=? WHERE id=?", (body, rid))
            db.execute("INSERT INTO events(event_type,record_id,revision,record) VALUES (?,?,?,?)", (event, rid, rec.get("revision", 1), body))
    return changed


def _run(db, steps):
    """All-or-nothing: steps() runs in one write transaction; an error rolls every record back and is raised again. -> its result."""
    db.execute("BEGIN IMMEDIATE")
    try:
        n = steps()
    except BaseException:
        db.rollback()
        raise
    db.commit()
    return n


def _allowed(rec, f):
    """The part of plan fields f that may still be written to rec: never over a non-empty content_msg or an existing first_seen / content_sha."""
    if "content_msg" in f and _ptr(rec):
        f = {k: v for k, v in f.items() if k == "first_seen"}  # the pointer came meanwhile: its span and hash are not ours to add
    return {k: v for k, v in f.items() if not (k in ("first_seen", "content_sha") and rec.get(k))}


def apply(db, p, journal, report=None):
    """Write plan p; all records commit together or none does. A record whose text changed since the plan keeps its first_seen stamp only: report["stale"] lists its id.
    Every written record carries prov_run = the journal's name, so undo touches only what this run wrote and still holds. The journal (jsonl: id, set, was) is a new file:
    written as <journal>.pending inside the transaction (a failed write rolls the run back), renamed after the commit. -> n records written."""
    journal = Path(journal)
    pending, run = journal.with_name(journal.name + ".pending"), journal.name
    if any(x.exists() for x in (journal, pending, journal.with_name(journal.name + ".undone"))):
        raise FileExistsError(f"journal {journal} is already used: one run, one journal")
    lines, stale, ths = [], [], p.get("text_sha", {})

    def steps():
        n = 0
        for rid, f in p["set"].items():
            def fn(rec):
                g = f
                if ths.get(rid) != text_sha(rec) and set(f) - {"first_seen"}:  # the plan's pointer was matched to other text
                    stale.append(rid)
                    g = {k: v for k, v in f.items() if k == "first_seen"}
                f2 = _allowed(rec, g)
                if f2:
                    f2["prov_run"] = run
                    lines.append(json.dumps({"id": rid, "set": f2, "was": {k: rec[k] for k in f2 if k in rec}}, ensure_ascii=False))
                    rec.update(f2)
                return bool(f2)
            n += _write(db, rid, EVENT, fn)
        if lines:
            with open(pending, "x", encoding="utf-8") as jf:
                jf.write("\n".join(lines) + "\n")
                jf.flush()
                os.fsync(jf.fileno())
        return n
    n = _run(db, steps)
    if lines:
        os.replace(pending, journal)  # a crash before this leaves <journal>.pending: undo reads it the same way
    if report is not None:
        report["stale"] = stale
    return n


def undo(db, journal, report=None):
    """Take a journal back: only records whose prov_run is still this journal's (a later run or an undo replaced it otherwise), and in them only fields that still hold
    the journalled value, return to their old value (or go). Reads <journal>, else <journal>.pending; renamed `.undone` after, and a repeat finds nothing to change.
    A torn last line is skipped; report["torn"] counts it. -> n records changed."""
    journal = Path(journal)
    if journal.name.endswith((".pending", ".undone")):
        journal = journal.with_name(journal.name.rsplit(".", 1)[0])
    found = [x for x in (journal, journal.with_name(journal.name + ".pending"), journal.with_name(journal.name + ".undone")) if x.exists()]
    if not found:
        raise FileNotFoundError(journal)
    run = journal.name
    raw, js = found[0].read_text(encoding="utf-8").splitlines(), []
    for i, ln in enumerate(raw):
        try:
            js.append(json.loads(ln))
        except json.JSONDecodeError:
            if i != len(raw) - 1:
                raise
    if report is not None:
        report["torn"] = len(raw) - len(js)

    def steps():
        n = 0
        for j in js:
            def fn(rec):
                if rec.get("prov_run") != run:
                    return False
                gone = [k for k, v in j["set"].items() if rec.get(k) == v]
                for k in gone:
                    rec.pop(k)
                    if k in j["was"]:
                        rec[k] = j["was"][k]
                return bool(gone)
            n += _write(db, j["id"], EVENT + "_undo", fn)
        return n
    n = _run(db, steps)
    if found[0] != journal.with_name(journal.name + ".undone"):
        os.replace(found[0], journal.with_name(journal.name + ".undone"))
    return n


def summary(p, sample=20, seed=1):
    """Counts of a plan; sample = random proposed matches [(rid, how, record text, message text)]."""
    sets = p["set"]
    basis = {b: sum(1 for v in p["basis"].values() if v == b) for b in ("own", "migration")}
    got = random.Random(seed).sample(sorted(p["proposals"]), min(sample, len(p["proposals"])))
    return {"records_without_pointer": len(p["proposals"]) + len(p["ambiguous"]) + len(p["unmatched"]),
            "would_get_pointer": len(p["proposals"]), "by_how": {h: sum(1 for _, x in p["proposals"].values() if x == h) for h in ("verbatim", "near")},
            "with_span": sum(1 for rid in p["proposals"] if "content_span" in sets[rid]),
            "ambiguous": len(p["ambiguous"]), "unmatched": len(p["unmatched"]),
            "unmatched_reasons": {w: sum(1 for x in p["unmatched"].values() if x == w) for w in sorted(set(p["unmatched"].values()))},
            "ambiguous_reasons": {w: sum(1 for x in p["ambiguous"].values() if x == w) for w in sorted(set(p["ambiguous"].values()))},
            "content_sha_to_stamp": sum(1 for rid, f in sets.items() if "content_sha" in f and rid not in p["proposals"]),
            "first_seen_to_set": len(p["basis"]), "first_seen_basis": basis, "sample": got}
