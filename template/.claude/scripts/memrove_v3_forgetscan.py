"""Forget scan: remove every derived row whose recorded inputs name a forgotten key. Stdlib only, no model call, idempotent.

Input keys: `rec:<record id>`, `msg:<chat message id or pointer>`, `session:<sid>`. A derived row keeps its inputs in its own store, written in the same
transaction as the row: ideacards.cards.inputs, records.payload.inputs (cards, reflect merges), reflect-proposals.jsonl `inputs`, wiki index.json `inputs`
(each a JSON list of [key, sha256 of the input text]). The forgotten keys come from the `forgotten` table (`id:<rid>` -> rec:, `in:<key>` rows written by a
record forget for its session and content message, `session:<sid>` from a scope forget) and from the hidden chat ids. The scan is a function of those two
sources only, so a rerun (a forget that stopped half way, or one that has no text left) finishes the job."""
import contextlib
import json
import os
import sqlite3
import sys
from pathlib import Path

import memrove_v3_chatlog as chatlog
from memrove_v3 import text_hash

MANY = 150  # find(): above this many search forms one pass over 8-byte words beats one memmem per form (measured on a 2.2 GB state: 0.41 s per form against about 70 s a pass)
TIMEOUT = 30  # seconds a forget waits for a store another process holds; then OperationalError (retryable: run the forget again)


def scrub_lock(state, wait=True):
    """One lock for the files forget rewrites while another process appends or saves them (reflect-proposals.jsonl, records-cache.json): a writer is wholly before or after a scrub.
    wait=False (a hook-path reader): yields False at once when a scrub holds it."""
    return chatlog.lock(state, wait=wait, path=Path(state) / "scrub.lock")


def inputs_json(pairs):
    """[(key, input text)] -> the JSON a derived row stores: [[key, sha256 of the normalised text]]."""
    return json.dumps([[k, text_hash(t)] for k, t in pairs], ensure_ascii=False)


def rec_inputs(store, ids):
    """The `inputs` of a row derived from records `ids`: their keys and the hash of their stored text."""
    ids = list(dict.fromkeys(ids))
    with store._connect() as db:
        text = {r[0]: json.loads(r[1]).get("text") for r in db.execute(f"SELECT id, payload FROM records WHERE id IN ({','.join('?' * len(ids))})", ids)}
    return inputs_json([(f"rec:{i}", text.get(i)) for i in ids])


def record_inputs(rec):
    """The inputs of a derived record: its `inputs`, else (rows from before provenance) the ones its kind implies: a card rests on its session, a reflect merge on `reflect.from`."""
    if rec.get("inputs") is not None:
        return rec["inputs"]
    ref = rec.get("reflect")
    if isinstance(ref, dict) and ref.get("verdict") == "merged":
        return [[f"rec:{i}", None] for i in ref.get("from") or ()]
    return [[f"session:{rec['session']}", None]] if rec.get("kind") == "card" and rec.get("session") else []


def keys(state, db):
    out = {f"msg:{i}" for i in chatlog.hidden(state)}
    for h, _ in db.execute("SELECT hash, id FROM forgotten"):
        if h.startswith("id:"):
            out.add("rec:" + h[3:])
        elif h.startswith("in:"):
            out.add(h[3:])
        elif h.startswith("session:"):
            out.add(h)
    return out


def hits(raw, forgotten):
    """raw: a stored inputs value (JSON text or an already parsed list). True when one of its keys is forgotten."""
    pairs = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
    return isinstance(pairs, list) and any(isinstance(p, (list, tuple)) and p and isinstance(p[0], str) and p[0] in forgotten for p in pairs)  # any other shape names no key


def scrub_entities(db, forgotten):
    """memory.sqlite3 `entities`: a profile line whose trailing [id] names a forgotten key ([rec:<id>] or a bare record id) goes, and so does a source with such an id;
    the entity turns stale so J4 rebuilds it from what is left, and one left without sources is deleted. No writer cites a record today (sources are docs): a guard
    for the day one does. -> number of entities changed."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='entities'").fetchone():
        return 0
    import re
    import memrove_v3_entities as ent
    gone = lambda x: x in forgotten or f"rec:{x}" in forgotten
    n = 0
    for e in ent._load(db).values():
        cited = lambda p: (m := re.search(r"\[([^\[\]]+)\]\s*$", p["t"])) and gone(m.group(1))
        profile = [p for p in e.get("profile", []) if not cited(p)]
        sources = [s for s in e["sources"] if not gone(s)]
        if len(profile) == len(e.get("profile", [])) and sources == e["sources"]:
            continue
        n += 1
        if sources:
            ent._save(db, dict(e, profile=profile, sources=sources, stale=True))
        else:
            db.execute("DELETE FROM entities WHERE id=?", (e["id"],))
            db.execute("DELETE FROM links WHERE dst=? AND rel=?", (e["id"], ent.REL))
    return n


def scrub_t3(db, forgotten, hit=None):
    """T3 `proposal` rows (memrove_v3_propose): a row whose inputs name a forgotten key, or whose claim, rule, spans or answer reason hold a forgotten text (hit(text) -> bool), is deleted:
    its spans quote the premise (B3). -> number deleted."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='proposal'").fetchone():
        return 0
    gone = [i for i, inp, *texts in db.execute("SELECT id, inputs, claim, rule, spans, why FROM proposal").fetchall()
            if hits(inp, forgotten) or (hit and any(hit(t) for t in texts if t))]
    for i in gone:
        db.execute("DELETE FROM proposal WHERE id=?", (i,))
    return len(gone)


def _replace(path, text):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def scrub_cards(state, forgotten):
    """ideacards.sqlite3: rows whose message is hidden or whose inputs are forgotten. Raises sqlite3.OperationalError when the file stays locked."""
    import memrove_v3_ideacards as ic
    if not ic.db_path(state).exists():
        return 0
    with contextlib.closing(ic.connect(state, TIMEOUT)) as db:
        db.execute("PRAGMA secure_delete=ON")
        gone = [i for i, inp in db.execute("SELECT id, inputs FROM cards") if f"msg:{i}" in forgotten or hits(inp, forgotten)]
        for i in gone:
            db.execute("DELETE FROM cards WHERE id=?", (i,))
            db.execute("DELETE FROM cards_fts WHERE rowid=?", (i,))
        db.commit()
        if gone:
            db.execute("INSERT INTO cards_fts(cards_fts) VALUES('optimize')")  # the deleted rows' terms live on in old FTS segments until they are merged away
            db.commit()
    return len(gone)


def scrub_proposals(state, forgotten, hit=None):
    """reflect-proposals.jsonl: drop lines whose inputs (or id fields) are forgotten, or whose text, quote or why hold a forgotten text (hit(text) -> bool).
    Read and rename happen under scrub_lock; the appenders (relate, reflect) take it too, so no proposal is lost."""
    p = Path(state) / "reflect-proposals.jsonl"
    if not p.exists():
        return 0
    keep, n = [], 0
    with scrub_lock(state):
        for ln in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                r = None  # a torn line is judged by its text alone
            if isinstance(r, dict):
                ids = [r.get("id"), r.get("src"), r.get("dst"), *(r.get("ids") or [])]
                bad = hits(r.get("inputs"), forgotten) or any(f"rec:{i}" in forgotten for i in ids if i) or bool(hit and any(hit(r.get(f)) for f in ("text", "quote", "why")))
            else:
                bad = bool(hit and hit(ln))
            n += bad
            if not bad:
                keep.append(ln)
        if n:
            _replace(p, "".join(x + "\n" for x in keep))
    return n


def scrub_records_cache(state, forgotten):
    """records-cache.json is keyed by record id; leftovers of a crashed writer (records-cache.json.<pid>) go too."""
    d = Path(state)
    n = 0
    with scrub_lock(state):  # a reader's save (chatsearch._rec_cache_save) takes it and filters by the forgotten table, so it cannot bring a dropped record back
        for f in d.glob("records-cache.json.*"):
            f.unlink(missing_ok=True)
            n += 1
        p = d / "records-cache.json"
        if p.exists():
            c = json.loads(p.read_text(encoding="utf-8"))
            recs = c.get("records") or {}
            drop = [i for i in recs if f"rec:{i}" in forgotten]
            for i in drop:
                del recs[i]
            if drop:
                _replace(p, json.dumps(c))
            n += len(drop)
    return n


def scrub_wiki(vault, forgotten):
    """A page of <vault>/wiki/_concepts that cites a forgotten message or record is deleted and its index entry removed. The citing tags are the page's inputs."""
    import memrove_v3_wiki as wiki
    w = Path(vault) / "wiki"
    gone = set()
    for p in sorted((w / "_concepts").glob("*.md")):
        if wiki.page_keys(p.read_text(encoding="utf-8", errors="replace")) & forgotten:
            p.unlink()
            gone.add(p.stem)
    n = len(gone)
    for ip in sorted(w.glob("*/index.json")):
        def drop(index):
            nonlocal n
            for g in index.get("groups", []):
                keep = [e for e in g["pages"] if e["slug"] not in gone and not hits(e.get("inputs"), forgotten)]
                n += sum(1 for e in g["pages"] if e["slug"] not in gone and hits(e.get("inputs"), forgotten))  # an entry with no page file left
                g["pages"] = keep
            return index
        wiki.index_update(ip, drop)
    return n


def scrub(state, vault, forgotten, hit=None):
    return {"cards": scrub_cards(state, forgotten), "proposals": scrub_proposals(state, forgotten, hit), "records_cache": scrub_records_cache(state, forgotten),
            "wiki": scrub_wiki(vault, forgotten)}


def derived_left(snap):
    """Read-only key check of a state snapshot: names of its derived stores that still hold a row naming a forgotten key (ids and file names, never text).
    The keys are the snapshot's own (its `forgotten` table and chatlog/hidden.json). Wiki pages live in the vault, outside any state snapshot.
    shortcut: the entity check runs scrub_entities on the snapshot copy; it writes only on a hit, and a hit discards the snapshot."""
    snap, left = Path(snap), []
    path = snap / "memory.sqlite3"
    if not path.exists():
        return left
    with contextlib.closing(sqlite3.connect(path)) as db:
        forgotten = keys(snap, db)
        for rid, p in db.execute("SELECT id, payload FROM records"):
            if f"rec:{rid}" in forgotten or hits(record_inputs(json.loads(p)), forgotten):
                left.append(f"memory.sqlite3:records:{rid}")
        if scrub_entities(db, forgotten):
            left.append("memory.sqlite3:entities")
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='proposal'").fetchone():
            left += [f"memory.sqlite3:proposal:{i}" for i, inp in db.execute("SELECT id, inputs FROM proposal") if hits(inp, forgotten)]
    import memrove_v3_ideacards as ic
    if ic.db_path(snap).exists():
        with contextlib.closing(sqlite3.connect(f"file:{ic.db_path(snap)}?mode=ro", uri=True)) as db:
            left += [f"ideacards.sqlite3:cards:{i}" for i, inp in db.execute("SELECT id, inputs FROM cards") if f"msg:{i}" in forgotten or hits(inp, forgotten)]
    for name in ("reflect-proposals.jsonl",):
        if (snap / name).exists():
            for n, ln in enumerate((snap / name).read_text(encoding="utf-8").splitlines()):
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(r, dict) and (hits(r.get("inputs"), forgotten) or any(f"rec:{i}" in forgotten for i in [r.get("id"), r.get("src"), r.get("dst"), *(r.get("ids") or [])] if i)):
                    left.append(f"{name}:{n}")
    if (snap / "records-cache.json").exists():
        left += [f"records-cache.json:{i}" for i in json.loads((snap / "records-cache.json").read_text(encoding="utf-8")).get("records") or {} if f"rec:{i}" in forgotten]
    return left


def raw_log(state):
    """The append-only L0 files: day files of the chat log and imports.db. A hard forget hides their messages by id and never rewrites them (memrove_core._hide_text)."""
    d = chatlog.root(state)
    return {*chatlog._files(d), d / "imports.db"}


def find(root, texts, skip=()):
    """Files under `root` whose bytes hold one of `texts` (case-insensitive; also in JSON-escaped form), minus `skip`. Used to verify a snapshot and by the needle test."""
    parts = {" ".join(x.split()) for t in texts for x in [t, *str(t or "").splitlines()]}  # the whole text and each of its lines: a file may keep the line breaks as \n
    parts = [x for x in parts if len(x) >= 8]
    forms = {x.lower().encode() for x in parts} | {json.dumps(x, ensure_ascii=True)[1:-1].lower().encode() for x in parts}
    skip = {Path(p) for p in skip}
    out, keep = [], max((len(f) for f in forms), default=1) - 1
    many = len(forms) > MANY
    words = {}  # many forms: an occurrence of a form (>= 15 bytes) at s holds, at the first 8-aligned offset p >= s, the 8 bytes form[p-s:p-s+8]; the aligned words of a chunk
    for f in forms if many else ():  # (one C-speed set) name the forms worth a real search, so a pass costs the same for 10 forms or 10,000
        for d in range(8) if len(f) >= 15 else ():
            words.setdefault(int.from_bytes(f[d:d + 8], sys.byteorder), []).append(f)
    plain = [f for f in forms if not many or len(f) < 15]
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and p not in skip:
            with open(p, "rb") as fh:  # chunks with an overlap: a store can be 1 GB
                tail = b""
                while chunk := fh.read(1 << 24):
                    data = tail + chunk.lower()
                    near = words.keys() & set(memoryview(data)[:len(data) // 8 * 8].cast("Q")) if words else ()
                    if any(f in data for f in plain) or any(f in data for w in near for f in words[w]):
                        out.append(p)
                        break
                    tail = data[len(data) - keep:] if keep else b""
    return out
