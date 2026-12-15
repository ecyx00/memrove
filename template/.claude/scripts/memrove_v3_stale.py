"""Stale scan (cognitive-OS phase 1, step 4): a derived row must never be served as current when its inputs changed or closed since it was made.
One function, `scan`, reads the stored `inputs` of every derived store (the shapes memrove_v3_forgetscan parses), compares each input's stored hash with its current
content hash, and marks the rows that differ. No model call, nothing deleted. The job that makes each kind of row regenerates it under its own caps:
  records (cards, reflect merges)  status "stale" (non-servable, so every reader drops it); card.draft_all writes a card back as active (off by default since B1); a stale reflect merge stays stale, its predecessors are given back
  ideacards.sqlite3 cards          column `stale`; ideacards.build re-cards the message; search_cards / get_cards skip stale rows
  wiki index.json entries          status "stale" + `stale` reasons; the writer agent republishes (no worker job writes wiki pages); graph.wiki_nodes skips them
  entities (profile lines)         entities.refresh_stale drops the lines of a changed source and queues J4
  vectors.sqlite3 link             column `stale`; VecStore.load skips them; embed.refresh (every worker drain) relinks locally, no model API
A row with no stored inputs, or only inputs without a hash (rows from before provenance), is `unknown`: reported, never marked.
An input that cannot be read now (hidden or forgotten message, transcript gone) is not judged: forget owns that case."""
import contextlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import memrove_v3_chatlog as chatlog
import memrove_v3_forgetscan as forgetscan
from memrove_v3 import text_hash
from memrove_v3_kinds import NON_SERVABLE

STORES = ("cards", "merges", "ideacards", "wiki", "entities", "vectors")


def _ro(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)


def _list(v):
    return [] if not v else [v] if isinstance(v, str) else list(v)


def classify(pairs, resolve, consumed=()):
    """pairs: stored [[key, hash]]; resolve(key) -> (state, current hash), state live | closed | unreadable.
    -> ("stale", [reasons]) | ("fresh", []) | ("unknown", []). A closed input is a reason unless `consumed` names it (the row itself closed it)."""
    judged, why = 0, []
    for p in pairs if isinstance(pairs, list) else []:
        if not (isinstance(p, (list, tuple)) and len(p) == 2 and isinstance(p[0], str)) or p[1] is None:
            continue  # no stored hash: nothing to compare
        state, now = resolve(p[0])
        if state == "unreadable":
            continue
        judged += 1
        if state == "closed" and p[0] not in consumed:
            why.append(f"closed:{p[0]}")
        elif now != p[1]:
            why.append(f"changed:{p[0]}")
    return ("stale", why) if why else ("fresh", []) if judged else ("unknown", [])


class Inputs:
    """Current state of an input key: rec:<id> (text hash, closed or non-servable), msg:<id> (chat message hash), session:<sid> (hash of the owner turns of its transcript),
    doc:<id> (docs sha). Reads memory.sqlite3 read-only; every answer is cached for the scan."""

    def __init__(self, state):
        self.state, self.cache, self._recs, self._db, self._docs = Path(state), {}, {}, None, None
        self.now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
        self._sessions = None

    def db(self):
        if self._db is None:
            self._db = _ro(self.state / "memory.sqlite3")
        return self._db

    def close(self):
        if self._db is not None:
            self._db.close()

    def rec(self, rid):
        """The payload of record `rid` (a unique id prefix is accepted, as `memrove show` does), else None."""
        if rid not in self._recs:
            exact = self.db().execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
            rows = [] if exact else self.db().execute("SELECT payload FROM records WHERE id LIKE ? LIMIT 2", (rid + "%",)).fetchall()
            self._recs[rid] = json.loads(exact[0]) if exact else json.loads(rows[0][0]) if len(rows) == 1 else None
        return self._recs[rid]

    def closed(self, r):
        return bool(r.get("valid_to") and r["valid_to"] <= self.now) or r.get("status") in NON_SERVABLE  # the same test recall._load applies

    def session_path(self, sid):
        if self._sessions is None:
            try:
                self._sessions = json.loads((self.state / "llm-sessions.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                self._sessions = {}
        p = (self._sessions.get(sid) or {}).get("transcript_path")
        return p if p and Path(p).is_file() else None

    def __call__(self, key):
        if key not in self.cache:
            self.cache[key] = self._get(key)
        return self.cache[key]

    def _get(self, key):
        kind, _, ident = key.partition(":")
        if kind == "rec":
            r = self.rec(ident)
            return ("unreadable", None) if r is None else ("closed" if self.closed(r) else "live", text_hash(r.get("text")))
        if kind == "msg":
            m = chatlog.get_many(self.state, [int(ident)]).get(int(ident)) if ident.isdigit() else None
            return ("unreadable", None) if m is None else ("live", text_hash(m.get("text")))
        if kind == "session":
            tp = self.session_path(ident)
            if not tp:
                return "unreadable", None
            import memrove_v3_card as card
            return "live", text_hash("\n".join(card.read(tp)[0]))
        if kind == "doc":
            import memrove_v3_entities as ent
            if self._docs is None:
                self._docs = ent._doc_shas(self.db())
            return ("live", self._docs[key]) if key in self._docs else ("closed", None)  # a doc that left the index is a closed source
        return "unreadable", None

    def lineage(self, r):
        """The record and its predecessors (via `supersedes`): what a merge replaced was closed by it or by a merge it continues."""
        out, todo = {r["id"]}, _list(r.get("supersedes"))
        while todo and len(out) < 50:
            i = todo.pop()
            p = self.rec(i)
            if i not in out and p:
                out.add(i)
                todo += _list(p.get("supersedes"))
        return out

    def consumed(self, r, pairs):
        mine = self.lineage(r)
        return {k for k, _ in pairs if isinstance(k, str) and k.startswith("rec:") and (p := self.rec(k[4:])) and mine & set(_list(p.get("superseded_by")))
                and p.get("status") in (None, "", "active", "superseded")}  # a predecessor retired or rejected afterwards is a real change, not the merge's own close


def _record_rows(state, inp):
    """Servable cards and reflect merges of memory.sqlite3: [(store, id, record)]."""
    out = []
    marks = ",".join("?" * len(NON_SERVABLE))
    for rid, p in inp.db().execute("SELECT id, payload FROM records WHERE (json_extract(payload,'$.kind')='card' OR json_extract(payload,'$.reflect.verdict')='merged') "
                                   f"AND coalesce(json_extract(payload,'$.status'),'') NOT IN ({marks}) AND coalesce(json_extract(payload,'$.valid_to'),'')=''", NON_SERVABLE):
        r = json.loads(p)
        out.append(("merges" if (r.get("reflect") or {}).get("verdict") == "merged" else "cards", rid, r))
    return out


def _check(rep, store, rid, pairs, resolve, consumed=()):
    res, why = classify(pairs, resolve, consumed)
    rep[store][res].append(rid)
    if why:
        rep[store]["why"][rid] = why
        rep[store]["seen"][rid] = pairs  # what find judged: mark writes only while the row still holds it (a republish or rebuild in between wins)


def find(state, vault=None):
    """The one stale finder. -> {store: {"stale": [ids], "unknown": [ids], "fresh": [ids], "why": {id: [reasons]}}} over STORES; reads only (no store is written)."""
    state = Path(state)
    rep = {s: {"stale": [], "unknown": [], "fresh": [], "why": {}, "seen": {}} for s in STORES}
    rep["wiki"]["clear"] = []  # wiki entries marked stale whose inputs are fresh again
    inp = Inputs(state)
    try:
        if (state / "memory.sqlite3").exists():
            for store, rid, r in _record_rows(state, inp):
                pairs = forgetscan.record_inputs(r)
                _check(rep, store, rid, pairs, inp, inp.consumed(r, pairs) if store == "merges" else ())
            _entities(rep, inp)
        _ideacards(rep, state, inp)
        _wiki(rep, vault, inp)
        _vectors(rep, state, inp)
    finally:
        inp.close()
    return rep


def _entities(rep, inp):
    import memrove_v3_entities as ent
    if not inp.db().execute("SELECT 1 FROM sqlite_master WHERE name='entities'").fetchone():
        return
    for e in ent._load(inp.db()).values():
        if e.get("status") == "source_missing" or not e.get("profile"):
            continue  # nothing of it is served
        _check(rep, "entities", e["id"], [[s, (e.get("source_hashes") or {}).get(s)] for s in e["sources"]], inp)


def _ideacards(rep, state, inp):
    import memrove_v3_ideacards as ic
    if not ic.db_path(state).exists():
        return
    with contextlib.closing(_ro(ic.db_path(state))) as db:
        cols = {r[1] for r in db.execute("PRAGMA table_info(cards)")}
        what = "inputs" if "inputs" in cols else "NULL"  # a store from before provenance: no stored inputs at all
        for i, raw in db.execute(f"SELECT id, {what} FROM cards WHERE card!='none'" + (" AND stale IS NOT 1" if "stale" in cols else "")):
            _check(rep, "ideacards", i, json.loads(raw) if raw else [], inp)


def _wiki(rep, vault, inp):
    for ip in sorted((Path(vault) / "wiki").glob("*/index.json")) if vault else []:
        for g in json.loads(ip.read_text(encoding="utf-8")).get("groups", []):
            for e in g["pages"]:
                key = f"{ip.parent.name}/{e['slug']}"
                if e.get("status") != "stale" or e.get("stale"):  # a mark of ours (it has reasons) is re-judged: its cause may have reverted; a recheck's own mark is not ours
                    _check(rep, "wiki", key, e.get("inputs") or [], inp)
                    if e.get("status") == "stale" and key in rep["wiki"]["fresh"] and not e.get("recheck_errs"):  # a page recheck failed stays hidden until recheck passes it
                        rep["wiki"]["clear"].append(key)
                        rep["wiki"]["seen"][key] = e.get("inputs") or []


def _vectors(rep, state, inp):
    import memrove_v3_embed as emb
    path = state / "vectors.sqlite3"
    if not path.is_file():
        return
    shims = {emb.DaemonEmbedder.name: emb.DaemonEmbedder, emb.NgramEmbedder.name: emb.NgramEmbedder, emb.StaticEmbedder.name: emb.StaticEmbedder}  # classes: doc_input reads only `titled` and `fmt`
    search = state / "chatlog" / "search.db"
    sdb = _ro(search) if search.is_file() else None

    def doc(model, rid):
        """-> (state, vec_key of what refresh would embed now) for a link id."""
        if rid.startswith("msg:"):
            row = sdb and rid[4:].isdigit() and sdb.execute("SELECT text FROM m WHERE id=? AND kind='user'", (int(rid[4:]),)).fetchone()
            r = {"text": emb.clean_message(row[0])} if row else None
            st = "live"
        else:
            r = inp.rec(rid)
            # the daemon (EG2) store keeps date-closed records on purpose (_search_only: `memrove search` still ranks them); every store drops a non-servable status
            st = "closed" if r and (r.get("status") in NON_SERVABLE or (model != emb.DaemonEmbedder.name and inp.closed(r))) else "live"
        return ("unreadable", None) if r is None else (st, emb.vec_key(shims[model], *emb.doc_input(r, shims[model])))
    try:
        with contextlib.closing(_ro(path)) as db:
            if "stale" not in {r[1] for r in db.execute("PRAGMA table_info(link)")}:
                rows = db.execute("SELECT id, model, h FROM link").fetchall()
            else:
                rows = db.execute("SELECT id, model, h FROM link WHERE stale IS NOT 1").fetchall()
    except sqlite3.OperationalError:
        return  # no link table yet
    for rid, model, h in rows:
        if model in shims:
            _check(rep, "vectors", f"{model}|{rid}", [[rid, h]], lambda k, m=model: doc(m, k))
        else:
            rep["vectors"]["unknown"].append(f"{model}|{rid}")  # a model whose hash this code cannot recompute
    if sdb:
        sdb.close()


def give_back(engine, m):
    """A stale merge serves nothing, so each predecessor it closed is served again (valid_to, superseded_by cleared): a live input is never left without a record.
    A predecessor retired or rejected, or replaced by something else too, stays closed. Since B1 reflect no longer rebuilds a stale merge, so they stay open. -> ids reopened"""
    import memrove_v3_graph as graph
    import memrove_v3_projections as proj
    out = []
    for pid in (m.get("reflect") or {}).get("from") or []:
        with engine.store._connect() as db:
            row = db.execute("SELECT payload FROM records WHERE id=?", (pid,)).fetchone()
        p = json.loads(row[0]) if row else {}
        if p.get("valid_to") and graph.as_list(p.get("superseded_by")) == [m["id"]] and p.get("status") in (None, "", "active", "superseded"):
            change = {"valid_to": None, "invalid_recorded_at": None, "superseded_by": [], **({"status": "active"} if p.get("status") == "superseded" else {})}
            if proj.update_record(engine, pid, change, expect={k: p.get(k) for k in ("revision", "status", "valid_to")}):  # store first: a crash or a sync after it finds the file closed with its old hash (store fields win), never a store that lost superseded_by
                moved = {**p, **change}
                engine.fields_to_file(moved, (), drop=("valid_to", "invalid_recorded_at", "superseded_by"))  # the file's close lines go too, or a store rebuilt from the vault closes it again
                if moved.get("source_sha256") != p.get("source_sha256"):
                    proj.update_record(engine, pid, {"source_sha256": moved["source_sha256"]})  # a crash before this leaves the new file read as a hand edit by the next sync: harmless, the store is already open
                out.append(pid)
    return out


def mark(rep, engine, state, vault=None):
    """Mark every stale row of a `find` report in its own store. Idempotent. -> {store: number marked}"""
    state, out = Path(state), {}
    out["cards"] = out["merges"] = 0
    import memrove_v3_projections as proj
    for store in ("cards", "merges"):
        for rid in rep[store]["stale"]:
            with engine.store._connect() as db:
                row = db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
            r = json.loads(row[0])
            if json.dumps(forgetscan.record_inputs(r)) != json.dumps(rep[store]["seen"].get(rid)):
                continue  # redrafted or rebuilt since find read it: its fresh inputs were not judged
            change = {"status": "stale", **({"transcript_bytes": None} if store == "cards" else {"stale_why": rep[store]["why"].get(rid)})}  # a card's byte size is its "already drafted" memo: forget it so draft_all asks again; a merge keeps its reason
            if proj.update_record(engine, rid, change, expect={k: r.get(k) for k in ("revision", "status", "valid_to")}):
                out[store] += 1
                if store == "merges":
                    give_back(engine, r)
    import memrove_v3_ideacards as ic
    out["ideacards"] = 0
    if rep["ideacards"]["stale"]:
        with contextlib.closing(ic.connect(state)) as db:
            for i in rep["ideacards"]["stale"]:  # only a row that still holds the inputs find judged: a rebuild in between wins
                raw = (db.execute("SELECT inputs FROM cards WHERE id=?", (i,)).fetchone() or [None])[0]
                if raw and json.loads(raw) == rep["ideacards"]["seen"][i]:
                    out["ideacards"] += db.execute("UPDATE cards SET stale=1 WHERE id=? AND inputs=?", (i, raw)).rowcount
            db.commit()
    import memrove_v3_wiki as wiki
    out["wiki"] = 0
    for ip in sorted((Path(vault) / "wiki").glob("*/index.json")) if vault else []:
        mine = {k.split("/", 1)[1]: v for k, v in rep["wiki"]["why"].items() if k.split("/", 1)[0] == ip.parent.name and k in rep["wiki"]["stale"]}
        clear = {k.split("/", 1)[1] for k in rep["wiki"]["clear"] if k.split("/", 1)[0] == ip.parent.name}

        def put(index):
            for g in index.get("groups", []):
                for e in g["pages"]:
                    if (e.get("inputs") or []) != rep["wiki"]["seen"].get(f"{ip.parent.name}/{e['slug']}"):
                        continue  # republished since find read it: its fresh inputs were not judged, the writer's entry stands
                    if e["slug"] in mine and (e.get("status"), e.get("stale")) != ("stale", mine[e["slug"]]):
                        e["status"], e["stale"] = "stale", mine[e["slug"]]
                        out["wiki"] += 1
                    elif e["slug"] in clear and not e.get("recheck_errs"):
                        e["status"] = "ok"
                        e.pop("stale", None)
            return index
        if mine or clear:
            wiki.index_update(ip, put)
    import memrove_v3_entities as ent
    ents = rep["entities"]["stale"]
    out["entities"] = ent.refresh_stale(engine.store, only=set(ents)) if ents else 0
    import memrove_v3_embed as emb
    out["vectors"] = 0
    if rep["vectors"]["stale"]:
        db = emb.VecStore(state)._db()
        try:
            for k in rep["vectors"]["stale"]:
                model, rid = k.split("|", 1)
                out["vectors"] += db.execute("UPDATE link SET stale=1 WHERE id=? AND model=? AND h=?", (rid, model, rep["vectors"]["seen"][k][0][1])).rowcount  # only the hash find judged
            db.commit()
        finally:
            db.close()
    return out


def scan(engine, vault, state):
    """Worker entry: find, mark, return the counts per store. Local code only, never a model call."""
    rep = find(state, vault)
    marked = mark(rep, engine, state, vault)
    return {s: {"stale": len(rep[s]["stale"]), "unknown": len(rep[s]["unknown"]), "marked": marked.get(s, 0)} for s in STORES}
