"""Inference (phase 3): `reason` assembles the premises an agent has not opened (code only, no model); `infer` saves a conclusion with its premises.
An inference is a record of kind `inference`: `text` is the claim, `why` the one-line rule, `bundle` = ["id@sha", ...] (sha = revise.sha_of, the premise text the agent read),
`derived_from` = the premise ids (egress is the strictest of them, read at read time), `inputs` (a hard forget of a premise removes the inference). Premises are linked with
rests_on edges (origin agent) in the same transaction as the record, so phase 2's walk (close, text change, failing check, reassess) opens review rows on it with no new code.
Never changed by code afterwards: the premises."""
import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import memrove_v3_graph as G
import memrove_v3_revise as revise

MIN_PREMISES, SHOWN_MAX = 2, 2     # a premise set smaller than two is a restatement; read paths hold at most 2 inferences per block or page
CAP_CHARS, TEXT_CHARS, PICKS = 2400, 220, 3
KIND = "inference"


def _proj(rec):
    p = rec.get("project")
    return p if p and p != "unknown" else None


def _ref(item):
    rid, _, sha = str(item).strip().removeprefix("rec:").partition("@")
    if not rid or not sha:
        raise ValueError(f"--from needs id@sha for every premise (the sha `memrove show {rid or '<id>'}` prints); got {item!r}")
    return rid, sha


def inference_id(text, premise_ids):
    """Id = hash(claim, sorted premise ids): the same claim from other premises is another inference (B6)."""
    item = hashlib.sha256((text + "\0" + "\0".join(sorted(premise_ids))).encode()).hexdigest()[:24]
    return item, "obs-" + hashlib.sha256(f"memrove-cli\0{KIND}\0{item}".encode()).hexdigest()[:24]


# ---------------------------------------------------------------- infer
def infer(engine, text, froms, why, session=None, agent="claude-code", ok=None, producer=None, within=None):
    """Save one inference or refuse the whole save. -> (id, status 'created' | 'exists'). Every check, the record (file, row, event), the edges, review_basis and the bundle
    sit in ONE BEGIN IMMEDIATE: an error anywhere rolls the rows back and removes the file, so no record outlives its links (B4).
    producer: who worded the claim when it is not the saving agent (T3: `reflect:<model>`); within(db, id): runs last inside the transaction (T3 accept flips its proposal there)."""
    from memrove_v3 import _json, is_forgotten
    import memrove_v3_capture as capture
    import memrove_v3_sync as sync
    import memrove_v3_topics as topics
    import memrove_v3_trust as trust
    text, why = " ".join(str(text or "").split()), " ".join(str(why or "").split())
    if not text or not why:
        raise ValueError("infer needs the claim and --why (one line: why it follows from the premises)")
    if capture.has_secret(text) or capture.has_secret(why):
        raise ValueError("text looks like it contains a secret; not saved")
    refs = [_ref(i) for i in froms]
    path = wrote = None
    try:
        with engine.store._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            G.ensure(db)
            ids, bundle, projects, premises = [], [], set(), {}
            for want, sha in refs:
                rows = db.execute("SELECT id, payload FROM records WHERE id=? OR id LIKE ? LIMIT 2", (want, want + "%")).fetchall()
                exact = [r for r in rows if r[0] == want]
                if len(rows) != 1 and not exact:
                    raise ValueError(f"premise {want}: " + ("no such record" if not rows else "ambiguous prefix"))
                pid, rec = (exact or rows)[0][0], json.loads((exact or rows)[0][1])
                if ok and not ok(pid):
                    raise ValueError(f"premise {pid}: not visible to this reader")
                if not G.servable(rec):
                    raise ValueError(f"premise {pid}: not live (status {rec.get('status') or 'closed'}); an inference needs live premises")
                if rec.get("kind") == KIND:
                    raise ValueError(f"premise {pid} is an inference; premises are records, not conclusions")
                if (cur := revise.sha_of(rec)) != sha:
                    raise ValueError(f"premise {pid} changed since you read it (sha {cur}, you gave {sha}); run `memrove show {pid}` and decide again")
                ids.append(pid)
                bundle.append(f"{pid}@{sha}")
                premises[pid] = rec
                if _proj(rec):
                    projects.add(_proj(rec))
            if len(set(ids)) != len(ids):
                raise ValueError("--from names a premise twice")
            if len(ids) < MIN_PREMISES:
                raise ValueError("an inference needs at least 2 premises; one premise is a restatement")
            if len(projects) > 1:
                raise ValueError(f"premises come from {len(projects)} projects ({', '.join(sorted(projects))}); an inference rests on one project or project-less records")
            item, rid = inference_id(text, ids)
            old = db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
            if old:
                if not G.servable(json.loads(old[0])):
                    raise ValueError(f"this inference exists as {rid} and is closed; it is not saved again (reopen or reword it)")
                held = [r for (r,) in db.execute("SELECT DISTINCT root FROM review WHERE rid=? AND state='open'", (rid,)) if r in ids]
                return rid, "exists" + (":" + ",".join(held) if held else "")   # D3: a premise changed since the save; the old sha stays until settle --keep answers the row
            if is_forgotten(db, {"id": rid, "text": text}):
                raise ValueError("this text was forgotten by the owner; not saved")
            digest = rid.removeprefix("obs-")
            relative = f"notes/observed/{KIND}/{digest}.md"
            when = datetime.now(timezone.utc)
            meta = trust.stamp({"origin_type": "agent_inference", "source_item_id": item, "status": "active", "confidence": 0.7, "valid_from": when.date().isoformat(),
                                "key": capture.key_of(text), "why": why, "agent": agent, "id": rid, "kind": KIND, "source_system": "memrove-cli",
                                "recorded_at": when.isoformat(timespec="seconds"), "bundle": bundle, "derived_from": ids,
                                "inputs": _inputs(db, ids), **({"project": next(iter(projects))} if projects else {}), **({"session": session} if session else {}),
                                **({"producer": producer} if producer else {})})
            content = sync.render(meta, text + "\n")
            path = engine._path(relative)
            if path.exists():
                raise ValueError("source exists; sync the vault and run again")
            path.parent.mkdir(parents=True, exist_ok=True)
            sync.atomic(path, content)
            wrote = path
            rec = engine._read(relative, db)
            rec["text"] = text   # the file body ends in a newline the claim does not carry; remember's records keep the claim as typed
            rec.setdefault("first_seen", when.isoformat(timespec="seconds"))
            payload = _json(rec)
            db.execute("INSERT INTO records VALUES (?,?)", (rid, payload))
            db.execute("INSERT INTO events (event_type, record_id, revision, record) VALUES ('ingest',?,?,?)", (rid, rec["revision"], payload))
            db.execute("INSERT OR REPLACE INTO markdown_sources VALUES (?,?)", (rid, relative))
            topics.queue_new(db, rec)
            prov = G.provenance("agent:memrove-cli", "agent", session=session)
            for pid in ids:
                if G.type_edge(db, rid, pid, "rests_on", why, prov) not in ("new", "updated"):
                    raise ValueError(f"{pid}: a higher-origin edge holds the pair; no link written")
                revise.on_link(db, rid, pid)
                if db.execute("SELECT sha FROM review_basis WHERE rid=? AND root=?", (rid, pid)).fetchone() is None:
                    raise ValueError(f"{pid}: review basis not written")
            if within:
                within(db, rid)
    except BaseException:
        if wrote is not None and wrote.exists():   # the rows are rolled back (the `with` left first): the file goes too, or a sync would index a claim without its links
            wrote.unlink()
        raise
    return rid, "created"


def relink(db, rec):
    """sync calls this for an inference record it indexes for the first time (a note a killed `infer` left, or a store rebuilt from the vault): the links infer writes in its transaction
    are written again from the bundle. A live premise gets its rests_on edge and a review_basis row holding the BUNDLE's sha, so a premise edited since the save opens a text row at once;
    a premise that is closed or gone gets its close row (ref = the last close seq, '0' when none), the way phase 2 does for a closed root. Existing edges and basis rows stay."""
    rid = rec["id"]
    for b in rec.get("bundle") or []:
        pid, _, sha = b.partition("@")
        prem = revise._row(db, pid)
        if prem is not None and G.servable(prem):
            edge = db.execute(f"SELECT 1 FROM graph_edges WHERE src=? AND dst=? AND {revise.EDGE}", (rid, pid)).fetchone()
            if not edge:
                G.type_edge(db, rid, pid, "rests_on", rec.get("why") or "bundle premise", G.provenance("agent:memrove-cli", "agent", session=rec.get("session")))
            db.execute("INSERT OR IGNORE INTO review_basis(rid,root,sha) VALUES (?,?,?)", (rid, pid, sha))
            revise.on_update(db, pid, {"text": 1})   # text_step: a premise whose sha differs from the basis opens its row
        else:
            db.execute("INSERT OR IGNORE INTO review_basis(rid,root,sha) VALUES (?,?,?)", (rid, pid, sha))
            last = str(db.execute("SELECT max(seq) FROM record_closes WHERE rid=?", (pid,)).fetchone()[0] or 0)
            revise.reconcile(db, pid, "close", last, revise._first_of(db, pid, "close", last) + [rid])


def _inputs(db, ids):
    """[[rec:<id>, hash of its text]]: the shape forgetscan reads, so a hard forget of a premise removes the inference (its claim restates the premise)."""
    from memrove_v3 import text_hash
    out = [[f"rec:{i}", text_hash(json.loads(db.execute("SELECT payload FROM records WHERE id=?", (i,)).fetchone()[0]).get("text"))] for i in ids]
    return json.dumps(out, ensure_ascii=False)


# ---------------------------------------------------------------- read side
def _ro(state):
    path = Path(state) / "memory.sqlite3"
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=1) if path.is_file() else None


def info(state, rids):
    """{rid: {"from": [premise ids], "by": agent}} for the records among `rids` that are inferences. Own read-only connection; any trouble -> {} (a label never costs a read)."""
    rids = [str(r).removeprefix("rec:") for r in dict.fromkeys(rids or ())]
    try:
        db = _ro(state)
        if not rids or db is None:
            return {}
        try:
            out = {}
            for rid, p in db.execute(f"SELECT id, payload FROM records WHERE json_extract(payload,'$.kind')=? AND id IN ({','.join('?' * len(rids))})", (KIND, *rids)):
                r = json.loads(p)
                by = r.get("agent") or "agent"
                out[rid] = {"from": [b.partition("@")[0] for b in r.get("bundle") or []], "by": f"{r['producer']}, accepted by {by}" if r.get("producer") else by}
            return out
        finally:
            db.close()
    except sqlite3.Error:
        return {}


def label(i):
    return f"inference (from {', '.join(i['from'])}; by {i['by']})"


def labels(state, rids):
    return {r: label(i) for r, i in info(state, rids).items()}


def arrange(state, items, rid_of, slots=SHOWN_MAX):
    """Order and cap what a block or page shows: at most `slots` inferences (the first ones), and a premise that matches the same query stands above its inference. -> list"""
    import memrove_v3_servegate as servegate
    items = list(items)
    inf = info(state, [rid_of(x) for x in items])
    if not inf:
        return items
    if not servegate.serving(state):   # the last content check was below the bar: inferences are on request only
        slots = 0
    kept, n = [], 0
    for x in items:
        if rid_of(x) in inf:
            n += 1
            if n > slots:
                continue
        kept.append(x)
    for x in [x for x in kept if rid_of(x) in inf]:
        at = kept.index(x)
        for p in inf[rid_of(x)]["from"]:
            j = next((k for k, y in enumerate(kept) if rid_of(y) == p), None)
            if j is not None and j > at:
                kept.insert(at, kept.pop(j))
                at += 1
    return kept


# ---------------------------------------------------------------- G1
def violations(db):
    """G1 over a store: every live inference has, per bundle premise, (a live premise with an equal sha, or a kept or open review row on it) and an open rests_on edge of an allowed
    origin while the premise is live (closing it ends its edges; the review row answers for it). -> [(inference id, premise id, what)]; 0 rows is the gate."""
    out = []
    for rid, p in db.execute("SELECT id, payload FROM records WHERE json_extract(payload,'$.kind')=?", (KIND,)).fetchall():
        rec = json.loads(p)
        if not G.servable(rec):
            continue
        for b in rec.get("bundle") or []:
            pid, _, sha = b.partition("@")
            row = db.execute("SELECT payload FROM records WHERE id=?", (pid,)).fetchone()
            live = row is not None and G.servable(json.loads(row[0])) and revise.sha_of(json.loads(row[0])) == sha
            if not live and not db.execute("SELECT 1 FROM review WHERE rid=? AND root=? AND state IN ('open','kept')", (rid, pid)).fetchone():
                out.append((rid, pid, "premise not live or changed, and no open or kept review row"))
            gone = row is None or not G.servable(json.loads(row[0]))   # a closed premise ends its edges by design; its review row is what holds then
            if not gone and not db.execute(f"SELECT 1 FROM graph_edges WHERE src=? AND dst=? AND {revise.EDGE}", (rid, pid)).fetchone():
                out.append((rid, pid, "no open rests_on edge of an allowed origin"))
        if len(rec.get("bundle") or []) < MIN_PREMISES:
            out.append((rid, "", "fewer than 2 premises"))
    return out


def guard_edge(db, a, b):
    """settle's guard (B5): the premise edge of an inference is answered with --keep or --retire only; unlinking it would leave a bundle nothing maintains."""
    for inf, other in ((a, b), (b, a)):
        row = db.execute("SELECT payload FROM records WHERE id=?", (inf,)).fetchone()
        rec = json.loads(row[0]) if row else {}
        if rec.get("kind") == KIND and any(x.partition("@")[0] == other for x in rec.get("bundle") or []):
            raise ValueError(f"{other} is a premise of the inference {inf}: its link is not removed or retyped (settle {inf} {other} --keep | --retire answers a review; "
                             f"save a new inference to change the premises)")


# ---------------------------------------------------------------- reason
def _opened(db, session):
    """{record id: sha the session saw at its latest open (None for a row written before the sha column)}. The session key is the one reason's caller resolved, the one the open paths log under."""
    import memrove_v3_exposure as ex
    if not session:
        return {}
    try:
        sha = "sha" if "sha" in {r[1] for r in db.execute("PRAGMA table_info(exposure)")} else "NULL"
        rows = db.execute(f"SELECT item_id, {sha} FROM exposure WHERE session=? AND path IN ({','.join('?' * len(revise.OPENED))}) ORDER BY ts, rowid", (ex.key(session), *revise.OPENED))
        return {i.removeprefix("rec:"): s for i, s in rows}   # ascending: the last open wins
    except sqlite3.Error:   # no exposure table yet: nothing was opened that code knows of
        return {}


SEED_KINDS = ("decision", "rejected", "lesson", "preference")


def _seeds(db, state, query, project):
    """Seed ids for a question, best first. Order = what `memrove search` ranks for its rec: hits (bm25 over the saved records, fused by RRF with the embedding lane when the vectors and the daemon are there; chatsearch._hybrid's rule, w2).
    Gate = recall's relevance gate (IDF coverage, 2 matching terms): a record the gate does not pass is no seed, and a question it passes nothing for abstains, however near the embeddings are.
    Only the project's and project-less records enter either lane, so a project's records are not crowded out by another project's."""
    import memrove_v3_chatsearch as cs
    import memrove_v3_recall as recall
    gate = {h["r"]["id"] for h in recall._rank(recall._load(recall.StateStore(state)), recall.terms(query), gate=True)}
    q = cs.terms(query)
    if not gate or q is None:
        return []
    allowed = {r for (r,) in db.execute(f"SELECT id FROM records WHERE json_extract(payload,'$.kind') IN ({','.join('?' * len(SEED_KINDS))}) "
                                        "AND (? IS NULL OR coalesce(json_extract(payload,'$.project'),'') IN ('','unknown',?))", (*SEED_KINDS, project, project))}
    live = [x for x in cs._live(state) if x[0] in allowed]
    lanes = [[r[0] for _, r in cs._bm25(live, q, cs.DENSE_POOL)],
             cs._dense(state, query, live) if (Path(state) / "vectors.sqlite3").is_file() else []]   # no vectors, no daemon call
    score = {}
    for w, ids in zip((1, 2), lanes):
        for rank, i in enumerate(ids):
            score[i] = score.get(i, 0.0) + w / (60 + rank + 1)
    return [i[4:] for i in sorted(score, key=lambda i: -score[i]) if i[4:] in gate]


def _near(db, rid):
    """[(id, why picked)] around one record, in the order the reader should weigh them: what it rests on, exceptions, what rests on it, refinements, its replacers, its topic."""
    out = []
    q = lambda sql, *a: [r for r in db.execute(sql, a)]
    out += [(d, "it rests on this") for (d,) in q("SELECT dst FROM graph_edges WHERE src=? AND type='rests_on' AND valid_to IS NULL", rid)]
    out += [(s if d == rid else d, "contradicts it (an exception)") for s, d in q("SELECT src, dst FROM graph_edges WHERE (src=? OR dst=?) AND type='contradicts' AND valid_to IS NULL", rid, rid)]
    out += [(s, "rests on it") for (s,) in q("SELECT src FROM graph_edges WHERE dst=? AND type='rests_on' AND valid_to IS NULL", rid)]
    out += [(s if d == rid else d, "refines it, or is refined by it") for s, d in q("SELECT src, dst FROM graph_edges WHERE (src=? OR dst=?) AND type='refines' AND valid_to IS NULL", rid, rid)]
    rec = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])
    out += [(i, "replaced it") for i in G.as_list(rec.get("superseded_by"))]
    try:
        out += [(o, "same topic") for (o,) in q("SELECT record_id FROM topic_attach WHERE topic_id IN (SELECT topic_id FROM topic_attach WHERE record_id=?) AND record_id!=? ORDER BY record_id DESC LIMIT 4", rid, rid)]
    except sqlite3.OperationalError:   # a store without topics
        pass
    return out


def reason(state, query, session=None, ok=None, cap=CAP_CHARS, project=None):
    """The premises worth reasoning over for a question or a record id, as text. Code only. Leaves out a record this session opened (show, zoom, why) unless its text changed since the open
    (sha differs: listed again, marked); abstains when none is left. With `project`, a question seeds only from that project and project-less records: infer refuses premises from two projects."""
    import memrove_v3_exposure as ex
    query = " ".join(str(query or "").split())
    if not query:
        raise ValueError("reason needs a question or a record id")
    db = _ro(state)
    if db is None:
        return "reason: abstain - no store yet"
    try:
        seed = db.execute("SELECT id FROM records WHERE id=? OR id LIKE ? LIMIT 2", (query.removeprefix("rec:"), query.removeprefix("rec:") + "%")).fetchall() if " " not in query else []
        if len(seed) == 1 or (seed and any(r[0] == query for r in seed)):
            seeds = [(query.removeprefix("rec:") if any(r[0] == query.removeprefix("rec:") for r in seed) else seed[0][0], "the record you named")]
            term = f"record {seeds[0][0]}"
            named = db.execute("SELECT payload FROM records WHERE id=?", (seeds[0][0],)).fetchone()
            project = _proj(json.loads(named[0])) if named else None   # a named record's own project, not the cwd's
        else:
            seeds = [(i, "matches the question") for i in _seeds(db, state, query, project)[:PICKS]]
            term = f'"{query[:60]}"'
        opened, picked = _opened(db, session), {}
        order = list(seeds)
        for sid, _ in seeds:
            row = db.execute("SELECT 1 FROM records WHERE id=?", (sid,)).fetchone()
            order += _near(db, sid) if row else []
        for rid, why in order:
            if rid in picked:
                continue
            row = db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
            rec = json.loads(row[0]) if row else None
            if not rec or not G.servable(rec) or rec.get("kind") in (KIND, "card", "session") or (ok and not ok(rid)) or rec.get("visibility") == "private" \
                    or (project and _proj(rec) not in (None, project)):
                continue
            if rid in opened:   # opened: listed again only when its text differs from what the session read; a row with no sha (written before the column) stays out
                if opened[rid] is None or opened[rid] == revise.sha_of(rec):
                    continue
                why = f"changed since you opened it ({why})"
            picked[rid] = (rec, why)
        lines, used = [], 0
        for n, (rid, (rec, why)) in enumerate(picked.items(), 1):
            text = " ".join(str(rec.get("text") or rec.get("title") or rec.get("approach") or "").split())
            text = text if len(text) <= TEXT_CHARS else text[:TEXT_CHARS - 1] + "…"
            entry = f"{n}. {rid}@{revise.sha_of(rec)} {rec.get('kind')} {str(rec.get('valid_from') or '')[:10]} [{_proj(rec) or 'no project'}]: {text}\n   picked: {why}"
            if used + len(entry) > cap and lines:
                break
            lines.append(entry)
            used += len(entry)
        if len(lines) < MIN_PREMISES:   # an inference needs 2 premises: one record left is a restatement, not a conclusion
            return (f"reason: abstain - {term}: {len(lines)} qualifying record(s) you have not opened (what it rests on, contradicts, replaced, or shares its topic); "
                    f"an inference needs {MIN_PREMISES}. Nothing to infer from.")
        ex.log(state, "reason", [x.split(" ", 2)[1].partition("@")[0] for x in lines], "reason", ex.key(session))   # the key the opens are read under, not env_session (--session differs)
        head = (f"reason: {len(lines)} record{'s' if len(lines) > 1 else ''} for {term}, none opened in this session unless marked changed since you opened it ({used} chars). Reason over them with what you have open; "
                "if two or more together support a conclusion no single record states: memrove infer \"<claim>\" --from <id>@<sha>,<id>@<sha> --why \"<why it follows>\". If nothing follows, save nothing.")
        return "\n".join([head, *lines])
    finally:
        db.close()
