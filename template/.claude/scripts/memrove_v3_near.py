"""Save-time near edges: every record a sync stores or changes gets up to MAX_NEAR `near` edges to live records of its project, in the same transaction as
the save. Coverage, not a relation: the score is the mean of a bm25 share and a dense cosine, an edge needs FLOOR. Origin `auto`, no model call.
An edge the agent typed (settle, link), a pair it called unrelated (tombstone) and any other edge between the pair are never touched or re-made.
The `near_done` mark holds the text hash the record's edges were made from: a re-sync of unchanged text adds nothing, a changed text replaces its own auto edges only."""
import array
import hashlib
import json
import math
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import memrove_v3_graph as G
from memrove_v3_nudge import GONE
from memrove_v3_recall import terms

KINDS = G.NODE_KINDS + ('note',)
MAX_NEAR = 3
# FLOOR: mean of the bm25 share (query self-score = 1) and the static-potion cosine. Picked on the live store (300 random live records against their project's
# live records, 175,796 pairs): 0.30-0.35 holds pairs that only share a cosine (a different subject), 0.35-0.40 holds same-subject pairs; at 0.35, 62% of saves get one edge.
FLOOR = 0.35
K1, B = 1.2, 0.75
MAX_EMBED = 400   # records of a pool without a cached vector that a save embeds itself; more than this waits for the embed job (their dense lane is 0 until then)
BUDGET_S = 20.0   # a sync that stores many records stops linking after this long; the rest wait in near_done (sha '') for the next sync
PROV_BY = 'code:near'
# Write-up edges: one `near` edge per record to the doc whose handle (title, front-matter decision, first paragraph) is most similar, in the record's
# project or any project's docs/research. DOC_FLOOR picked on the live store 2026-11-29 (300 random live records against 4,285 docs): at 0.45, 48 of 300
# get one and 13 of 14 read pairs were the record's own write-up or its subject; 0.40-0.45 was mostly a different subject.
DOC_FLOOR = 0.45
DOC_EMBED = 40   # doc handles without a cached vector that one sync embeds (all 4,285 take about 57 s on this Mac); while any lack one, a linked record is stamped ':d0' and re-linked by a later sync


def text_of(r):
    return ' '.join(f"{r.get('title') or ''} {r.get('text') or ''}".split())


def sha_of(r):
    return hashlib.sha256((text_of(r) + '\0' + str(r.get('project') or '')).encode()).hexdigest()   # the project is part of what the edges were made from


def live(r, gone=(), today=None):
    today = today or datetime.now(timezone.utc).date().isoformat()
    return (r.get('kind') in KINDS and r.get('status') not in GONE and r.get('visibility') != 'private' and r.get('verdict') != 'reject'
            and r.get('id') not in gone and not (r.get('valid_to') and str(r['valid_to'])[:10] <= today))


class Linker:
    """One per sync: pools, indexes and vectors are built once per project."""

    def __init__(self, db, state):
        self.db, self.state, self.pools, self.emb, self.floor, self._docs = db, state, {}, False, FLOOR, None
        self.gone = {v for (v,) in db.execute("SELECT j.value FROM records, json_each(records.payload,'$.supersedes') j")}

    def embedder(self, say=True):
        if self.emb is False:
            try:
                import memrove_v3_embed as E
                from memrove_v3_hybrid import config
                cfg = config(self.state)
                self.floor = float(cfg.get('near_floor') or FLOOR)
                self.emb = E.get_embedder(cfg['embedder'] if cfg['embedder'] != 'daemon' else 'auto')
            except Exception as exc:   # no embedder: the dense lane is 0 and only a strong bm25 share passes; said once
                if say:
                    print(f'memrove: near edges without the dense lane ({type(exc).__name__}: {exc})', file=sys.stderr)
                self.emb = None
        return self.emb

    def pool(self, project):
        if project not in self.pools:
            import json
            recs = {}
            for (p,) in self.db.execute("SELECT payload FROM records WHERE json_extract(payload,'$.project')=?", (project,)):
                r = json.loads(p)
                if live(r, self.gone):
                    recs[r['id']] = r
            self.pools[project] = index(recs, lambda r: text_of(r))
        return self.pools[project]

    def docs(self):
        """The doc pool: every indexed doc as {project, research, text, h}; empty when the store has no docs table."""
        if self._docs is None:
            recs = {}
            try:
                rows = self.db.execute('SELECT id, project, path, title, summary, data FROM docs').fetchall()
            except sqlite3.Error:
                rows = []
            for id_, project, path, title, summary, data in rows:
                try:
                    fm = json.loads(data or '{}').get('fm') or {}
                except (ValueError, AttributeError):
                    fm = {}
                text = ' '.join(f"{title or ''} {fm.get('decision') or ''} {summary or ''}".split())
                recs[id_] = {'project': project, 'research': str(path or '').startswith('docs/research/'), 'text': text, 'h': hashlib.sha256(text.encode()).hexdigest()[:24]}
            self._docs = index(recs, lambda d: d['text'])
        return self._docs

    def doc_vecs(self, pool):
        """Doc vectors from their own cache table (docvec in vectors.sqlite3, keyed by handle hash); up to DOC_EMBED missing ones are embedded and stored. Never raises."""
        if pool['vecs'] is None:
            pool['vecs'], pool['full'], pool['err'] = {}, False, False
            emb = self.embedder(say=False)
            if not emb or emb.name.startswith('daemon') or not pool['recs']:
                pool['full'] = not pool['recs']
                return pool['vecs']
            import memrove_v3_embed as E
            try:
                vdb = E.VecStore(self.state)._db()
                try:
                    vdb.execute('CREATE TABLE IF NOT EXISTS docvec(h TEXT, model TEXT, v BLOB, PRIMARY KEY(h, model)) WITHOUT ROWID')
                    have = {}
                    for h, blob in vdb.execute('SELECT h, v FROM docvec WHERE model=?', (emb.name,)):
                        a = array.array('f')
                        a.frombytes(blob)
                        have[h] = a
                    miss = list(dict.fromkeys(d['h'] for d in pool['recs'].values() if d['h'] not in have))[:DOC_EMBED]
                    if miss:
                        text = {d['h']: d['text'] for d in pool['recs'].values()}
                        for h, v in zip(miss, emb.embed([text[h] for h in miss])):
                            have[h] = v
                            vdb.execute('INSERT OR REPLACE INTO docvec VALUES (?,?,?)', (h, emb.name, array.array('f', v).tobytes()))
                        live = {d['h'] for d in pool['recs'].values()}
                        vdb.executemany('DELETE FROM docvec WHERE h=? AND model=?', [(h, emb.name) for h in set(have) - live])   # a changed or removed doc's old handle
                        vdb.commit()
                finally:
                    vdb.close()
            except Exception as exc:   # locked or unreadable cache, or the embedder failed: not "no vectors"; the record keeps its write-up edge and is re-linked later
                print(f'memrove: write-up vectors not read ({type(exc).__name__}: {exc})', file=sys.stderr)
                pool['err'] = True
                return pool['vecs']
            pool['vecs'] = {i: have[d['h']] for i, d in pool['recs'].items() if d['h'] in have}
            pool['full'] = len(pool['vecs']) == len(pool['recs'])
        return pool['vecs']

    def docs_ready(self):
        """True when the doc lane is complete: no docs, or every doc has a vector and the cache was read."""
        pool = self.docs()
        if not pool['recs']:
            return True
        if not self.embedder(say=False):
            return False
        self.doc_vecs(pool)
        return pool['full'] and not pool['err']

    def doc_best(self, rec, qv):
        """-> (score, bm25 share, cosine, doc id) of the best doc of rec's project or any docs/research doc, None, or 'error' (the vector cache could not be read)."""
        pool = self.docs()
        if not pool['recs']:
            return None
        vecs = self.doc_vecs(pool) if qv is not None else {}
        if pool.get('err'):
            return 'error'
        allow = lambda d: d['project'] == rec['project'] or d['research']
        ranked = score_all(pool, text_of(rec), qv, vecs, lambda i: allow(pool['recs'][i]))
        return ranked[0] if ranked else None

    def dense(self, pool, say=True):
        """True when every live record of the pool has a vector (an embedder loaded and the cache or the save's own embedding covers the pool)."""
        return bool(self.embedder(say)) and all(i in self.vecs(pool, say) for i in pool['recs'])

    def vecs(self, pool, say=True):
        if pool['vecs'] is None:
            pool['vecs'] = {}
            if emb := self.embedder(say):
                import memrove_v3_embed as E
                pool['vecs'] = dict(E.VecStore(self.state, readonly=True).load(emb.name, list(pool['recs'])))
                miss = [i for i in pool['recs'] if i not in pool['vecs']]   # saved since the last embed run, or a kind the embed job skips (notes): embedded here
                if miss and not emb.name.startswith('daemon'):   # a daemon embedder is a process call per text: not here
                    pool['vecs'].update(own_vecs(self.state, emb, {i: E.embed_text(pool['recs'][i]) for i in miss}))
        return pool['vecs']

    def qvec(self, rec):
        if emb := self.embedder():
            import memrove_v3_embed as E
            return emb.embed([E.embed_text(rec)])[0]
        return None

    def rank(self, rec, qv=False):
        """-> [(score, bm25 share, cosine, id)] best first, for the live records of rec's project (rec itself left out)."""
        pool = self.pool(rec['project'])
        qv = self.qvec(rec) if qv is False else qv
        return score_all(pool, text_of(rec), qv, self.vecs(pool) if qv is not None else {}, lambda i: i != rec['id'])

    def link(self, rec):
        """Write rec's near edges (cap MAX_NEAR) and its edges-done mark. -> the ids linked, or None when nothing was to be done."""
        db, rid = self.db, rec['id']
        if not rec.get('project') or not live(rec, self.gone):
            db.execute("DELETE FROM near_done WHERE id=? AND sha=''", (rid,))   # a queued record that cannot be linked leaves the queue
            return None
        sha = sha_of(rec)
        done = db.execute('SELECT sha FROM near_done WHERE id=?', (rid,)).fetchone()
        if done and done[0] == sha:
            return None
        pool = self.pool(rec['project'])
        if done and done[0] == sha + ':d0' and not (self.dense(pool, say=False) and self.docs_ready()):   # made without the dense lane (no embedder, or the pool had no vectors yet): redo it once the lane is there
            return None   # shortcut: a pool that never gets all its vectors is probed on every sync; upgrade with a retry stamp
        prov = G.provenance(PROV_BY, 'code')
        qv = self.qvec(rec)
        ranked = self.rank(rec, qv)
        similar = {i for s, _, _, i in ranked if s >= self.floor}
        for (src,) in db.execute("SELECT src FROM graph_edges WHERE dst=? AND type='near' AND origin='auto'", (rid,)).fetchall():
            if src not in similar:   # an edge another record made to this one, from this record's old text or project: it goes when the pair is no longer similar
                db.execute("DELETE FROM graph_edges WHERE src=? AND dst=? AND type='near' AND origin='auto'", (src, rid))
                db.execute('DELETE FROM typer_queue WHERE src=? AND dst=?', (src, rid))
        taken = {r[0] for r in db.execute("SELECT dst FROM graph_edges WHERE src=? AND NOT (type='near' AND origin='auto') UNION SELECT src FROM graph_edges WHERE dst=?", (rid, rid))}   # a pair that has any edge already is covered; this record's own auto edges are re-decided, so a neighbour that stays similar keeps its edge
        keep = []
        for s, b, c, i in ranked:
            if s < self.floor:
                break
            if i not in taken and not G.tombstoned(db, rid, i):
                keep.append((i, s, b, c))
            if len(keep) == MAX_NEAR:
                break
        doc = self.doc_best(rec, qv)
        doc_err = doc == 'error'   # the write-up lane could not be read: this record's write-up edge stays as it is
        doc = doc if doc and not doc_err and doc[0] >= DOC_FLOOR and doc[3] not in taken and not G.tombstoned(db, rid, doc[3]) else None
        gone = [r for r in db.execute("SELECT dst FROM graph_edges WHERE src=? AND type='near' AND origin='auto'", (rid,))
                if r[0] not in {k[0] for k in keep} | {doc and doc[3]} and not (doc_err and r[0].startswith('doc:'))]
        for (d,) in gone:   # a changed text replaces this record's own auto edges, nothing else
            db.execute("DELETE FROM graph_edges WHERE src=? AND dst=? AND type='near' AND origin='auto'", (rid, d))
            db.execute('DELETE FROM typer_queue WHERE src=? AND dst=?', (rid, d))
        from memrove_v3_queue import flag
        typer_on = flag(self.state, 'graph_typer')
        for i, s, b, c in keep:
            G.add_edge(db, rid, i, 'near', f'similar text (bm25 {b:.2f}, dense {c:.2f})', prov, score=round(s, 4))
            if typer_on:   # the typer is off by decision: a queue nothing drains only grows
                db.execute("INSERT OR IGNORE INTO typer_queue(src,dst,ts) VALUES (?,?,?)", (rid, i, prov['at']))
        if doc:   # a write-up edge: coverage only, never queued for the typer (it reads records) and never offered for settle
            s, b, c, i = doc
            G.add_edge(db, rid, i, 'near', f'similar write-up (bm25 {b:.2f}, dense {c:.2f})', prov, score=round(s, 4))
        complete = self.dense(pool) and not doc_err and self.docs_ready()   # every record and doc of the lanes had a vector
        db.execute('INSERT OR REPLACE INTO near_done VALUES (?,?,?)', (rid, sha if complete else sha + ':d0', prov['at']))
        return [k[0] for k in keep]


def link_all(db, state, records, budget_s=BUDGET_S):
    """The save path: link each record (a dict with `id`), one SAVEPOINT per record so a failure loses only that record's edges, never the save.
    Records the time budget leaves are marked queued (near_done sha '') and linked first by the next call. -> warnings [{'source': 'near', 'reason': ...}]"""
    import json
    G.ensure(db)
    todo = {r['id']: r for r in records}
    try:   # outside the per-record savepoint: whatever fails here costs the edges only, the records wait in the queue (sha '') for the next sync
        for (rid, p) in db.execute("SELECT n.id, r.payload FROM near_done n JOIN records r ON r.id=n.id WHERE n.sha='' OR n.sha LIKE '%:d0' ORDER BY n.sha<>'', n.ts LIMIT 100"):
            todo.setdefault(rid, json.loads(p))
        if not todo:
            return []
        lk = Linker(db, state)
    except Exception as exc:
        db.executemany("INSERT OR REPLACE INTO near_done VALUES (?,'',?)", [(rid, G.now()) for rid in todo])
        print(f'memrove: near edges not written ({type(exc).__name__}: {exc})', file=sys.stderr)
        return [{'source': 'near', 'reason': f'{type(exc).__name__}: {exc}'}]
    warnings, start = [], time.monotonic()
    for rid, rec in todo.items():
        if time.monotonic() - start > budget_s:
            db.execute("INSERT OR REPLACE INTO near_done SELECT ?, '', ? WHERE NOT EXISTS (SELECT 1 FROM near_done WHERE id=? AND sha LIKE '%:d0')", (rid, G.now(), rid))   # replace: an edited record has a row with its old sha; a ':d0' row is picked up by itself
            continue
        db.execute('SAVEPOINT near')
        try:
            lk.link(rec)
        except Exception as exc:   # unknown: the save stands, the edges of this record do not, and it is said (stderr and the sync warnings)
            db.execute('ROLLBACK TO near')
            db.execute("INSERT OR REPLACE INTO near_done VALUES (?,'',?)", (rid, G.now()))   # queued: the next sync tries again
            warnings.append({'source': 'near', 'reason': f'{rid}: {type(exc).__name__}: {exc}'})
            print(f'memrove: near edges of {rid} not written ({type(exc).__name__}: {exc})', file=sys.stderr)
        db.execute('RELEASE near')
    return warnings


def of(db, rid, n=MAX_NEAR):
    """-> [(id, score)] the auto near edges to records the save of rid wrote, best first (the offer)."""
    return db.execute("SELECT dst, score FROM graph_edges WHERE src=? AND type='near' AND origin='auto' AND valid_to IS NULL AND dst NOT LIKE 'doc:%' ORDER BY score DESC, dst LIMIT ?", (rid, n)).fetchall()


def doc_of(db, rid):
    """-> (doc id, score) of the write-up edge the save of rid wrote, else None."""
    return db.execute("SELECT dst, score FROM graph_edges WHERE src=? AND type='near' AND valid_to IS NULL AND dst LIKE 'doc:%' ORDER BY score DESC LIMIT 1", (rid,)).fetchone()


def doc_handle(db, did):
    """-> (path to open with `memrove doc`, decision or title) of a doc still in the index, else None."""
    row = db.execute('SELECT project, path, title, data FROM docs WHERE id=?', (did,)).fetchone()
    if not row:
        return None
    project, path, title, data = row
    try:
        fm = json.loads(data or '{}').get('fm') or {}
    except (ValueError, AttributeError):
        fm = {}
    try:
        import memrove_v3_docsearch as ds
        root = ds.root_of(project)
    except Exception:
        root = None
    return (str(root / path) if root else path), ' '.join(str(fm.get('decision') or title or '').split())


def own_vecs(state, emb, texts, limit=None):
    """{id: text} -> {id: vector} for the records the embed job's cache lacks: read from near's own cache (table recvec in vectors.sqlite3, keyed by text hash),
    and up to `limit` missing ones embedded and stored, so a pool converges over a few syncs. A cache that cannot be read: in-memory only, up to `limit`. Never raises."""
    import memrove_v3_embed as E
    limit = MAX_EMBED if limit is None else limit
    hs = {i: hashlib.sha256(t.encode()).hexdigest()[:24] for i, t in texts.items()}
    have = {}
    try:
        vdb = E.VecStore(state)._db()   # the embed job's file: made with its own tables when this is the first writer
        try:
            vdb.execute('CREATE TABLE IF NOT EXISTS recvec(h TEXT, model TEXT, v BLOB, PRIMARY KEY(h, model)) WITHOUT ROWID')
            want = list(set(hs.values()))
            for k in range(0, len(want), 500):
                part = want[k:k + 500]
                for h, blob in vdb.execute(f"SELECT h, v FROM recvec WHERE model=? AND h IN ({','.join('?' * len(part))})", (emb.name, *part)):
                    a = array.array('f')
                    a.frombytes(blob)
                    have[h] = a
            miss = list(dict.fromkeys(h for h in hs.values() if h not in have))[:limit]
            if miss:
                text = {hs[i]: t for i, t in texts.items()}
                for h, v in zip(miss, emb.embed([text[h] for h in miss])):
                    have[h] = v
                    vdb.execute('INSERT OR REPLACE INTO recvec VALUES (?,?,?)', (h, emb.name, array.array('f', v).tobytes()))
                vdb.commit()
        finally:
            vdb.close()
    except Exception as exc:
        print(f'memrove: near vector cache not used ({type(exc).__name__}: {exc})', file=sys.stderr)
        if len(texts) <= limit:
            try:
                have = {hs[i]: v for i, v in zip(texts, emb.embed(list(texts.values())))}
            except Exception:
                have = {}
    return {i: have[h] for i, h in hs.items() if h in have}


def index(recs, text):
    """{id: item} -> a bm25 pool {recs, tf, df, post, len, vecs}."""
    tf = {i: Counter(terms(text(r))) for i, r in recs.items()}
    df = Counter(t for c in tf.values() for t in c)
    post = defaultdict(list)
    for i, c in tf.items():
        for t, n in c.items():
            post[t].append((i, n))
    return {'recs': recs, 'tf': tf, 'df': df, 'post': post, 'len': {i: sum(c.values()) for i, c in tf.items()}, 'vecs': None}


def score_all(pool, qtext, qv, vecs, allow):
    """-> [(score, bm25 share, cosine, id)] best first over the pool items `allow` passes: mean of the bm25 share (self-score = 1) and the cosine."""
    n = len(pool['recs']) or 1
    avg = sum(pool['len'].values()) / n or 1
    idf = lambda t: math.log(1 + (n - pool['df'].get(t, 0) + .5) / (pool['df'].get(t, 0) + .5))
    q = Counter(terms(qtext))
    selfs = sum(idf(t) * q[t] * (K1 + 1) / (q[t] + K1 * (1 - B + B * sum(q.values()) / avg)) for t in q) or 1.0
    bm = defaultdict(float)
    for t in q:
        for i, f in pool['post'].get(t, ()):
            bm[i] += idf(t) * f * (K1 + 1) / (f + K1 * (1 - B + B * pool['len'][i] / avg))
    out = []
    for i in pool['recs']:
        if not allow(i):
            continue
        b = min(1.0, bm.get(i, 0.0) / selfs)
        c = max(0.0, sum(map(float.__mul__, qv, vecs[i]))) if qv is not None and i in vecs else 0.0   # no vector yet: bm25 alone
        out.append(((b + c) / 2, b, c, i))
    return sorted(out, reverse=True)
