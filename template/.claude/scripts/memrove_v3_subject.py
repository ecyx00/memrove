"""Subject layer over sessions (subject graph, slice 1). Design: personal-intelligence docs/design/2026-11-22-memrove-subject-graph.md.

state/chatlog/subjects.db   s (one row per session), w (owner-turn windows of about 300 words), v (EmbeddingGemma vector per window text hash), df (word -> windows)
state/chatlog/subject-tree/ <version>.json = agglomerative tree (cosine, average link) over the windows + `current` (pointer, swapped atomically)

`keys`   old chat-log lines get the session key they lack (codex, antigravity: from `k`; claude: the transcript that holds the record's uuid).
`build`  windows -> vectors through modeld (batched) -> tree (memrove_cluster.py, run under a python with numpy + scipy, config `tree_python`; this module stays stdlib).
`full`   query time, stdlib only: session evidence from words (session BM25) and meaning (window cosines), fused by rank; strong sessions listed (40 lines), weak ones counted.
         No stored subject ids. The tree is built but no longer read at query time (round 3: the cut did not carry evidence the dense route lacked)."""
import array
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import memrove_v3_chatlog as chatlog

WIN_WORDS = 300      # a window closes at this many words ...
TURN_WORDS = 150     # ... and one turn adds at most this many (a pasted log is one voice, not ten windows)
WIN_CHARS = 2000     # EG2 reads 512 tokens
TURN_MIN = 5         # owner turns shorter than this carry no idea
BATCH = 16
FLOOR = 0.05         # a query word has mass in a session when this share of its messages hold it
RRF_K = 60           # reciprocal rank fusion of the word and the dense ranking, the usual constant, untuned
NEAR = 0.70          # a window is near the query at this cosine (EG2, query vs document prefix)
COMMON = 0.25        # a query word in more than this share of sessions is a common word: it ranks, it never makes a session strong
PREFIX_MIN = 8       # only a word this long also matches as a stem (cs.STEM letters) ...
PREFIX_RARE = 0.05   # ... and only when the stem is in at most this share of sessions
K1, B = 1.2, 0.75    # session BM25
LINES = 40           # `memrove subject` lists at most this many sessions
PHRASE = 80          # characters of the best window shown per session
WORDS = re.compile(r"[^\W\d_]{4,}")


def _dir(state):
    return chatlog.root(state)


def _subjects_db(state):
    db = sqlite3.connect(_dir(state) / "subjects.db", timeout=30)
    db.executescript("CREATE TABLE IF NOT EXISTS s(session TEXT PRIMARY KEY, src, d0, d1, n INTEGER, first, first_id);"
                     "CREATE TABLE IF NOT EXISTS w(id INTEGER PRIMARY KEY, session, idx INTEGER, h, text);"
                     "CREATE TABLE IF NOT EXISTS v(h TEXT, model TEXT, v BLOB, PRIMARY KEY(h, model)) WITHOUT ROWID;"
                     "CREATE TABLE IF NOT EXISTS df(term TEXT PRIMARY KEY, n INTEGER) WITHOUT ROWID;")
    return db


# ---- session keys for the old chat-log lines -----------------------------------------------------------------------

def keys(state, home=None, dry_run=False):
    """Writes `sid` into chat-log lines that have none. Codex (x:<session>:<offset>) and Antigravity (a:<session>:<step>) carry it in `k`;
    a Claude line's `k` is a record uuid, found in the transcripts under ~/.claude/projects. A uuid in several transcripts (a resumed session
    copies earlier records) belongs to the session where it first appears in time: the earliest record timestamp, then the transcript
    that was written to least recently (the one the other resumed from). A Claude line that already has another sid for such a uuid is re-keyed.
    A keyless line changes by appending one field; the rest of a line stays byte for byte.
    -> {"keyed": {src: n}, "keyless": {reason: n}, "ambiguous": uuids in more than one transcript, "rekeyed": lines whose sid changed}"""
    home = Path(home) if home else Path.home()
    out = {"keyed": {}, "keyless": {}, "ambiguous": 0, "rekeyed": 0}
    with chatlog.lock(state, wait=True):
        files = sorted((chatlog.root(state) / "main").glob("*.jsonl"))
        text, todo, had = {}, [], []   # file -> lines; (file, line index, record) of keyless lines; of Claude lines that have a sid
        for f in files:
            text[f] = f.read_text(encoding="utf-8").split("\n")
            for n, line in enumerate(text[f]):
                try:
                    r = json.loads(line) if line else None
                except ValueError:
                    r = None
                if r and not r.get("sid"):
                    todo.append((f, n, r))
                elif r and r.get("src") == "claude" and r.get("k", "").startswith("c:"):
                    had.append((f, n, r))
        uuid_of = lambda r: r["k"].split("#")[0][2:]
        need = {uuid_of(r) for _, _, r in todo + had if r.get("src") == "claude" and r.get("k", "").startswith("c:")}
        found = {}   # uuid -> {session: (record timestamp, transcript mtime)}
        if need:
            uid = re.compile(rb'"(?:uuid|delivery_id)":\s*"([^"]+)"')
            for p in sorted(home.glob(".claude/projects/*/*.jsonl")):
                with open(p, "rb") as fh:
                    for line in fh:
                        for u in uid.findall(line):
                            u = u.decode("ascii", "ignore")
                            if u in need and p.stem[-36:] not in found.get(u, {}):
                                try:
                                    ts = json.loads(line).get("timestamp") or ""
                                except ValueError:
                                    ts = ""
                                found.setdefault(u, {})[p.stem[-36:]] = (ts, p.stat().st_mtime)
        pick = lambda u: min(found[u].items(), key=lambda kv: (kv[1], kv[0]))[0]
        out["ambiguous"] = sum(len(v) > 1 for v in found.values())
        edits = {}   # file -> {line index: (old sid or None, new sid)}
        for f, n, r in todo:
            k, src = r.get("k", ""), r.get("src")
            sid = None
            if src in ("codex", "antigravity") and k.count(":") >= 2:
                sid = k.split(":")[1]
            elif src == "claude" and k.startswith("c:") and uuid_of(r) in found:
                sid = pick(uuid_of(r))
            if sid:
                edits.setdefault(f, {})[n] = (None, sid)
                out["keyed"][src] = out["keyed"].get(src, 0) + 1
            else:
                why = f"{src}: " + ("no k" if not k else "uuid in no transcript (deleted or never captured)" if src == "claude" else "k has no session part")
                out["keyless"][why] = out["keyless"].get(why, 0) + 1
        for f, n, r in had:
            u = uuid_of(r)
            if len(found.get(u, ())) > 1 and pick(u) != r["sid"]:
                edits.setdefault(f, {})[n] = (r["sid"], pick(u))
                out["rekeyed"] += 1
        new = {}
        for f, e in edits.items():   # all lines are checked before the first file is written
            lines = list(text[f])
            for n, (old, sid) in e.items():
                if old is None:
                    assert lines[n].endswith("}")
                    lines[n] = lines[n][:-1] + ', "sid": ' + json.dumps(sid) + "}"
                else:
                    assert f'"sid": {json.dumps(old)}' in lines[n]
                    lines[n] = lines[n].replace(f'"sid": {json.dumps(old)}', f'"sid": {json.dumps(sid)}', 1)
            new[f] = lines
        if not dry_run:
            for f, lines in new.items():
                tmp = f.with_name(f.name + ".tmp")
                with open(tmp, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(lines))
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, f)
            if edits:   # search.db keeps the session column: rebuild it from the log on the next search
                import memrove_v3_chatsearch as cs
                db = cs._db(state)
                db.execute("DELETE FROM m")
                db.execute("DELETE FROM fts")
                db.commit()
                db.close()
    return out


def scrub(state, chat=(), imports=()):
    """Hard forget (chatlog.hide): a window is cut from many messages and carries their text, so every session that held a hidden message leaves subjects.db
    (rows s and w, then the vectors no window uses). The next `sync` re-adds the session without the hidden messages. The subject tree holds session names and
    window ids only, no text, and is not read at query time. -> sessions removed"""
    if not (_dir(state) / "subjects.db").exists():
        return 0
    chat, keys = {int(i) for i in chat}, set()
    for f in chatlog._files(_dir(state)) if chat else ():
        keys |= {f"{r['src']}:{r['sid']}" for r in chatlog._read_all(f, chat) if r["i"] in chat and r.get("sid")}   # _read_all: hidden ids are not filtered
    if imports and (_dir(state) / "imports.db").exists():
        db = sqlite3.connect(f"file:{_dir(state) / 'imports.db'}?mode=ro", uri=True, timeout=30)
        try:
            keys |= {f"{src}:{ses}" for i in imports for src, ses in db.execute("SELECT src, session FROM x WHERE id = ?", (i,))}
        finally:
            db.close()
    db = _subjects_db(state)
    try:
        for k in keys:
            db.execute("DELETE FROM s WHERE session = ?", (k,))
            db.execute("DELETE FROM w WHERE session = ?", (k,))
        db.execute("DELETE FROM v WHERE h NOT IN (SELECT h FROM w)")
        db.commit()
    finally:
        db.close()
    return len(keys)


# ---- windows ---------------------------------------------------------------------------------------------------------

def _sessions(state):
    """-> {"src:session": {src, msgs: [(id, date, kind, text)]}} over the chat log and imports.db, hidden messages left out."""
    import memrove_v3_chatsearch as cs   # cs imports this module only inside functions
    out = {}
    hid = chatlog.hidden(state, "chat")
    for r in chatlog.messages(state):
        if r.get("sid") and r["i"] not in hid:
            out.setdefault(f"{r['src']}:{r['sid']}", {"src": r["src"], "msgs": []})["msgs"].append((r["i"], r.get("date", ""), r["kind"], r["text"]))
    path = _dir(state) / "imports.db"
    if path.exists():
        hid = chatlog.hidden(state, "imports")
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
        try:
            for i, src, ses, date, kind, text in db.execute("SELECT id, src, session, date, kind, text FROM x ORDER BY src, session, date, rowid"):
                if i not in hid:
                    out.setdefault(f"{src}:{ses}", {"src": src, "msgs": []})["msgs"].append((i, date, kind, text))
        finally:
            db.close()
    return out


def turns(msgs):
    """The texts a session's windows are cut from: owner turns of TURN_MIN words or more; with none, the first assistant answer."""
    from memrove_v3_embed import clean_message
    mine = [clean_message(t) for _, _, k, t in msgs if k == "user"]
    mine = [t for t in mine if len(t.split()) >= TURN_MIN]
    if not mine:
        mine = [clean_message(t) for _, _, k, t in msgs if k != "user"][:1]
    return [" ".join(t.split()[:TURN_WORDS]) for t in mine if t]


def windows(texts):
    out, cur, n = [], [], 0
    for t in texts:
        cur.append(t)
        n += len(t.split())
        if n >= WIN_WORDS or sum(map(len, cur)) >= WIN_CHARS:
            out.append(" ".join(cur))
            cur, n = [], 0
    return out + ([" ".join(cur)] if cur else [])


def _rss(pid):
    r = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(r.stdout.strip() or 0) / 1024


def build(state, embedder=None, log=print, tree=True, ses=None, vectors=True):
    """Windows of every session -> vectors of the windows the cache lacks -> tree. -> stats. vectors=False writes the rows of s and w only (the next build embeds)."""
    import hashlib
    import memrove_v3_embed as embed
    em = embedder or embed.DaemonEmbedder(timeout=60)   # a last batch of 1-3 windows would get the default 0.4 s query timeout
    stats = {}
    db = _subjects_db(state)
    ses = _sessions(state) if ses is None else ses
    rows, srows = [], []
    for key, s in ses.items():
        m = s["msgs"]
        own = [x for x in m if x[2] == "user"]
        srows.append((key, s["src"], m[0][1], m[-1][1], len(m), " ".join((own or m)[0][3].split())[:160], (own or m)[0][0]))
        rows += [(key, i, hashlib.sha256((w).encode()).hexdigest()[:24], w) for i, w in enumerate(windows(turns(m)))]
    db.execute("DELETE FROM s")
    db.execute("DELETE FROM w")
    db.executemany("INSERT INTO s VALUES (?,?,?,?,?,?,?)", srows)
    db.executemany("INSERT INTO w(session, idx, h, text) VALUES (?,?,?,?)", rows)
    df = {}
    for *_, w in rows:
        for t in set(WORDS.findall(w.lower())):
            df[t] = df.get(t, 0) + 1
    db.execute("DELETE FROM df")
    db.executemany("INSERT INTO df VALUES (?,?)", [(t, n) for t, n in df.items() if n >= 3])
    db.commit()
    have = {h for (h,) in db.execute("SELECT h FROM v WHERE model = ?", (em.name,))}
    todo = list({h: w for _, _, h, w in rows if h not in have}.items())
    stats.update(sessions=len(srows), windows=len(rows), to_embed=len(todo))
    todo = todo if vectors else []
    t0, peak, pid = time.monotonic(), 0.0, None
    if todo and not embedder and not embed.ensure_daemon():
        raise OSError("modeld does not answer")
    for i in range(0, len(todo), BATCH):
        part = todo[i:i + BATCH]
        for (h, _), vec in zip(part, em.embed([w for _, w in part])):
            db.execute("INSERT OR REPLACE INTO v VALUES (?,?,?)", (h, em.name, vec.tobytes()))
        db.commit()
        if not embedder and (i // BATCH) % 10 == 0:
            ping = embed.daemon_call({"op": "ping"}, 5) or {}
            pid = ping.get("pid", pid)
            peak = max(peak, _rss(pid) if pid else 0)
            stats["mlx_peak_mb"] = max(stats.get("mlx_peak_mb", 0), (ping.get("mlx_mb") or {}).get("peak", 0))
            log(f"embedded {i + len(part)}/{len(todo)}  modeld rss {peak:.0f} MB  {time.monotonic() - t0:.0f}s")
    stats.update(embed_s=round(time.monotonic() - t0, 1), modeld_rss_peak_mb=round(peak), model=em.name)
    db.close()
    if tree:
        py = _tree_python(state)
        r = subprocess.run([py, str(Path(__file__).resolve().with_name("memrove_cluster.py")), str(state), em.name], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("cluster failed: " + r.stderr[-400:])
        stats["tree"] = json.loads(r.stdout)
    return stats


def sync(state, embedder=None):
    """New or changed sessions reach subjects.db without a flag (the `subcard` job calls this): the rows of s and w come from the chat log, no model; the vectors
    only through `embedder` or a modeld that already answers (never started here), else the windows wait without vectors and the next sync embeds them.
    The tree is not rebuilt (it is not read at query time). -> {"synced": False} when nothing differs, else build's stats."""
    import memrove_v3_embed as embed
    ses = _sessions(state)
    db = _subjects_db(state)
    try:
        have = dict(db.execute("SELECT session, n FROM s"))
        bare = db.execute("SELECT count(*) FROM w WHERE h NOT IN (SELECT h FROM v)").fetchone()[0]
    finally:
        db.close()
    em = embedder or (embed.DaemonEmbedder(timeout=60) if embed.daemon_call({"op": "ping"}, 2) else None)
    if have == {k: len(s["msgs"]) for k, s in ses.items()} and not (bare and em):
        return {"synced": False}
    return {"synced": True, **build(state, em, log=lambda *_: None, tree=False, ses=ses, vectors=em is not None)}


def unseen(state):
    """Sessions the chat index or the imports hold that subjects.db does not: `memrove subject` cannot rank them (a word hit in them is dropped), so it reports the count."""
    out = set()
    for name, q in (("search.db", "SELECT DISTINCT src, session FROM m WHERE session IS NOT NULL"),
                    ("imports.db", "SELECT DISTINCT src, session FROM x WHERE id NOT IN (SELECT value FROM json_each(?))")):
        path = _dir(state) / name
        if path.exists():
            db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
            try:
                out |= {f"{a}:{b}" for a, b in db.execute(q, (json.dumps(sorted(chatlog.hidden(state, "imports"))),) if name == "imports.db" else ())}
            finally:
                db.close()
    db = _subjects_db(state)
    try:
        return len(out - {k for (k,) in db.execute("SELECT session FROM s")})
    finally:
        db.close()


def unseen_line(state):
    n = unseen(state)
    return [f"+ {n} sessions are not in subjects.db yet, so they cannot be listed (the daily subcard job adds them; now: memrove subject --build)"] if n else []


def _tree_python(state):
    import shutil
    cands = []
    try:
        cands.append(json.loads((Path(state) / "recall-config.json").read_text()).get("tree_python"))
    except (OSError, ValueError):
        pass
    cands += [sys.executable, shutil.which("python3"), "/opt/anaconda3/bin/python3", "/usr/bin/python3"]   # shortcut: known macOS places; upgrade: a pinned venv
    for p in filter(None, cands):
        if subprocess.run([p, "-c", "import numpy, scipy"], capture_output=True).returncode == 0:
            return p
    raise RuntimeError("no python with numpy and scipy: set `tree_python` in recall-config.json")


# ---- query time (stdlib only) -----------------------------------------------------------------------------------------
# Evidence per session, not per message: words (BM25 over the sessions, a session = its messages) and meaning (cosine of its windows to the query).
# Arms: `words` and `dense` rank by one kind; `new` fuses both by reciprocal rank and lists the strong tier only.

def _matching(state, expr):
    """-> {session key: matching messages} over the whole of search.db and imports.db (the full match set, no candidate cap; keyless lines left out)."""
    import memrove_v3_chatsearch as cs
    out = {}
    for dbp, fts, tab in ((_dir(state) / "search.db", "fts", "m"), (_dir(state) / "imports.db", "xfts", "x")):
        if not dbp.exists():
            continue
        db = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True, timeout=cs.BUSY)
        try:
            for src, ses, c in db.execute(f"SELECT {tab}.src, {tab}.session, count(*) FROM {fts} JOIN {tab} ON {tab}.rowid = {fts}.rowid WHERE {fts} MATCH ? AND {tab}.session IS NOT NULL GROUP BY {tab}.src, {tab}.session", (expr,)):
                out[f"{src}:{ses}"] = out.get(f"{src}:{ses}", 0) + c
        finally:
            db.close()
    return out


def word_scores(state, query):
    """-> ({session: BM25}, {strong sessions}). Terms: each query word, each adjacent pair as a phrase, a stem of a long word when the stem is rare.
    A term counts messages per session (tf), sessions are the documents (length = messages), idf from the sessions holding it.
    Strong = a term that is not common (COMMON) holds at least FLOOR of the session's messages."""
    import memrove_v3_chatsearch as cs
    cs.sync(state)   # the index lags the log: a search syncs it, so `subject` has to as well
    seq = cs.WORD.findall(cs.fold(query))
    words = list(dict.fromkeys(seq))
    db = _subjects_db(state)
    try:
        n = dict(db.execute("SELECT session, n FROM s"))
    finally:
        db.close()
    if not (words and n):
        return {}, set()
    N, avg = len(n), sum(n.values()) / len(n)
    todo = [(_matching(state, f'"{t}"'), 1.0) for t in dict.fromkeys(words + [f"{a} {b}" for a, b in zip(seq, seq[1:])])]
    for w in words:
        if len(w) >= PREFIX_MIN:
            pre = _matching(state, f'"{w[:cs.STEM]}"*')
            if len(pre) <= PREFIX_RARE * N:
                exact = _matching(state, f'"{w}"')
                todo.append(({k: c - exact.get(k, 0) for k, c in pre.items() if c > exact.get(k, 0)}, cs.PREFIX))
    score, strong = {}, set()
    for hit, weight in todo:
        hit = {k: c for k, c in hit.items() if k in n}
        idf = math.log(1 + (N - len(hit) + 0.5) / (len(hit) + 0.5))
        for k, c in hit.items():
            score[k] = score.get(k, 0) + weight * idf * c * (K1 + 1) / (c + K1 * (1 - B + B * n[k] / avg))
            if len(hit) <= COMMON * N and c >= FLOOR * n[k]:
                strong.add(k)
    return score, strong


def dense(state, query, embedder=None):
    """-> {session: [(cosine, window id)] best first}; {} when no vectors or no embedder answers (fail open: the word route still lists)."""
    import memrove_v3_embed as embed
    em = embedder or embed.DaemonEmbedder(timeout=5)
    try:
        try:
            q = em.embed_query([query])[0]
        except OSError:
            if embedder or not embed.ensure_daemon():
                return {}
            q = em.embed_query([query])[0]
    except (OSError, KeyError, ValueError):
        return {}
    db = _subjects_db(state)
    try:
        out = {}
        for ses, wid, v in db.execute("SELECT w.session, w.id, v.v FROM w JOIN v ON v.h = w.h AND v.model = ?", (em.name,)):
            out.setdefault(ses, []).append((embed.cosine(q, array.array("f", v)), wid))
        return {k: sorted(v, reverse=True) for k, v in out.items()}
    finally:
        db.close()


def evidence(state, query, embedder=None):
    """-> (BM25 per session, strong by words, dense per session): everything an arm ranks from."""
    return (*word_scores(state, query), dense(state, query, embedder))


def rrf(ev):
    """-> {session: reciprocal-rank-fusion score} of the word order and the dense order."""
    score, _, near = ev
    rr = {}
    for ranked in (sorted(score, key=lambda k: (-score[k], k)), sorted(near, key=lambda k: (-near[k][0][0], k))):
        for i, k in enumerate(ranked):
            rr[k] = rr.get(k, 0) + 1 / (RRF_K + i + 1)
    return rr


def candidates(ev):
    """The round-3 recall source: sessions with some evidence (a word hit, or a window near the query)."""
    return set(ev[0]) | {k for k, v in ev[2].items() if v[0][0] >= NEAR}


def arm(ev, name="new", top=LINES):
    """The `top` sessions of one arm, best first, and the weak sessions of the evidence (some evidence, not strong) as a count.
    -> (sessions, weak). `words`: BM25 only. `dense`: best window's cosine only. `new`: both fused by RRF, strong tier only."""
    score, strong, near = ev
    byw = sorted(score, key=lambda k: (-score[k], k))
    byd = sorted(near, key=lambda k: (-near[k][0][0], k))
    if name == "words":
        return byw[:top], 0
    if name == "dense":
        return byd[:top], 0
    rr = rrf(ev)
    close = {k for k, v in near.items() if v[0][0] >= NEAR}
    strong = strong | {k for k, v in near.items() if len(v) > 1 and v[1][0] >= NEAR}   # 2+ near windows
    ranked = sorted((k for k in rr if k in strong), key=lambda k: (-rr[k], k))
    return ranked[:top], len((set(score) | close) - strong)


def best_window(state, session, query, near=()):
    """The window of a session that best matches the query: one that holds a query word (the closest of those), else the closest. -> text"""
    import memrove_v3_chatsearch as cs
    cos = {wid: c for c, wid in near}
    words = [w[:cs.STEM] for w in cs.WORD.findall(cs.fold(query))]
    db = _subjects_db(state)
    try:
        rows = db.execute("SELECT id, text FROM w WHERE session = ? ORDER BY idx", (session,)).fetchall()
        if not rows:
            return (db.execute("SELECT first FROM s WHERE session = ?", (session,)).fetchone() or ("",))[0]
    finally:
        db.close()
    hits = lambda t: sum(w in cs.fold(t) for w in words)
    return max(rows, key=lambda r: (hits(r[1]) > 0, cos.get(r[0], 0), hits(r[1])))[1]


def _info(state, keys_):
    db = _subjects_db(state)
    try:
        return {k: db.execute("SELECT src, d0, d1, first, first_id, n FROM s WHERE session = ?", (k,)).fetchone() for k in keys_}
    finally:
        db.close()


def full(state, query, embedder=None, top=LINES):
    """`memrove subject`: the strong sessions of the query, best first, one line each `src:session8|day|phrase of the best window`, then one count line
    for the weak ones. -> (lines, sessions named)"""
    import memrove_v3_chatsearch as cs
    ev = evidence(state, query, embedder)
    got, weak = arm(ev, "new", top)
    tail = unseen_line(state)
    if not got and not weak:
        return tail, set()
    info = _info(state, got)
    got = [k for k in got if info[k]]
    lines = [f"subject: {len(got)} sessions with the query's words or windows close to it, best first" + ("" if ev[2] else "; by meaning off: modeld down")]
    for k in got:
        phrase = cs.snippet(best_window(state, k, query, ev[2].get(k, ())), query, PHRASE)
        lines.append(f"{k[:k.index(':') + 9]}|{info[k][1][:10]}|{phrase}")
    if weak:
        lines.append(f"+ {weak} weaker sessions not listed (one window close to the query, or only common words)")
    return lines + tail, set(got)
