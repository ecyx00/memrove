#!/usr/bin/env python3
"""Task-specific memory for a subagent: records and owner messages that match the agent's brief, ranked by relevance only (never age).

Entry point for the SubagentStart hook (memrove_v3_jit) and for evals: `echo "<brief>" | python3 memrove_v3_subrecall.py --state STATE [--project P] [--json]`
or `recall(state, brief, project)` / `block(state, brief, project)`. Stdlib only; read-only on the store except the brief stash.
"""
import fcntl
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memrove_v3_chatsearch as cs
from memrove_v3_embed import agent_order, is_probe   # the dense lane drops probes at vector build; idea-card hits and the bm25 fallback do not pass through it, so every message is checked here
from memrove_v3_frame import OVERHEAD
from memrove_v3_recall import STOP

MAX_ITEMS, QUOTAS, LINE, BUDGET_CHARS = 6, (3, 2, 1), 330, 2400   # ~600 tokens at 4 chars/token
QUERY_WORDS, MIN_HITS = 24, 3
MIN_COS = 0.6   # dense noise floor: dev-set hits scored 0.65-0.74 and the top misses 0.70-0.76, so cosine cannot separate them; it only drops junk
NEG = re.compile(r"\b(?:not|never|no|don'?t|doesn'?t|instead|rather than|stop|without|avoid|rejected|wrong)\b|\bdeğil\b|\byok\b", re.I)
HEAD = "Memory for this task (owner's words first; id, date; `memrove show <id>` opens one):\n"
STASH_TTL = 600
PROMPT_CAP = 6000   # the stash keeps this much of a brief
MAX_MSG = 1000   # shortcut: the owner's chat messages are short; longer "user" messages are pasted briefs or logs. Upgrade when the chat index tags the author.
DELEGATION = re.compile(r"\s*(?:spawn|launch|execute only|use the agent tool|do these \d|you are (?:the|an?) )", re.I)


def query_of(brief):
    words = re.findall(r"\w+", cs.fold(brief))
    freq = {}
    for w in words:
        if len(w) >= 4 and w not in STOP and not w.isdigit():
            freq[w] = freq.get(w, 0) + 1
    return " ".join(sorted(freq, key=lambda w: (-freq[w], -len(w)))[:QUERY_WORDS])


def _stems(text):
    return {w[:5] for w in re.findall(r"\w+", cs.fold(text)) if len(w) >= 4 and w not in STOP}


def _meta(state, ids):
    """{record id: (project, origin_type, scope)} for the candidate records."""
    out = {}
    if not ids:
        return out
    db = sqlite3.connect(f"file:{Path(state) / 'memory.sqlite3'}?mode=ro", uri=True, timeout=2)
    try:
        for rid, p, o, s in db.execute(f"SELECT id, json_extract(payload,'$.project'), json_extract(payload,'$.origin_type'), json_extract(payload,'$.scope') "
                                       f"FROM records WHERE id IN ({','.join('?' * len(ids))})", list(ids)):
            out[rid] = (p, o, s)
    finally:
        db.close()
    return out


def _messages(state, query, top=40):
    """-> [(bm25, (id, date, 'user', text))] from the chat search index and the imported chats, opened read-only without syncing: a hook must not wait on another session's index write."""
    import memrove_v3_imports as imports   # imported chats (x-...): the same reader chatsearch merges, hard-forgotten ids skipped there
    q = cs.terms(query)
    if q is None:
        return []
    both = _chat_messages(state, q, top) + imports.scored(state, q, None, None, top, top, cs.PREFIX, kind="user", busy=1)
    return sorted(both, key=lambda p: p[0])[:top]


def _chat_messages(state, q, top):
    path = cs.chatlog.root(state) / "search.db"
    if not path.exists():
        return []
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1)
    try:
        score = {}
        for expr, weight in ((q[0], 1.0), (q[1], cs.PREFIX)):
            for i, b in db.execute("SELECT m.id, bm25(fts) FROM fts JOIN m ON m.id = fts.rowid WHERE fts MATCH ? AND m.kind = 'user' ORDER BY bm25(fts) LIMIT ?", (expr, top)):
                score[i] = score.get(i, 0.0) + weight * b
        keep = sorted(score, key=score.get)[:top]
        rows = {r[0]: r for r in db.execute(f"SELECT id, date, kind, text FROM m WHERE id IN ({','.join('?' * len(keep))})", keep)}
        return [(score[i], rows[i]) for i in keep if i in rows]
    finally:
        db.close()


def _dense(state, brief, top=40):
    """-> [(-cosine, (id, date, kind, text))]: owner messages ("msg:<id>") and live records by EmbeddingGemma cosine to the brief, best first. The vectors are built at sync time
    (embed.refresh), so an English brief reaches Turkish messages by meaning. Raises OSError when the model daemon does not answer: the caller falls back to bm25."""
    import memrove_v3_embed as emb
    qv = emb.DaemonEmbedder(timeout=1.0).embed_query([emb.clip_query(brief, 1500)])[0]
    vecs = emb.VecStore(state, readonly=True).load(emb.DaemonEmbedder.name)
    if not any(k.startswith("msg:") for k in vecs):
        raise OSError("no message vectors yet")
    live = {rid: (r, day) for rid, r, day in cs._live(state)}
    sims = sorted(((sum(map(float.__mul__, qv, v)), k) for k, v in vecs.items() if k.startswith("msg:") or k in live), reverse=True)[:top]
    import memrove_v3_imports as imports
    mid = lambda k: k[4:] if k[4:].startswith(imports.OPEN) else int(k[4:])   # "msg:x-<hash>" is an imported chat, "msg:<n>" a chat-log line
    msg = [mid(k) for _, k in sims if k.startswith("msg:")]
    fused = {}   # idea cards (English card per owner message): reciprocal-rank fusion with the message cosine, when that module and its store exist
    try:
        import memrove_v3_ideacards as ic
        cards = [int(i) for i, _ in ic.search_cards(state, brief, 40)]
        order = list(msg)
        for lst in (order, cards):
            for r, i in enumerate(lst):
                fused[i] = fused.get(i, 0.0) + 1 / (60 + r + 1)
        msg = list(dict.fromkeys(msg + cards))   # ints and "x-..." ids mix: no sorted()
    except Exception:
        fused = {}
    db = sqlite3.connect(f"file:{cs.chatlog.root(state) / 'search.db'}?mode=ro", uri=True, timeout=1)
    try:
        own = [i for i in msg if isinstance(i, int)]
        rows = {r[0]: r for r in db.execute(f"SELECT id, date, kind, text FROM m WHERE id IN ({','.join('?' * len(own))})", own)}
    finally:
        db.close()
    rows.update({r[0]: r for r in imports.rows(state, [i for i in msg if isinstance(i, str)], kind="user", busy=1)})   # a forgotten import is absent here, so its vector surfaces nothing
    out = []
    for c, k in sims:
        if k.startswith("msg:") and mid(k) in rows:
            if c >= MIN_COS:
                out.append((-fused.get(mid(k), c), rows[mid(k)]))
        elif k in live and c >= MIN_COS:
            r, day = live[k]
            out.append((-c, (f"rec:{k}", day, r.get("kind"), " ".join(str(r.get(f) or "") for f in ("title", "text", "approach")))))
    for i in set(fused) - {mid(k) for _, k in sims if k.startswith("msg:")}:   # card-only hits: no dense score, valid by the card match
        if i in rows:
            out.append((-fused[i], rows[i]))
    return sorted(out, key=lambda x: x[0])


def candidates(state, brief, project=None):
    """-> [dict(id, date, kind, text, user, score)] best first (lower score is better); records of other projects dropped (owner messages carry no project).
    Meaning-level (dense) when the model daemon answers; else the old bm25 over words, which needs a shared vocabulary."""
    try:
        scored, dense = _dense(state, brief), True
    except Exception:
        q = query_of(brief)
        if not q:
            return []
        scored, dense = [(cs.REC_WEIGHT * sc, row) for sc, row in cs.records(state, q, 30)] + _messages(state, q), False
    q = query_of(brief)
    want = _stems(q)
    need = min(MIN_HITS, max(1, len(want) // 2))
    meta = _meta(state, [row[0][4:] for _, row in scored if str(row[0]).startswith("rec:")])
    out = []
    for sc, (rid, day, kind, text) in scored:
        isrec = str(rid).startswith("rec:")
        if isrec:
            proj, origin, scope = meta.get(rid[4:], (None, None, None))
            if proj not in (None, "", "unknown", project) and scope != "global":
                continue
        elif text.lstrip().startswith("<") or "[Subagent hand-back]" in text[:300] or len(text) > MAX_MSG or DELEGATION.match(text) or is_probe(text) or agent_order(text):
            continue   # hand-backs, notifications, pasted logs/briefs, agent-written orders and harness probes arrive as "user" messages but are not the owner's words
        else:
            origin = "user_explicit"
        if not dense and len(want & _stems(text)) < need:
            continue
        out.append({"id": rid if isrec else f"msg:{rid}", "date": str(day or "")[:10], "kind": kind if isrec else "message", "text": " ".join(str(text).split()),
                    "user": origin == "user_explicit", "score": sc})
    return sorted(out, key=lambda c: c["score"])


def _group(c):
    return 0 if c["user"] else 1 if c["kind"] in ("decision", "rejected") else 2


def pick(cands):
    """Quota by group (owner words 3, decisions 2, lessons/notes 1), then the best leftovers up to MAX_ITEMS; shown owner-first, then decisions, then lessons."""
    chosen, seen = [], set()
    for g, quota in enumerate(QUOTAS):
        for c in [c for c in cands if _group(c) == g][:quota]:
            chosen.append(c)
            seen.add(c["id"])
    chosen += [c for c in cands if c["id"] not in seen][:MAX_ITEMS - len(chosen)]
    return sorted(chosen, key=lambda c: (_group(c), c["score"]))


def _conflicts(items):
    """{id: [other id date, ...]}: two picked items on one topic (>=35% shared content stems) where one negates and the other does not. Both stay, dated."""
    out = {}
    st = [_stems(c["text"]) for c in items]
    for i, a in enumerate(items):
        for j in range(i + 1, len(items)):
            b = items[j]
            both = st[i] & st[j]
            if both and len(both) / min(len(st[i]), len(st[j])) >= 0.35 and bool(NEG.search(a["text"])) != bool(NEG.search(b["text"])) and a["date"] != b["date"]:
                out.setdefault(a["id"], []).append(f"{b['id']} {b['date']}")
                out.setdefault(b["id"], []).append(f"{a['id']} {a['date']}")
    return out


def _line(c, q, conflict, newer=None, label=None):
    tag = label or {"message": "you said", "decision": "decision", "rejected": "rejected", "lesson": "lesson"}.get(c["kind"], c["kind"])   # an inference's label replaces the kind word, so a cut never drops it
    tag = f"you, {tag}" if c["user"] and c["kind"] != "message" else tag
    head = f"- [{c['id']} {c['date']} {tag}] "
    tail = (f" [conflicts with {'; '.join(conflict)}]" if conflict else "") + (f" [replaced by {newer}]" if newer else "")
    body = cs.redact(cs.snippet(c["text"], q, max(40, LINE - len(head) - len(tail))))
    return head + body + tail


def recall(state, brief, project=None):
    """-> the picked items (dicts), [] when nothing matches."""
    return pick(candidates(state, brief, project))


def from_picks(state, picks):
    """The Haiku selector's item ids ("m<id>", "rec:<id>") as item dicts in the selector's order, owner words first, then decisions, then lessons."""
    import memrove_v3_imports as imports
    msgs = [int(i[1:]) for i in picks if re.fullmatch(r"m\d+", i)]
    rows = {r[0]: r for r in imports.rows(state, [i[1:] for i in picks if re.fullmatch(r"mx-\w+", i)], kind="user", busy=1)}   # imported chats
    if msgs:
        db = sqlite3.connect(f"file:{cs.chatlog.root(state) / 'search.db'}?mode=ro", uri=True, timeout=1)
        try:
            rows.update({r[0]: r for r in db.execute(f"SELECT id, date, kind, text FROM m WHERE id IN ({','.join('?' * len(msgs))})", msgs)})
        finally:
            db.close()
    live = {f"rec:{rid}": (r, day) for rid, r, day in cs._live(state)}
    out = []
    for n, i in enumerate(picks):
        if i in live:
            r, day = live[i]
            out.append({"id": i, "date": str(day)[:10], "kind": r.get("kind"), "user": False, "score": n,
                        "text": " ".join(" ".join(str(r.get(f) or "") for f in ("title", "text", "approach")).split())})
        elif re.fullmatch(r"m(?:\d+|x-\w+)", i) and (i[1:] if i.startswith("mx-") else int(i[1:])) in rows:
            _, day, _, text = rows[i[1:] if i.startswith("mx-") else int(i[1:])]
            out.append({"id": f"msg:{i[1:]}", "date": str(day)[:10], "kind": "message", "text": " ".join(text.split()), "user": True, "score": n})
    return sorted(out, key=_group)[:MAX_ITEMS]


def block(state, brief, project=None, picks=None, ids=None):
    """The injected text ('' when nothing relevant), within BUDGET_CHARS. picks: the Haiku selector's ids; they replace the dense/bm25 result."""
    items = from_picks(state, picks) if picks else recall(state, brief, project)
    q = query_of(brief)
    import memrove_v3_neighbours as nb
    newer = nb.newer(state, [c["id"] for c in items if c["id"].startswith("rec:")]) if items else {}   # the edge `memrove search` tags with: the line stays, a model-written edge never hides a record
    from memrove_v3_revise import flags
    review = flags(state, [c["id"] for c in items if c["id"].startswith("rec:")])   # a record whose basis changed says so
    from memrove_v3_infer import arrange, labels
    items = arrange(state, items, lambda c: c["id"].removeprefix("rec:"))   # at most 2 inferences, a matching premise above its inference
    tags = labels(state, [c["id"] for c in items if c["id"].startswith("rec:")])
    while items:
        conf = _conflicts(items)
        text = HEAD + "\n".join(_line(c, q, conf.get(c["id"]), newer.get(c["id"]), tags.get(c["id"][4:])) + (f" [{review[c['id'][4:]]}]" if c["id"][4:] in review else "") for c in items)
        if len(text) <= BUDGET_CHARS - OVERHEAD:   # callers print it inside a data frame
            if ids is not None:  # the caller's exposure log
                ids.extend(c["id"] for c in items)
            return text
        items = items[:-1]
    return ""


# --- brief capture -------------------------------------------------------------------------------------------------

def _locked(path):
    """Exclusive lock for a read-modify-write of `path` (parallel Agent spawns in one message race on it)."""
    f = open(str(path) + ".lock", "a")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f   # closing the file releases the lock


def _rows(path):
    """The live rows of agent-briefs.jsonl: a bad or torn line (not JSON, no time) is dropped, so one of them never silences every later brief."""
    rows = []
    for l in path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []:
        try:
            r = json.loads(l)
            if isinstance(r, dict) and isinstance(r["prompt"], str) and time.time() - float(r["t"]) < STASH_TTL:
                rows.append(r)
        except (ValueError, KeyError, TypeError):
            pass
    return rows


def _write(path, rows):
    """Atomic: a reader (SubagentStart) never sees a half-written file."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, path)


def stash(state, payload):
    """PreToolUse(Agent): remember the brief for the SubagentStart that follows. Never raises."""
    try:
        ti = payload.get("tool_input") or {}
        text = ti.get("prompt")
        if not isinstance(text, str) or not text.strip():
            return
        path = Path(state) / "agent-briefs.jsonl"
        with _locked(path):
            keep = _rows(path)   # no cap: the TTL prunes, and an evicted row would hand its agent's start the one row left of a sibling
            keep.append({"t": time.time(), "session": payload.get("session_id"), "type": ti.get("subagent_type") or "general-purpose", "prompt": text[:PROMPT_CAP],
                         "id": payload.get("tool_use_id")})
            _write(path, keep)
        import memrove_v3_selector
        memrove_v3_selector.start(state, text, payload.get("project"))
    except Exception:
        pass


def _from_stash(state, payload, info=None):
    path = Path(state) / "agent-briefs.jsonl"
    with _locked(path):
        return _take(path, payload, info)


def _take(path, payload, info=None):
    rows = _rows(path)
    kind = str(payload.get("agent_type") or "").rsplit(":", 1)[-1]
    mine = [r for r in rows if r.get("session") == payload.get("session_id") and _kind(r.get("type")) == kind]   # _rows already dropped the old ones
    # SubagentStart names no tool_use_id, and the agent's own transcript (whose first row is the exact prompt) is created only after the hook
    # returns (docs/state/2026-12-13-ingest-fixes.md, N6b), so the call cannot be matched exactly. A call that failed or was denied never starts an agent: its
    # tool_use has an error tool_result in the parent transcript, so its row is dropped. The pick is served only when one row is left; with
    # several, none is served and the agent gets its recall at its first tool call (deferred_brief), matched by its own prompt.
    failed = _failed_calls(payload.get("transcript_path"), {r["id"] for r in mine if r.get("id")})
    live = [r for r in mine if r.get("id") not in failed]
    gone = {id(r) for r in mine if r.get("id") in failed} | ({id(live[0])} if len(live) == 1 else set())
    if gone:
        _write(path, [r for r in rows if id(r) not in gone])
    if info is not None and len(live) > 1:
        info["deferred"] = len(live)
    return live[0]["prompt"] if len(live) == 1 else ""


def _kind(agent_type):
    return str(agent_type or "").rsplit(":", 1)[-1]


# --- deferred recall: the agent's own first user row is the exact match, available at its first tool call ------------------

def defer(m, agent_type):
    """SubagentStart found several live briefs for this agent: no recall now, one marker file `m` (memrove_v3_jit._marker) holding the agent's type, so the first
    tool call delivers it. Old markers and claimed files (agents that never ran a tool, crashed claims) are swept. Raises OSError when the dir cannot be made."""
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(_kind(agent_type), encoding="utf-8")
    for old in m.parent.iterdir():
        try:
            if time.time() - old.stat().st_mtime > 86400:
                old.unlink()
        except FileNotFoundError:   # another start swept it first
            pass


def _first_user(path):
    """The first user message of a transcript file (str or text blocks); '' when none in its first rows."""
    for line in Path(path).read_text(encoding="utf-8").splitlines()[:5]:
        m = (json.loads(line).get("message") or {})
        c = m.get("content")
        if m.get("role") == "user" and c:
            return c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict))
    return ""


def _agent_transcript(payload):
    """<dir of the parent transcript>/<session_id>/subagents/agent-<agent_id>.jsonl; the payload's own path when it already is that file."""
    tp = Path(str(payload.get("transcript_path") or ""))
    if tp.name.startswith("agent-"):
        return tp
    return tp.parent / str(payload.get("session_id")) / "subagents" / f"agent-{payload.get('agent_id')}.jsonl"


def _is_prefix(row, prompt):
    """The stashed prompt (cut at 6000 chars) is what the agent's first row starts with; the harness appends a block after a newline."""
    head = row.rstrip()
    rest = prompt[len(head):]
    return bool(head) and prompt.startswith(head) and (len(row) >= PROMPT_CAP or rest.lstrip(" \t")[:1] in ("", "\n"))


def deferred_brief(state, payload, agent_type):
    """At the agent's first tool call: the brief of the agent that owns <payload.agent_id>, by exact match of its own first user row against the stash
    rows of its session and type `agent_type`; the row is consumed. None: the agent's transcript is not readable yet (retry on the next call). '': nothing matched, no guess."""
    try:
        prompt = _first_user(_agent_transcript(payload))
    except (OSError, ValueError):
        return None   # retryable: the file is not there yet (or half-written)
    if not prompt.strip():
        return None
    path = Path(state) / "agent-briefs.jsonl"
    with _locked(path):
        rows = _rows(path)
        hit = [r for r in rows if r.get("session") == payload.get("session_id") and _kind(r.get("type")) == agent_type and _is_prefix(r["prompt"], prompt)]
        if not hit:
            return ""
        best = max(hit, key=lambda r: len(r["prompt"]))   # a short brief that is the start of a longer one never takes the longer agent's row
        rows.remove(best)
        _write(path, rows)
        return best["prompt"]


def _failed_calls(transcript, ids):
    """Of the tool_use ids `ids`, those the parent transcript shows with an error tool_result (denied by a rule or a hook, or failed). Only the last
    2 MB is read, a recent call is there. No transcript (absent, unreadable): none, so the oldest-first rule alone decides."""
    if not ids or not transcript:
        return set()
    try:
        with open(transcript, "rb") as f:
            f.seek(0, 2)
            start = max(0, f.tell() - 2_000_000)
            f.seek(start)
            lines = f.read().decode("utf-8", errors="replace").splitlines()[1 if start else 0:]   # a line cut by the seek is dropped; from byte 0 line 1 is whole
    except OSError:
        return set()
    failed = set()
    for l in lines:
        if "tool_result" not in l or '"is_error"' not in l:
            continue
        try:
            content = (json.loads(l).get("message") or {}).get("content")
        except ValueError:
            continue
        for b in content if isinstance(content, list) else []:
            if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("is_error") is True and b.get("tool_use_id") in ids:
                failed.add(b["tool_use_id"])
    return failed


def _from_transcript(payload):
    p = payload.get("agent_transcript_path")
    return _first_user(p) if p and Path(p).exists() else ""


ABS_PATH = re.compile(r"(?<![\w.~/-])/[\w.@+-]+(?:/[\w.@+-]+)+")


def brief_project(state, brief, cwd=None):
    """The project the agent works in: the one most of the absolute paths in its brief fall in (first named wins a tie), else the cwd's. A delegating session often
    runs in another repo than the one it briefs."""
    from memrove_v3_project import project_name, resolve
    seen = {}
    for p in list(dict.fromkeys(ABS_PATH.findall(brief or "")))[:30]:
        name = resolve(p.rstrip("."), state)[0]
        if name:
            seen[name] = seen.get(name, 0) + 1
    return max(seen, key=seen.get) if seen else (project_name(cwd, state) if cwd else None)


def brief_of(state, payload, info=None):
    """The agent's brief: a prompt field, else the transcript's first user message, else the stash when exactly one live brief of its session and type is
    there. '' when none. `info` (a dict) gets deferred=N when N>1 are live: the caller defers the recall to the agent's first tool call."""
    if isinstance(payload.get("prompt"), str) and payload["prompt"].strip():
        return payload["prompt"]
    for get in (lambda: _from_transcript(payload), lambda: "" if _agent_transcript(payload).exists() else _from_stash(state, payload, info)):   # a fresh agent's own file appears only after this hook, so a file already there is a resumed agent: it never takes a stash row
        try:
            t = get()
            if t.strip():
                return t
        except Exception:
            pass
    return ""


def main():
    a = sys.argv[1:]
    arg = lambda k: a[a.index(k) + 1] if k in a[:-1] else None
    state, project, brief = arg("--state"), arg("--project"), sys.stdin.read()
    if "--json" in a:
        print(json.dumps(recall(state, brief, project), ensure_ascii=False, indent=1))
    else:
        print(block(state, brief, project))


if __name__ == "__main__":
    main()
