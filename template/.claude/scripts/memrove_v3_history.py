"""First-install history by code, no model: the install queues it (`install_v3` writes <state>/history-import.request), the hook worker runs it
(memrove_v3_chattree.spawn, inside the drain), and only the worker writes <state>/history-import.json.

Sources, each with its own status: chatlog (ingest of Claude Code, Codex and Antigravity transcripts into the chat log; the tree text is the
normal chat-memory worker's job afterwards), sessions:codex and sessions:antigravity (`import-sessions`, user quotes), quotes (owner-quote capture over past
Claude Code transcripts, quotes only: no tasks, no file notes). The marker is `done` only when every source returned complete; a source that is not
complete reruns on the next drain (quotes resumes after its cursor). A store that already holds chat log data gets the marker as done and imports nothing."""
import hashlib
import json
import time
from pathlib import Path

MARKER, REQUEST = "history-import.json", "history-import.request"
SOURCES = ("chatlog", "sessions:codex", "sessions:antigravity", "quotes")
QUOTES_BUDGET_S = 300   # one drain's share of the quote pass; the cursor carries the rest to the next drain


def load(state):
    try:
        m = json.loads((Path(state) / MARKER).read_text(encoding="utf-8"))
        return m if isinstance(m, dict) else None
    except (OSError, ValueError):
        return None


def _save(state, marker):
    import memrove_v3_chatlog as chatlog
    chatlog.write_json(Path(state) / MARKER, marker)   # tmp + fsync + rename


def request(state, force=False):
    """The installer's side: ask the worker for the import. No request once the marker says done. force: import even where the chat log already holds data."""
    m = load(state)
    if not (m and m.get("done")):
        p = Path(state) / REQUEST
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"at": time.time(), "force": force}), encoding="utf-8")


def reset(state):
    """Run the import again (`install_v3 --reimport-history`): the marker goes, a forced request replaces it. The sources' own cursors and ids keep a rerun from doubling anything."""
    (Path(state) / MARKER).unlink(missing_ok=True)
    request(state, force=True)


def _forced(state):
    try:
        return bool(json.loads((Path(state) / REQUEST).read_text(encoding="utf-8")).get("force"))
    except (OSError, ValueError, AttributeError):
        return False


def _chatlog(vault, state, home, prev):
    import memrove_v3_chatlog as chatlog
    with chatlog.lock(state) as got:
        if not got:
            return {"status": "incomplete", "reason": "chat log locked by another process"}
        return {"status": "complete", "counts": chatlog.ingest(state, home)}


def _sessions(harness):
    def step(vault, state, home, prev):
        import memrove_v3_sessions as sessions
        r = sessions.run(harness, vault, state, False, home)
        return {"status": "complete", "counts": {k: r[k] for k in ("sessions", "user_turns", "records", "created", "already_imported")}}
    return step


def _quotes(vault, state, home, prev, budget=QUOTES_BUDGET_S):
    import memrove_v3_capture as capture
    import memrove_v3_chatlog as chatlog
    from memrove_v3_project import project_name
    from memrove_v3_sync import SyncEngine
    engine, cursor = SyncEngine(vault, state), prev.get("cursor")
    counts = {"files": 0, "written": 0, **(prev.get("counts") or {})}
    deadline = time.monotonic() + budget
    for path in sorted(Path(home).glob(".claude/projects/*/*.jsonl")):
        if cursor and str(path) <= cursor:
            continue
        if time.monotonic() > deadline:
            return {"status": "incomplete", "cursor": cursor, "counts": counts, "reason": "time budget"}
        try:
            if not chatlog.opted_out("claude", path):
                cwd = chatlog.source_cwd("claude", path) or "."
                event = {"event": "history-import", "harness": "claude", "transcript_path": str(path), "cwd": cwd, "quotes_only": True,
                         "session": hashlib.sha256(path.stem.encode()).hexdigest()[:24],   # the hook's session_key
                         "project": project_name(cwd, state, vault)}
                counts["written"] += capture.run(engine, event)
        except Exception as exc:  # one bad transcript must not stop the rest: counted, named (the first 5) in the marker, the cursor moves on
            counts["failed"] = counts.get("failed", 0) + 1
            counts["failed_files"] = (counts.get("failed_files", []) + [f"{path.name}: {type(exc).__name__}: {str(exc)[:100]}"])[:5]
        cursor = str(path)
        counts["files"] += 1
    return {"status": "complete", "cursor": cursor, "counts": counts}


STEPS = {"chatlog": _chatlog, "sessions:codex": _sessions("codex"), "sessions:antigravity": _sessions("antigravity"), "quotes": _quotes}


def run(vault, state, home=None):
    """One worker pass. -> the marker, or None when nothing was asked. A failing source is recorded in the marker (status error) and its error is
    raised after the others ran, so the worker logs it; the source reruns next drain."""
    import memrove_v3_chatlog as chatlog
    state, vault = Path(state), Path(vault)
    home = Path(home) if home else Path.home()
    marker = load(state)
    if marker is None:
        if not (state / REQUEST).exists():
            return None
        if chatlog._files(chatlog.root(state)) and not _forced(state):   # an install that already holds history (the owner's): nothing to import, now or later
            marker = {"done": True, "skipped": "store already holds chat log data", "at": time.time(), "sources": {}}
        else:   # written before any source runs: a chat log made by the import itself must not read as "already holds history" on a rerun
            marker = {"done": False, "started": time.time(), "sources": {}}
        _save(state, marker)
    if not marker.get("done"):
        error = None
        for name in SOURCES:
            prev = marker["sources"].get(name) or {}
            if prev.get("status") == "complete":
                continue
            try:
                marker["sources"][name] = STEPS[name](vault, state, home, prev)
            except Exception as exc:  # retryable by design: reruns next drain from the source's cursor; the marker names it and the worker logs it
                marker["sources"][name] = dict(prev, status="error", error=f"{type(exc).__name__}: {str(exc)[:200]}")
                error = error or exc
            _save(state, marker)
        marker["done"] = all(marker["sources"].get(n, {}).get("status") == "complete" for n in SOURCES)
        if marker["done"]:
            marker["at"] = time.time()
        _save(state, marker)
        if error:
            raise error
    if marker["done"]:
        (state / REQUEST).unlink(missing_ok=True)
    return marker
