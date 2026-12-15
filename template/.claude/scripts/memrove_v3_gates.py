"""Use gates: refuse an action until the agent cites what memrove served it (docs/state/2026-12-13-memrove-use-gates-design.md). Stdlib only.

G-launch (Agent), G-write (Write of a new docs/design or docs/state file) and G-ask (AskUserQuestion) are PreToolUse refusals called by
memrove_v3_jit; G-past is the pastref line on UserPromptSubmit plus a Stop-side log row, never a block (memrove_v3_hook). G-save (docs/state/2026-12-14-model-written-memory-design.md,
part A) never blocks: a `git commit` Bash call gets a PreToolUse nudge (gates.nudge, called by memrove_v3_jit) and an owner prompt that reads like a decision gets a
UserPromptSubmit line (gates.cue_line, called by memrove_v3_hook) before the final answer; Stop only logs saved | escape | missed | error once per owner turn.
served = record ids and doc paths in the exposure table for the session; pass = a cited one is served, or `memrove: none found - <query>`.
Every error passes; a gate call that fails leaves an `error` row in gates.jsonl. Kill switches: MEMROVE_GATES=0, MEMROVE_GATE_<LAUNCH|WRITE|ASK|PAST|SAVE>=0.
"""
import hashlib
import json
import os
import re
import sqlite3
import time
import unicodedata
from datetime import datetime
from pathlib import Path

NAMES = ("launch", "write", "ask", "past", "save")
GATED_AGENTS = frozenset({"coder", "worker", "deep", "state-auditor", "general-purpose", "frontend-designer"})
SERVED = ("search", "show", "zoom", "why", "reason", "card", "brief", "doc", "candidate")   # exposure paths that count as "memrove served it"
CAP = 3            # refusals of one call input per (session, agent, gate, owner turn); the next same call passes as `cap`
TURN_CAP = 12      # refusals of one gate per owner turn, all inputs: a turn never sticks
TAIL = 2 << 20     # transcript bytes read first
TAIL_MAX = 64 << 20   # a turn whose owner row is further back (a huge tool result) widens the read 8x at a time, up to this
LOG, LOG_MAX, SWEEP = "gates.jsonl", 2 << 20, 2 * 86400
AUTOMATED_ORIGINS = frozenset({"task-notification", "peer", "coordinator"})
CITE_ID = re.compile(r"\b(?:obs|[plnqx])-[0-9a-f]{8,}\b")   # record ids of every kind, full or a unique-looking prefix (agents cite short ids)
CITE_DOC = re.compile(r"docs/[\w./-]+\.md")
ESCAPE = re.compile(r"memrove: none found\s*[-:–—]\s*(?=[^\s<])")   # "<your query>" copied from the refusal is no escape
REVIEW = re.compile(r"diff-review|REVIEW\.md|You cannot talk to the person who wrote it")   # neutral briefs: diff-review and the design-check builder check withhold our context by design
EXEMPT_DOCS = re.compile(r"^(\d{4}-\d{2}-\d{2}-)?(diff-review|state-audit|state-maintain)-")   # reports other agents write
DOC_DIRS = re.compile(r"/docs/(design|state)/[^/]+\.md$")
READ_CMD = re.compile(r"\bmemrove\s+(search|brief|show|zoom|why|reason)\b")
CMD_START = r"(?:^|[;&|\n])\s*(?:\w+=\S*\s+)*(?:\S*/)?"   # a command of its own: the start of the command line or after ; & | newline (env assignments and a path before it allowed)
COMMIT_CMD = re.compile(CMD_START + r"git\s+(?:-[cC]\s+\S+\s+)*commit\b")
SAVE_CMD = re.compile(CMD_START + r"memrove\s+(?:(?:remember|settle|card|connect|infer)\b|proposals\s+(?:accept|reject)\b)")   # the memrove writes that count as a save
QUOTED = re.compile(r"\"(?:\\.|[^\"\\])*\"|'[^']*'")   # echo text, a commit message or a heredoc body is data, not a command
NO_OP = re.compile(r"\(exists\)")   # remember and connect print `<id> (exists)` when nothing new was written: not a save
SAVE_ESCAPE = re.compile(r"memrove: nothing lasting\s*[-:–—]\s*(?=[^\s<])")   # "<reason>" copied from the block is no escape
SAVE_CUE = re.compile(r"\b(olsun|olmas[ıi]n|yapal[ıi]m|onayl\w*|izin veriyorum|kullanma\w*|istemiyorum|istiyorum|karar\w*|kald[ıi]r\w*|ba[sş]la\b|s[ıi]f[ıi]rdan|asla|her zaman|kural|bundan sonra|izin ver\w*|yasak\w*|zorunlu\w*)\b")   # docs/evidence/2026-12-13-memrove-usage-baseline.md M6 (m6.py DEC), on folded text of a prompt under 600 chars
REFUSAL = {
    "launch": 'Run `memrove brief "<topic>"`, then name in the brief the records (obs-...) and docs (docs/...) it rests on that memrove showed you. '
              'Nothing relevant? Write "memrove: none found - <your query>" in the brief.',
    "write": 'Run `memrove brief "<topic>"`, then add a `rests-on:` line (or a `## Sources` section) naming the records (obs-...) and docs it rests on that memrove showed you. '
             'Nothing relevant? Write "memrove: none found - <your query>".',
    "ask": 'Run `memrove search "<the decision, in the owner\'s words>"` first; the owner should not have to repeat a settled answer. '
           'Nothing found? Put "memrove: none found - <your query>" in the question.',
}
SAVE_NUDGE = ('Before your final answer, save what this work settled: '
              '`memrove remember "<one sentence>" --kind decision|rejected|lesson|preference --why "<reason>" --rests-on <id>|none` '
              '(with --user --quote "<the owner\'s exact words>" for the owner\'s own decision), or write the design/state doc. '
              'Nothing lasting? Write "memrove: nothing lasting - <reason>" as a message of its own.')
SAVE_CUE_LINE = ('The owner\'s message reads like a decision or rule: save it in this turn with '
                 '`memrove remember "<one sentence>" --kind decision|preference --user --quote "<the owner\'s exact words>" --why "<reason>" --rests-on <id>|none`. '
                 'Nothing lasting? Write "memrove: nothing lasting - <reason>" as a message of its own.')


def _headless(path):
    """A headless sdk transcript (the hook's `is_sdk` rule: memrove_v3_capture.headless, not imported here, its import costs 65 ms on a hot path)."""
    try:
        with open(path, "rb") as f:
            return b'"entrypoint":"sdk-cli"' in f.read(16384).replace(b'": "', b'":"')
    except (OSError, TypeError):
        return False


def off(gate, payload=None):
    """True when a kill switch, a nested memrove run or a headless sdk run turns the gate off. G-save also reads the transcript: a headless run is never blocked."""
    env = os.environ
    return (env.get("MEMROVE_GATES") == "0" or env.get(f"MEMROVE_GATE_{gate.upper()}") == "0" or bool(env.get("MEMROVE_INVOKED_BY"))
            or env.get("CLAUDE_CODE_ENTRYPOINT") == "sdk-cli" or (payload or {}).get("entrypoint") == "sdk-cli"
            or (gate == "save" and _headless((payload or {}).get("transcript_path"))))


def log(state, gate, result, reason="", cited=(), session=None, turn=None, query=None, now=None):
    """One gates.jsonl row: a single O_APPEND write under 4 KB; a file over LOG_MAX is renamed to gates.jsonl.1, never truncated. No state: nothing."""
    if not state:
        return
    row = {"ts": round(now or time.time(), 3), "gate": gate, "result": result, "reason": str(reason)[:200], "cited": list(cited)[:10],
           "session": session, "turn": turn, "query": (str(query)[:200] if query else None)}
    path = Path(state) / LOG
    try:
        if path.stat().st_size > LOG_MAX:
            os.replace(path, path.with_name(LOG + ".1"))
    except FileNotFoundError:
        pass
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, (json.dumps(row, ensure_ascii=False) + "\n").encode())
    finally:
        os.close(fd)


def _human(row):
    """Text of an owner prompt row, or None: record fields only (type user, text content, not meta, compact summary, sidechain or tool_result)."""
    if row.get("type") != "user" or row.get("isMeta") or row.get("isCompactSummary") or row.get("isSidechain") or not row.get("uuid"):
        return None
    origin = row.get("origin")
    if (origin.get("kind") if isinstance(origin, dict) else origin) in AUTOMATED_ORIGINS:
        return None
    content = (row.get("message") or {}).get("content")
    if isinstance(content, str):
        return content
    blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
    if any(b.get("type") == "text" for b in blocks) and not any(b.get("type") == "tool_result" for b in blocks):   # text and images: a typed prompt
        return "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
    return None


def boundary(path):
    """(row uuid, epoch seconds, text, rows after it) of the last owner prompt in the transcript, or None. Reads the last TAIL bytes; when no owner row is in them (a turn with a huge
    tool result) it reads 8x more, up to TAIL_MAX, before giving up."""
    tail = TAIL
    while True:
        turn, size = _scan(path, tail)
        if turn is not None or size is None or size <= tail or tail >= TAIL_MAX:
            return turn
        tail = min(tail * 8, TAIL_MAX)


def _scan(path, tail):
    """-> (boundary of the last `tail` bytes or None, file size or None when unreadable)."""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, 2)
            f.seek(max(0, size - tail))
            lines = f.read().decode("utf-8", "replace").split("\n")[1 if size > tail else 0:]   # not splitlines: U+2028 inside an owner row is not a row end   # the first line may be cut
    except (OSError, TypeError):
        return None, None
    after = []
    for ln in reversed(lines):
        try:
            row = json.loads(ln)
        except ValueError:
            continue   # a torn last line
        if not isinstance(row, dict):
            continue
        text = _human(row)
        if text is not None:
            try:
                ts = datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00")).timestamp()
            except (KeyError, ValueError):
                return None, size
            return (row["uuid"], ts, text, after[::-1]), size
        after.append(row)
    return None, size


def norm(item):
    """An exposure item or a cited name in one comparable form: no rec: prefix, docs paths from `docs/` on."""
    item = str(item).removeprefix("rec:")
    return item if item.startswith("docs/") else item[item.index("/docs/") + 1:] if "/docs/" in item else item


def _rows(state, sql, args):
    """Read-only exposure query; no table yet means nothing was served."""
    db = sqlite3.connect(f"file:{Path(state) / 'memory.sqlite3'}?mode=ro", uri=True, timeout=0.5)
    try:
        return db.execute(sql, args).fetchall()
    except sqlite3.OperationalError as e:
        if "no such table" in str(e):
            return []
        raise
    finally:
        db.close()


def served(state, session):
    marks = ",".join("?" * len(SERVED))
    return {norm(i) for (i,) in _rows(state, f"SELECT item_id FROM exposure WHERE session=? AND path IN ({marks})", (session, *SERVED))}


def searched_since(state, session, ts):
    marks = ",".join("?" * len(SERVED))
    return bool(_rows(state, f"SELECT 1 FROM exposure WHERE session=? AND ts>=? AND path IN ({marks}) LIMIT 1", (session, ts, *SERVED)))


def cites(text):
    return {norm(m) for m in CITE_ID.findall(text) + CITE_DOC.findall(text)}


def matched(cited, served_set):
    """Cited names that memrove served: exact, or a record-id prefix of a served id (obs-5bea1907 for obs-5bea1907ead1...)."""
    ids = [s for s in served_set if CITE_ID.fullmatch(s)]
    return sorted(c for c in cited if c in served_set or (CITE_ID.fullmatch(c) and any(s.startswith(c) for s in ids)))


def _rests_on(content):
    """The `rests-on:` lines and the `## Sources` section of a write-up: the only places a doc may cite its sources."""
    lines, keep, inside = content.splitlines(), [], False
    for ln in lines:
        if ln.startswith("## "):
            inside = ln[3:].strip().lower() == "sources"
        elif ln.startswith("rests-on:") or inside:
            keep.append(ln)
    return "\n".join(keep)


def classify(payload):
    """-> (gate, text that must cite, text that may hold the escape) for a gated call, or None. Subagents: only G-write on docs/design."""
    tool, ti, sub = payload.get("tool_name"), payload.get("tool_input"), bool(payload.get("agent_id"))
    if not isinstance(ti, dict):
        return None
    if tool == "Agent" and not sub:
        prompt = ti.get("prompt")
        kind = str(ti.get("subagent_type") or "general-purpose").rsplit(":", 1)[-1]
        if isinstance(prompt, str) and kind in GATED_AGENTS and not REVIEW.search(prompt):
            return "launch", prompt, prompt
    elif tool == "Write":
        path, content = ti.get("file_path"), ti.get("content")
        if not isinstance(path, str) or not isinstance(content, str) or not (m := DOC_DIRS.search(path)):
            return None
        if (sub and m.group(1) != "design") or EXEMPT_DOCS.match(Path(path).name) or os.path.exists(path):   # an overwrite is an edit, not a new doc
            return None
        return "write", _rests_on(content), content
    elif tool == "AskUserQuestion" and not sub:
        return "ask", "", json.dumps(ti, ensure_ascii=False)
    return None


def _slot(state, session, agent, gate, turn, call=""):
    """Claim refusal number 1..CAP of this (session, agent, gate, turn, call input) with an O_EXCL marker, written before the refusal goes out. -> n, or None
    at the cap. Keyed by the call's input, so parallel uncited launches are each refused (not 3 of them, then the 4th passes); TURN_CAP bounds a turn."""
    base = Path(state) / "gate-once"
    base.mkdir(exist_ok=True)
    if len(list(base.glob(f"{session}.{agent}.{gate}.{turn}.*"))) >= TURN_CAP:
        return None
    call = hashlib.sha1(call.encode()).hexdigest()[:12]
    for n in range(1, CAP + 1):
        try:
            fd = os.open(base / f"{session}.{agent}.{gate}.{turn}.{call}.{n}", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        if n == 1:   # once per turn: drop markers older than two days
            try:
                for old in base.iterdir():
                    if time.time() - old.stat().st_mtime > SWEEP:
                        old.unlink(missing_ok=True)
            except OSError:   # a parallel sweep removed it first: the claimed slot stands
                pass
        return n
    return None


def check(payload, state):
    """The PreToolUse deny dict for a gated call that cites nothing memrove served, else None. Any error passes and leaves an `error` row."""
    gate = None
    try:
        hit = classify(payload) if state and isinstance(payload, dict) else None
        if not hit or off(hit[0], payload):
            return None
        gate, cite_text, escape_text = hit
        import memrove_v3_exposure as ex
        session = ex.key(payload.get("session_id"))
        turn = boundary(payload.get("transcript_path"))
        if not session or not turn:
            log(state, gate, "no-boundary", "no session id" if not session else "no owner turn in the transcript tail", session=session)
            return None
        uuid, ts = turn[0], turn[1]
        found = matched(cites(cite_text), served(state, session)) if gate != "ask" else []
        if gate == "ask" and searched_since(state, session, ts):
            found = ["search-in-turn"]
        if found:
            log(state, gate, "cited", cited=found, session=session, turn=uuid)
            return None
        if ESCAPE.search(escape_text):   # the agent's own tool input only, never a quoted tool result
            log(state, gate, "escape", session=session, turn=uuid, query=ESCAPE.split(escape_text, 1)[1][:200])
            return None
        n = _slot(state, session, payload.get("agent_id") or "main", gate, uuid, cite_text)
        if n is None:
            log(state, gate, "cap", f"{CAP} refusals this owner turn", session=session, turn=uuid)
            return None
        log(state, gate, "refuse", f"refusal {n} of {CAP}", session=session, turn=uuid)
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                       "permissionDecisionReason": f"memrove use gate ({gate}): " + REFUSAL[gate]}}
    except Exception as e:   # fail open: the call goes through, the doctor counts the error
        try:
            log(state, gate or "?", "error", type(e).__name__)
        except Exception:
            pass
        return None


def _blocks(r, kind):
    c = (r.get("message") or {}).get("content")
    return [b for b in c if isinstance(b, dict) and b.get("type") == kind] if isinstance(c, list) else []


def _result_text(b):
    t = b.get("content")
    return t if isinstance(t, str) else " ".join(str(x.get("text", "")) for x in t if isinstance(x, dict)) if isinstance(t, list) else ""


def _calls(rows, want, unless=None):
    """True when a tool call of the turn that `want(tool_use block)` picks came back without error (and, with `unless`, without that pattern in its output)."""
    ids = {b["id"] for r in rows if r.get("type") == "assistant" for b in _blocks(r, "tool_use") if want(b)}
    return any(b.get("tool_use_id") in ids and not b.get("is_error") and not (unless and unless.search(_result_text(b)))
               for r in rows if r.get("type") == "user" for b in _blocks(r, "tool_result"))


def _bash(rx, own=False):
    """own: the pattern must be a command of its own, so quoted text is blanked first (G-save). READ_CMD (G-past) keeps matching anywhere."""
    return lambda b: b.get("name") == "Bash" and bool(rx.search(QUOTED.sub('""', str((b.get("input") or {}).get("command", ""))) if own else str((b.get("input") or {}).get("command", ""))))


def _created_doc(rows):
    """True when a Write of a docs/design or docs/state file in the turn came back as a CREATE (a new file): an overwrite of an old doc is an edit, not a save. The result says so:
    toolUseResult.type 'create', or the tool_result text 'File created successfully ...'. An unknown result shape counts as no new doc (the agent can still save or escape)."""
    ids = {b["id"] for r in rows if r.get("type") == "assistant" and isinstance(c := (r.get("message") or {}).get("content"), list)
           for b in c if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "Write" and DOC_DIRS.search(str((b.get("input") or {}).get("file_path", "")))}
    for r in rows:
        c = (r.get("message") or {}).get("content") if r.get("type") == "user" else None
        for b in c if isinstance(c, list) else []:
            if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id") in ids and not b.get("is_error"):
                text, made = _result_text(b), r.get("toolUseResult")
                if text.startswith("File created successfully") or (isinstance(made, dict) and made.get("type") == "create"):
                    return True
    return False


def _said(rows):
    """The agent's own reply text of the turn (text blocks of assistant rows), never a tool result."""
    out = []
    for r in rows:
        c = (r.get("message") or {}).get("content") if r.get("type") == "assistant" else None
        out += [str(b.get("text", "")) for b in (c if isinstance(c, list) else []) if isinstance(b, dict) and b.get("type") == "text"]
    return "\n".join(out)


def _folded(text):
    return unicodedata.normalize("NFKC", text).replace("İ", "i").lower().replace("\u0307", "")


def nudge(payload):
    """G-save PreToolUse reminder for a main-session `git commit`: the additionalContext dict, or None. Never a deny; any error passes."""
    try:
        if not isinstance(payload, dict) or payload.get("agent_id") or off("save", payload):
            return None
        if payload.get("tool_name") not in (None, "Bash"):
            return None
        ti = payload.get("tool_input")
        cmd = ti.get("command") if isinstance(ti, dict) else None
        if not isinstance(cmd, str) or not COMMIT_CMD.search(QUOTED.sub('""', cmd)):
            return None
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": SAVE_NUDGE}}
    except Exception:
        return None


def cue_line(text):
    """G-save UserPromptSubmit line when the owner's prompt reads like a decision or rule, else ''. Off('save') or a long prompt gives ''."""
    try:
        if off("save") or len(text or "") >= 600 or not SAVE_CUE.search(_folded(text or "")):
            return ""
        return SAVE_CUE_LINE
    except Exception:
        return ""


def _log_once(state, session, uuid, result, why, **kw):
    """One row per owner turn and result: Stop comes again in a turn (a background task ended) and would log saved, escape or missed each time."""
    if _slot(state, session, "main", "save-" + result, uuid) == 1:
        log(state, "save", result, why, session=session, turn=uuid, **kw)


def _save(state, payload, turn):
    """G-save: for a main-session owner turn (`turn` = boundary()) with lasting work, log saved | escape | missed once per turn; never blocks."""
    import memrove_v3_exposure as ex
    session = ex.key(payload.get("session_id"))
    if not turn:
        log(state, "save", "error", f"no owner turn in the last {TAIL_MAX >> 20} MB of the transcript", session=session)
        return
    uuid, _, text, rows = turn
    commit, cue = _calls(rows, _bash(COMMIT_CMD, own=True)), len(text) < 600 and bool(SAVE_CUE.search(_folded(text)))
    if not (commit or cue):
        return
    why = " and ".join(w for w, on in (("ran a git commit", commit), ("the owner's message reads like a decision", cue)) if on)
    if _calls(rows, _bash(SAVE_CMD, own=True), unless=NO_OP) or _created_doc(rows):
        _log_once(state, session, uuid, "saved", why)
    elif m := SAVE_ESCAPE.search(said := _said(rows)):
        _log_once(state, session, uuid, "escape", why, query=said[m.end():m.end() + 200].split("\n")[0])
    else:
        _log_once(state, session, uuid, "missed", why)


def stop(state, payload):
    """Stop: always returns None (G-save never blocks; the reminders arrive before the final answer). Logs G-save saved | escape | missed | error once per owner turn,
    then G-past, which only logs whether the owner turn that got the past-reference line ran a memrove read before it ended. Both read the same owner turn, parsed once per
    Stop. Main session only for G-save (a subagent payload has agent_id); every error passes and leaves an `error` row."""
    again = payload.get("stop_hook_active")
    save = state and not off("save", payload) and not again and not payload.get("agent_id")
    past = state and not off("past", payload) and not again and os.environ.get("MEMROVE_PASTREF") != "0"   # PASTREF=0: no line was given, nothing to log
    if not (save or past):
        return None
    turn = None
    try:
        turn = boundary(payload.get("transcript_path"))
    except Exception as e:
        for gate, on in (("save", save), ("past", past)):
            if on:
                log(state, gate, "error", type(e).__name__)
        return None
    if save:
        try:
            _save(state, payload, turn)
        except Exception as e:
            try:
                log(state, "save", "error", type(e).__name__)
            except Exception:
                pass
    try:
        if past and turn:
            import memrove_v3_exposure as ex
            import memrove_v3_pastref as pastref
            if pastref.is_past_reference(turn[2]):
                log(state, "past", "searched" if _calls(turn[3], _bash(READ_CMD)) else "no-search", session=ex.key(payload.get("session_id")), turn=turn[0])
    except Exception as e:
        try:
            log(state, "past", "error", type(e).__name__)
        except Exception:
            pass
    return None


def doctor(state, days=7, now=None):
    """One line per gate for the last `days` days: fires, passes by citation, escapes, refusals, caps (past: fires, searched, no search; save: fires, saved, escapes, missed, errors)."""
    cut = (now or time.time()) - days * 86400
    n = {g: {} for g in NAMES}
    for name in (LOG + ".1", LOG):
        try:
            text = (Path(state) / name).read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
        for ln in text.splitlines():
            try:
                row = json.loads(ln)
            except ValueError:
                continue
            if row.get("ts", 0) >= cut and row.get("gate") in n:
                n[row["gate"]][row["result"]] = n[row["gate"]].get(row["result"], 0) + 1
    out = []
    for g in NAMES:
        c = n[g]
        if g == "save":
            missed = c.get("missed", 0) + c.get("block", 0) + c.get("cap", 0)   # old block/cap rows were a missed save
            fired = c.get("saved", 0) + c.get("escape", 0) + missed
            out.append(f"G-save ({days}d): fires {fired}, saved {c.get('saved', 0)}, escapes {c.get('escape', 0)}, missed {missed}, errors {c.get('error', 0)}")
        elif g == "past":
            out.append(f"G-past ({days}d): fires {c.get('fire', 0)}, turns with a memrove read {c.get('searched', 0)}, without {c.get('no-search', 0)}, errors {c.get('error', 0)}")
        else:
            fires = sum(c.get(k, 0) for k in ("cited", "escape", "refuse", "cap", "no-boundary", "error"))
            out.append(f"G-{g} ({days}d): fires {fires}, cited {c.get('cited', 0)}, escapes {c.get('escape', 0)}, refusals {c.get('refuse', 0)}, "
                       f"caps {c.get('cap', 0)}, no-boundary {c.get('no-boundary', 0)}, errors {c.get('error', 0)}")
    return out
