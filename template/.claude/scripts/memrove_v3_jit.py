#!/usr/bin/env python3
"""Just-in-time memory rule: SubagentStart, SessionStart resume/clear and PreToolUse (lesson triggers, the use gates). Stdlib only.

Standalone command (settings entries for SubagentStart and PreToolUse) and a library for memrove_v3_hook (SessionStart).
"""
import json
import sys
import time
from pathlib import Path

RULE = ('Memory usage note: search before asking the owner, before deciding, when the owner points at the past ("daha önce", "konuşmuştuk"): '
        'memrove search "<words>", the owner\'s own words first, then English project terms; rephrase `unmatched:` words. '
        "A hit is a lead, not evidence: open it (memrove show/zoom/why <id>). Verify drift-prone facts. Newer beats older; the owner's word beats an agent's. "
        'New conclusion: memrove reason "<q|id>", then infer "<claim>" --from id@sha,id@sha --why "<x>".')
SUBAGENT_RULE = SHORT_RULE = RULE   # one text, <= 500 chars
RECALL_SECONDS = 2
CLAIM_STALE = 3   # seconds: the PreToolUse hook timeout (scripts/install_v3.py JIT_EVENTS); a claim older than that belongs to a killed hook
import os
SELECTOR_SECONDS = float(os.environ.get("MEMROVE_SELECTOR_WAIT") or 2)   # opt-in with MEMROVE_SELECTOR=1; wait 9 under the 12 s SubagentStart hook timeout
ASK_HINT = ("Before you ask the owner, check memory: `memrove search` for this decision, in the owner's own words first, then English; "
            "the owner should not have to repeat a settled answer.")
# One-lookup and UI agents (scout, Explore, ui-reviewer) get nothing.
SUBAGENT_TYPES = frozenset({"coder", "worker", "deep", "researcher", "general-purpose", "fork"})
WRITE_TOOLS = frozenset({"Write", "Edit", "MultiEdit"})
GATED_TOOLS = frozenset({"Agent", "Write", "AskUserQuestion"})   # memrove_v3_gates decides; a gate that raises passes the call
RESUME_SOURCES = frozenset({"resume", "clear"})


def _context(event, text):
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}


def _merge(out, extra):
    """Append the extra PreToolUse context to `out`; a deny wins unchanged."""
    if not extra:
        return out
    if not out:
        return extra
    h = out.setdefault("hookSpecificOutput", {})
    if h.get("permissionDecision") == "deny":
        return out
    text = (extra.get("hookSpecificOutput") or {}).get("additionalContext", "")
    if text:
        base = h.get("additionalContext", "")
        h["additionalContext"] = (base + "\n" if base else "") + text
    return out


def _expose(state, payload, path, ids, slot):
    """Exposure log row per shown id; never raises."""
    try:
        import memrove_v3_exposure as ex
        ex.log(state, path, ids, slot, ex.key(payload.get("session_id")))
    except Exception:
        pass


def _rules(payload, state=None):
    """The global and session-project standing rules (short cap) for a subagent; '' when off or on any error. State: --state, else MEMROVE_STATE, else the newest memrove-v3 store."""
    try:
        import os
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from memrove_v3_rules import block
        state = state or os.environ.get("MEMROVE_STATE")
        if not state:
            base = Path.home() / "Library/Application Support/memrove-v3" if sys.platform == "darwin" else Path.home() / ".local/share/memrove-v3"
            found = sorted(base.glob("*/memory.sqlite3"), key=lambda p: p.stat().st_mtime)
            state = found[-1].parent if found else None
        from memrove_v3_project import project_name
        if not state:
            return ""
        shown = []
        text = block(state, project_name(payload.get("cwd"), state), ids=shown)
        _expose(state, payload, "jit", shown, "rules")
        return "\n" + text   # no CLAUDE.md filter: a subagent may not load the files the session loaded
    except Exception:
        return ""


class Late(BaseException):   # not an Exception: the `except Exception` fallbacks inside the recall (dense -> bm25) would swallow it and run on past the deadline
    pass


def _alarm(*_):
    raise Late


def _recalled(payload, state):
    """SHORT_RULE + the 8 global rules + memory matching the agent's brief; a recall that times out or fails leaves the short block alone; '' (caller falls back to the full standing rules) only when the rules step itself fails or memory is off. MEMROVE_SUBRECALL=0 turns it off."""
    import os
    import signal
    if os.environ.get("MEMROVE_SUBRECALL") == "0" or os.environ.get("MEMROVE_RULES") == "0":
        return ""
    late = _alarm
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        state = state or os.environ.get("MEMROVE_STATE")
        if not state:
            return ""
        import memrove_v3_subrecall as sr
        from memrove_v3_rules import short_block
        guess = {}
        brief = sr.brief_of(state, payload, guess)
        if guess.get("deferred") and payload.get("agent_id"):   # several live briefs, none provably this agent's: its first tool call matches its own prompt
            try:
                sr.defer(_marker(state, payload["agent_id"]), payload.get("agent_type"))
            except OSError as e:   # no deferred recall for this agent; the start message below must still go out
                if os.environ.get("MEMROVE_RECALL_DEBUG"):
                    with open(os.environ["MEMROVE_RECALL_DEBUG"], "a") as f:
                        f.write(json.dumps({"error": repr(e), "keys": sorted(payload)}) + "\n")
        project = sr.brief_project(state, brief, payload.get("cwd"))   # the repo the brief names, else the cwd's
        rule_ids = []
        rules = short_block(state, ids=rule_ids, cwd=payload.get("cwd"), project=project)   # before the alarm: a slow or failed recall still delivers these
        _expose(state, payload, "jit", rule_ids, "rules")
        found, shown = "", []
        signal.signal(signal.SIGALRM, late)
        signal.alarm(RECALL_SECONDS)
        try:
            picks = None
            if brief and os.environ.get("MEMROVE_SELECTOR") == "1":   # opt-in: off until it beats dense+cards live
                import memrove_v3_selector as sel
                signal.alarm(int(SELECTOR_SECONDS) + 2)   # the selector job was started at PreToolUse(Agent); wait for it, then fall back to dense/bm25
                picks = sel.wait(state, brief, SELECTOR_SECONDS)
                if picks is None and payload.get("agent_id"):   # not ready: the picks go out on the agent's first tool call
                    (Path(state) / "selector" / f"late-{payload['agent_id']}").write_text(sel.key_of(brief))
            found = sr.block(state, brief, project, picks, ids=shown) if brief else ""
            _expose(state, payload, "jit", shown, "recall")
        except (Late, Exception) as e:   # recall too slow or failed: the short block alone
            found = ""
            if os.environ.get("MEMROVE_RECALL_DEBUG"):
                with open(os.environ["MEMROVE_RECALL_DEBUG"], "a") as f:
                    f.write(json.dumps({"error": repr(e), "keys": sorted(payload)}) + "\n")
        finally:
            signal.alarm(0)
        if os.environ.get("MEMROVE_RECALL_DEBUG"):
            with open(os.environ["MEMROVE_RECALL_DEBUG"], "a") as f:
                f.write(json.dumps({"keys": sorted(payload), "brief": brief[:200], "recall": found}, ensure_ascii=False) + "\n")
        from memrove_v3_frame import frame   # the recalled records are data; the short rule and the standing rules stay outside the frame
        return "\n".join(x for x in (SHORT_RULE, rules.rstrip("\n"), frame(found)) if x) if rules or found else ""
    except BaseException as e:
        if os.environ.get("MEMROVE_RECALL_DEBUG"):
            with open(os.environ["MEMROVE_RECALL_DEBUG"], "a") as f:
                f.write(json.dumps({"error": repr(e), "keys": sorted(payload)}) + "\n")
        return ""


def handle(payload, state=None):
    """The hook output dict for one payload, or None for no injection. A deny only from a lesson trigger or a use gate."""
    if not isinstance(payload, dict):
        return None
    event = payload.get("hook_event_name")
    if event == "SubagentStart":
        kind = str(payload.get("agent_type") or "").rsplit(":", 1)[-1]  # plugin agents arrive as plugin:name
        if kind not in SUBAGENT_TYPES:
            return None
        return _context(event, _recalled(payload, state) or SUBAGENT_RULE + _rules(payload, state))
    if event == "SessionStart":
        return _context(event, RULE) if payload.get("source") in RESUME_SOURCES else None
    if event == "PreToolUse":
        tool = payload.get("tool_name")
        gates = None
        if tool in GATED_TOOLS or (tool == "Bash" and "commit" in str(payload.get("tool_input"))):   # the gates module loads for a commit only: every Bash call runs this hook
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import memrove_v3_gates as gates
        if tool in GATED_TOOLS:   # the deny is decided before anything is stashed or shown (a refused launch leaves no agent-briefs row)
            deny = gates.check(payload, state)
            if deny:
                return deny
        late = _late(payload, state) or _deferred(payload, state)
        if tool == "Agent" and state:   # also when a recall is delivered now: the child's brief must still be stashed
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import memrove_v3_subrecall
            memrove_v3_subrecall.stash(state, payload)
        nudge = gates.nudge(payload) if gates and tool == "Bash" else None
        if late:
            return _merge(late, nudge)
        hit = _trigger(payload, state)
        if hit:
            return hit if (hit.get("hookSpecificOutput") or {}).get("permissionDecision") == "deny" else _merge(hit, nudge)
        if tool == "AskUserQuestion":
            return _context(event, ASK_HINT)
        return nudge
    if event == "PostToolUse" and payload.get("tool_name") in WRITE_TOOLS:  # docs/state write-up without front matter: a one-line reminder
        path = (payload.get("tool_input") or {}).get("file_path") or ""
        if path.endswith(".md") and "/docs/state/" in path and not _opted_out(path):
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import memrove_v3_heads
            text = memrove_v3_heads.check(state, path)
            return _context(event, text) if text else None
    return None


def _late(payload, state):
    """Selector picks that were not ready at SubagentStart, delivered once on the subagent's first tool call (needs PreToolUse wired for that tool)."""
    try:
        agent = payload.get("agent_id")
        marker = Path(state) / "selector" / f"late-{agent}" if agent and state else None
        if not marker or not marker.exists():
            return None
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import memrove_v3_selector as sel
        import memrove_v3_subrecall as sr
        res = sel.out_path(state, marker.read_text().strip())
        if not res.exists():
            return None
        marker.unlink()
        picks = json.loads(res.read_text(encoding="utf-8")).get("picks")
        shown = []
        text = sr.block(state, "", None, picks, ids=shown) if picks else ""
        _expose(state, payload, "jit", shown, "late")
        from memrove_v3_frame import frame
        return _context("PreToolUse", frame(text.replace("Memory for this task", "More memory for this task", 1))) if text else None
    except Exception:
        return None


def _marker(state, agent_id):
    """<state>/subrecall-deferred/<hash of agent_id>: pending -> (delivered | nothing matched | expired) = file removed; set by SubagentStart (_recalled)."""
    import hashlib
    return Path(state) / "subrecall-deferred" / hashlib.sha1(str(agent_id).encode()).hexdigest()[:24]


def _deferred(payload, state):
    """The recall SubagentStart could not match to this agent (several live briefs), delivered once on its first tool call that finds its own transcript:
    the stash row is the one whose prompt starts the agent's first user row. Two stats per call when nothing is pending. No row: nothing, never a guess."""
    agent = payload.get("agent_id")
    if not (agent and state):
        return None
    try:
        marker = _marker(state, agent)
        claimed = marker.with_name(marker.name + ".claimed")
        st = None
        if not marker.exists():   # the whole cost of a call with nothing pending: this stat, and one for a claim left by a killed hook; the subrecall import (~22 ms) only after
            try:
                st, now = claimed.stat(), time.time()
            except FileNotFoundError:
                return None
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import memrove_v3_subrecall as sr
        if st:
            try:
                if now - st.st_ctime < CLAIM_STALE and now - st.st_mtime <= sr.STASH_TTL + CLAIM_STALE:   # a live call holds it (rename sets ctime; mtime stays the marker's)
                    return None
                os.rename(claimed, marker)   # its hook was killed between claim and put-back: back to pending, or dropped below when too old (of two stale readers only one renames)
            except FileNotFoundError:
                return None
        if time.time() - marker.stat().st_mtime > sr.STASH_TTL:   # a brief this old is gone from the stash: stop asking
            marker.unlink(missing_ok=True)
            return None
        try:
            os.rename(marker, claimed)   # the claim, before the stash row is touched: of two parallel first calls of this agent only one gets past
        except FileNotFoundError:
            return None
        try:
            brief = sr.deferred_brief(state, payload, claimed.read_text(encoding="utf-8"))
        except BaseException:
            os.rename(claimed, marker)   # an unexpected error: the marker goes back, the next call tries again
            raise
        if brief is None:   # transcript not written yet: put the marker back, retry on the next call
            os.rename(claimed, marker)
            return None
        claimed.unlink()
        if not brief:
            return None
        import signal
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(RECALL_SECONDS)
        try:
            shown = []
            text = sr.block(state, brief, sr.brief_project(state, brief, payload.get("cwd")), ids=shown)
            _expose(state, payload, "jit", shown, "deferred")
        except (Late, Exception):   # too slow or failed: the short block at start stands
            return None
        finally:
            signal.alarm(0)
        from memrove_v3_frame import frame
        return _context("PreToolUse", frame(text)) if text else None
    except Exception:
        return None


def _trigger(payload, state):
    """A lesson whose trigger matches this tool call, from <state>/triggers.json (never the DB). Warn once per session+agent; deny every time. Never modifies tool input."""
    try:
        import hashlib
        import re
        tool = payload.get("tool_name")
        entries = json.loads((Path(state) / "triggers.json").read_text(encoding="utf-8"))
        text = cwd = None
        for e in entries:
            if tool not in e["tools"]:
                continue
            ti = payload.get("tool_input")
            text = (ti["command"] if isinstance(ti, dict) and isinstance(ti.get("command"), str) else json.dumps(ti, ensure_ascii=False)) if text is None else text
            cwd = str(payload.get("cwd") or "") if cwd is None else cwd
            if not re.search(e["match"], text) or (e.get("cwd") and not re.search(e["cwd"], cwd)):
                continue
            msg = f"memrove lesson {e['id']} ({e['date']}): {e['text']}"   # not framed: a trigger is a lesson set to fire as an instruction, and a deny keeps its full force
            if e.get("deny"):
                return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": msg}}
            who = hashlib.sha1(f"{payload.get('session_id')}\0{payload.get('agent_id') or ''}".encode()).hexdigest()
            seen = Path(state) / "triggers-seen" / who
            if seen.exists() and e["id"] in seen.read_text().split():
                continue
            seen.parent.mkdir(exist_ok=True)
            with seen.open("a") as f:
                f.write(e["id"] + "\n")
            return _context("PreToolUse", msg)
    except Exception:
        pass
    return None


def _opted_out(path):
    """True when a `.docs-guard-skip` marker sits in an ancestor of the file, below the home directory."""
    home = Path.home()
    for d in Path(path).parents:
        if d == home:
            return False
        if (d / ".docs-guard-skip").exists():
            return True
    return False


def main():
    state = sys.argv[sys.argv.index("--state") + 1] if "--state" in sys.argv[1:-1] else None
    try:
        out = handle(json.loads(sys.stdin.read(1_000_000) or "{}"), state)
    except Exception:
        out = None
    print(json.dumps(out) if out else "{}")
    try:
        if out and out.get("hookSpecificOutput", {}).get("hookEventName") == "SubagentStart" and state:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from memrove_v3_sizelog import log
            log(state, "SubagentStart", None, len(out["hookSpecificOutput"]["additionalContext"].encode()))
    except Exception:
        pass


if __name__ == "__main__":
    main()
