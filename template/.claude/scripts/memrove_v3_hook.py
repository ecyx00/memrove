#!/usr/bin/env python3
"""Lifecycle hook for Claude Code and Codex. Hot path: print a short notice, queue metadata, start a detached worker.
Capture, sync and the model jobs run in that worker, never in the hook."""
import argparse
import fcntl
import hashlib
import json
import shlex
import os
import re
from pathlib import Path
import subprocess
import sys
sys.dont_write_bytecode = True  # a hook must not leave .pyc files in the vault
import time
import uuid

CAPTURE_EVENTS = {"Stop", "PreCompact", "SessionEnd"}
EVENTS = {"SessionStart", "UserPromptSubmit", "PostToolUse"} | CAPTURE_EVENTS
# Text the host itself puts in the prompt slot: nobody typed it, so it gets no recall.
AUTOMATED_PREFIXES = ("<task-notification>", "Another Claude session sent a message:", "<agent-message",
                      "<local-command-caveat>", "<command-name>", "<local-command-stdout>")
AUTOMATED_ORIGINS = frozenset({"task-notification", "peer", "coordinator"})
KEEP_TRANSCRIPTS = 300


def prompt_text(payload):
    """The prompt as a string; hosts may send null or a list of content blocks."""
    prompt = payload.get("prompt") if isinstance(payload, dict) else None
    if isinstance(prompt, list):
        prompt = "\n".join(p if isinstance(p, str) else str(p.get("text", "")) for p in prompt if isinstance(p, (str, dict)))
    return prompt if isinstance(prompt, str) else ""


SIDE_NOTE = re.compile(r"\AHere is a note offered by a side agent:[ \t]*(?:\n[ \t]*(?:>[^\n]*)?)*")


def owner_words(text):
    """The prompt without a leading side-agent note (Claude Code's "You should know" feature puts it into the user turn); '' when nothing else is left."""
    return SIDE_NOTE.sub("", text.lstrip(), count=1).strip() if text else text


def is_synthetic_prompt(payload):
    """True for turns no human typed (subagent results, peer messages, task notifications)."""
    if not isinstance(payload, dict) or os.environ.get("MEMROVE_V3_FILTER_HARNESS_TURNS") == "0":
        return False
    origin = payload.get("origin")
    kind = origin.get("kind") if isinstance(origin, dict) else origin
    if kind == "human":
        return False
    return kind in AUTOMATED_ORIGINS or prompt_text(payload).lstrip().startswith(AUTOMATED_PREFIXES)


def project_root(cwd, state=None):
    from memrove_v3_project import project_root as resolve
    return resolve(cwd, state)


def skip_session(payload):
    """Opt-outs: a .memrove/no-memory marker in the project, and headless sdk-cli runs."""
    if (project_root(payload.get("cwd")) / ".memrove" / "no-memory").exists():
        return True
    return is_sdk(payload) and not headless_recall()


def is_sdk(payload):
    if payload.get("entrypoint") == "sdk-cli" or os.environ.get("CLAUDE_CODE_ENTRYPOINT") == "sdk-cli":
        return True
    if payload.get("transcript_path"):
        from memrove_v3_capture import headless
        return headless(payload["transcript_path"])
    return False


def headless_recall():
    """Opt-in MEMROVE_HEADLESS_RECALL=1: a headless sdk-cli run gets read-side hook context only; main() queues nothing for it (ingest skips its transcript)."""
    return os.environ.get("MEMROVE_HEADLESS_RECALL") == "1"


def atomic(path, data):
    """Write JSON to a unique temp file next to path, flush it to disk, then rename it into place."""
    os.makedirs(path.parent, exist_ok=True)
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    with open(temp, "w", encoding="utf-8") as out:
        out.write(json.dumps(data, ensure_ascii=False))
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)


def note_error(state, exc, read=False, **extra):
    """Leave a trace for the doctor. Write side (queue, drain): hook-error.json, cleared by the next clean drain; it also lifts the worker cadence wait.
    read=True (recall, session start): hook-read-error.json, which neither lifts the cadence nor is cleared by a drain; the doctor shows it for a day."""
    atomic(Path(state) / ("hook-read-error.json" if read else "hook-error.json"), {"at": time.time(), "error": type(exc).__name__, **extra})


def acknowledge(state, pending):
    """Move handled queue files to hook-done/. -> how many this call moved."""
    moved = 0
    os.makedirs(state / "hook-done", exist_ok=True)
    for path in pending:
        try:
            os.replace(path, state / "hook-done" / path.name)
            moved += 1
        except FileNotFoundError:
            pass  # another worker acknowledged it first
    return moved


def prune_done(state, days=30):
    """Delete acknowledged events older than `days` (file time = when the hook queued it). Dedupe only needs the recent ones."""
    cutoff = time.time() - days * 86400
    try:
        entries = list(os.scandir(Path(state) / "hook-done"))
    except FileNotFoundError:
        return 0
    gone = 0
    for e in entries:
        try:
            if e.stat().st_mtime < cutoff:
                os.unlink(e.path)
                gone += 1
        except FileNotFoundError:
            pass  # another worker pruned it first
    return gone


def output_context(event, text):
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}


def session_key(payload):
    return hashlib.sha256(str(payload.get("session_id", "unknown")).encode()).hexdigest()[:24]


def expose(state, payload, path, ids, slot):
    """Exposure log: ids a give path just showed. Never raises."""
    try:
        import memrove_v3_exposure as ex
        ex.log(state, path, ids, slot, ex.key(payload.get("session_id")))
    except Exception:
        pass


def session_key_ex(payload):
    """The exposure/gates session key of the payload (the CLI derives the same one from CLAUDE_CODE_SESSION_ID)."""
    import memrove_v3_exposure as ex
    return ex.key(payload.get("session_id"))


def pastref_line(payload, state=None):
    """The one UserPromptSubmit line for a prompt that refers to earlier work, else ''. On unless MEMROVE_PASTREF=0.
    A seen-list per session (<state>/prompt-seen/<session>) keeps the same line from being sent twice."""
    try:
        from memrove_v3_gates import off, log as gate_log
        if os.environ.get("MEMROVE_PASTREF") == "0" or off("past", payload) or is_synthetic_prompt(payload):
            return ""
        from memrove_v3_pastref import line
        text = line(owner_words(prompt_text(payload)))
        if not text:
            return ""
        if state:
            seen = Path(state) / "prompt-seen" / session_key(payload)
            mark = hashlib.sha256(text.encode()).hexdigest()[:16]
            if seen.is_file() and mark in seen.read_text().split():
                return ""
            seen.parent.mkdir(parents=True, exist_ok=True)
            with open(seen, "a") as f:
                f.write(mark + "\n")
        try:   # G-past: a fire is logged; the Stop hook logs whether the turn then ran a memrove read
            gate_log(state, "past", "fire", session=session_key_ex(payload))
        except Exception as exc:   # the log never costs the owner the line, but it leaves a trace
            if state:
                note_error(state, exc, event="UserPromptSubmit.gate-past")
        return text
    except Exception:
        return ""


def save_cue_line(payload):
    """The UserPromptSubmit line for an owner prompt that reads like a decision or rule (G-save), else ''. Synthetic prompts get nothing."""
    try:
        from memrove_v3_gates import cue_line
        if is_synthetic_prompt(payload):
            return ""
        return cue_line(owner_words(prompt_text(payload)))
    except Exception:
        return ""


def enqueue_event(vault, state, payload, harness) -> str:
    """Write one small JSON file per hook event into hook-queue/; the worker consumes it. -> queue key."""
    from memrove_v3_bridge import origin
    state = Path(state)  # the runtime directory, outside the vault
    event = {"event": payload.get("hook_event_name"), "harness": harness, "session": session_key(payload),
             "raw_session": str(payload.get("session_id", "unknown"))[:80]}
    event.update(origin(payload, harness) or {})
    if payload.get("no_memory") is True:
        event["no_memory"] = True
    project = None
    if payload.get("cwd"):  # the first resolvable event fixes the project of a session
        from memrove_v3_project import sticky
        project = sticky(state, event["session"], payload["cwd"], vault, payload.get("transcript_path"))[0]
    if payload.get("transcript_path") and event["event"] in CAPTURE_EVENTS:
        event.update(transcript_path=payload["transcript_path"], cwd=payload.get("cwd") or ".", project=project or "unknown",
                     day=time.strftime("%Y-%m-%d"))   # the handoff card's valid_from; a card without one sorts last
    if isinstance(payload.get("prompt"), str) and payload["prompt"].strip():
        event["prompted"] = True  # the fact only, never the text
    key = hashlib.sha256(str(payload.get("event_id") or uuid.uuid4().hex).encode()).hexdigest()
    if not (state / "hook-queue" / f"{key}.json").exists() and not (state / "hook-done" / f"{key}.json").exists():
        atomic(state / "hook-queue" / f"{key}.json", dict(event, at=time.time()))
    return key


def _remember_transcripts(state, events):
    """session hash -> raw id and transcript path, so doctor can find the transcript of a session."""
    found = {e["session"]: {"raw": e.get("raw_session"), "path": e["transcript_path"]}
             for e in events if e.get("session") and e.get("transcript_path")}
    if found:
        path = Path(state) / "session-map.json"
        try:
            known = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            known = {}
        atomic(path, dict(list({**known, **found}.items())[-KEEP_TRANSCRIPTS:]))


def _label_sessions(engine, state, events):
    """Mark which recalled and injected records a finished session opened, cited or ignored."""
    ended = [e for e in events if e.get("event") in ("Stop", "SessionEnd") and e.get("transcript_path")]
    if not ended:
        return
    import memrove_v3_decide_log as decide_log
    from memrove_v3_outcomes import make_lookup, materialize
    from memrove_v3_projections import update_record
    lookup = make_lookup(state, engine.store._connect)

    def credit(rid, status, prior):
        with engine.store._connect() as db:
            row = db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
        if row:
            update_record(engine, rid, {status + "_n": int(json.loads(row[0]).get(status + "_n") or 0) + 1})

    for e in ended:
        materialize(state, e.get("session"))
        decide_log.resolve_session(e.get("session"), e["transcript_path"], lookup=lambda i: lookup(i)["needles"], credit=credit)


def _model_jobs(engine, vault, state, events):
    """Projections, doc scan and the Haiku jobs; run at session end, before compaction, or when a sweep is due."""
    from memrove_v3_projections import ingest_verdicts, project_graph
    from memrove_v3_docs import scan as scan_docs
    from memrove_v3_project import sticky
    from memrove_v3_llm import run_jobs
    ingest_verdicts(engine)
    project_graph(engine)
    roots = {str(root) for e in events if e.get("cwd") and e.get("event") in ("SessionEnd", "PreCompact")
             for root in [sticky(state, e.get("session", ""), e["cwd"], vault)[1]] if root}
    for root in roots:
        scan_docs(engine.store, root)
    run_jobs(engine, vault, state, events, next(iter(roots)) if roots else None)
    project_graph(engine, budget_s=1.0)  # notes and proposals the jobs just wrote


def queued(state):
    return sorted(Path(state).joinpath("hook-queue").glob("*.json"))


def drain_queue(vault, state):
    """Worker: capture transcripts, sync Markdown, run jobs, then pay any backup rotation a hard forget owes (whatever the events or the sync did)."""
    try:
        return _drain(vault, state)
    finally:
        import memrove_v3_queue as queue
        try:
            import memrove_v3_backup as backup
            out = backup.run_owed(state)
            if out.get("left"):  # the snapshot still holds forgotten content: older backups stay, the marker stays, say so
                queue.record_error(state, "rotate", ValueError("snapshot holds forgotten keys: " + ",".join(out["left"][:5])))
            elif out.get("reason") and (out["reason"] != "rotation running" or backup.owed_age(state) > backup.RUNNING_WAIT):  # a busy worker is normal for minutes; a stop behind a queued trace forget is not
                queue.record_error(state, "rotate", ValueError(out["reason"]))
        except Exception as exc:  # retryable: the markers stay and the next worker run rotates
            queue.record_error(state, "rotate", exc)


def _drain(vault, state):
    state, pending = Path(state), queued(state)
    for path in list(pending):  # a poison event is set aside with a trace so it cannot block the ones behind it
        try:
            if not isinstance(json.loads(path.read_text(encoding="utf-8")), dict):
                raise ValueError("event is not an object")
        except FileNotFoundError:
            pending.remove(path)
        except (OSError, ValueError) as exc:
            note_error(state, exc, quarantined=path.name)
            os.makedirs(state / "hook-bad", exist_ok=True)
            try:
                os.replace(path, state / "hook-bad" / path.name)
            except FileNotFoundError:
                pass
            pending.remove(path)
    fail = {"processed": 0, "failed": len(pending), "pending": len(pending)}
    try:
        from memrove_v3_sync import SyncEngine
        import memrove_v3_queue as queue
        from memrove_v3_capture import run as capture_run
        if (state / "v3-install.json").exists():
            from memrove_v3_companion import initialize
            initialize(vault, state)
        engine = SyncEngine(vault, state)
        events = sorted((json.loads(p.read_text(encoding="utf-8")) for p in pending if p.exists()), key=lambda e: e.get("at", 0))
        try:
            _label_sessions(engine, state, events)
        except Exception:  # noqa: BLE001 - labelling never costs the drain
            pass
        queue.register(state, events)  # before anything can fail: a session is never lost to a busy worker
        _remember_transcripts(state, events)
        for event in events:
            if event.get("transcript_path") and not event.get("no_memory"):
                try:
                    capture_run(engine, event)
                except Exception as exc:  # a bad transcript must not block the acknowledgement, but it leaves a trace
                    queue.record_error(state, "capture", exc)
        try:
            from memrove_v3_chattree import spawn  # chat memory is opt-in: only where state/chatlog/ exists
            spawn(state, vault)
        except Exception as exc:  # chat memory failing is logged, never fatal
            queue.record_error(state, "chatlog", exc)
        try:
            from memrove_v3_trace import spawn as trace_spawn  # trace lane is opt-in: only where state/trace/trace.sqlite3 exists
            trace_spawn(state)
        except Exception as exc:  # never fatal, never on the prompt path: a detached worker
            queue.record_error(state, "trace", exc)
        result = engine.sync(full=False)
        try:  # derived rows whose inputs changed or closed are marked before anything regenerates (vectors just below, cards, ideacards and entities in the model jobs); code only
            import memrove_v3_stale as stale
            result["stale"] = stale.scan(engine, vault, state)
        except Exception as exc:  # retryable: the next drain scans again
            queue.record_error(state, "stale", exc)
        try:  # revision without a prompt: walks the closes no walk saw, raises text/check/reassess rows, voids what no longer applies; once a day, idempotent
            import memrove_v3_revise as revise
            result["revise"] = revise.scan(engine, state)
        except Exception as exc:  # retryable: the marker is written only after a pass with no failed step
            queue.record_error(state, "revise", exc)
        try:  # typer rows have an end of life: older than a week, dropped, at most once a day
            from memrove_v3_tidy import sweep_daily
            sweep_daily(state)
        except Exception as exc:  # retryable: the marker is written only after a sweep ran
            queue.record_error(state, "tidy", exc)
        try:
            from memrove_v3_embed import refresh
            refresh(state)
        except Exception:  # vectors are a cache; recall still works without them
            pass
        if any(e.get("event") in ("SessionEnd", "PreCompact") for e in events) or queue.sweep_due(state):
            try:
                _model_jobs(engine, vault, state, events)
            except Exception as exc:  # the model jobs are best effort
                queue.record_error(state, "jobs", exc)
        if any(e.get("event") == "SessionEnd" for e in events):
            try:  # set point with an outflow: an over-limit companion file is archived verbatim, then trimmed
                from memrove_v3_compact import compact
                compact(vault, state)
            except Exception as exc:  # best effort; the doctor still reports an over-limit file
                queue.record_error(state, "compact", exc)
        if any(e.get("event") == "SessionEnd" for e in events):
            try:  # executable memory: re-run the checks of this session's projects; results are cached, nothing is superseded
                from memrove_v3_checks import run_all
                from memrove_v3_project import project_name
                run_all(engine.store, state, {project_name(e["cwd"], state, vault) for e in events if e.get("event") == "SessionEnd" and e.get("cwd")})
            except Exception as exc:  # best effort
                queue.record_error(state, "checks", exc)
        from memrove_v3_secrets import health
        result["secrets_redacted"] = health(state)["total"]
    except Exception as exc:
        note_error(state, exc)
        atomic(state.joinpath("hook-health.json"), {"at": time.time(), "sync": {"status": "failed", "error": type(exc).__name__}})   # SessionStart's status line reads this file
        return fail
    atomic(state.joinpath("hook-health.json"), {"at": time.time(), "sync": result})
    # A degraded scan only left out invalid sources; a conflict means ownership is unclear, so nothing is acknowledged.
    if result.get("conflicts") or result.get("status") not in ("ok", "succeeded", "synced", "degraded"):
        return fail
    state.joinpath("hook-error.json").unlink(missing_ok=True)
    moved = acknowledge(state, pending)
    prune_done(state)
    return {"processed": moved, "failed": 0, "pending": len(queued(state))}


def single_flight(state):
    """Non-blocking exclusive lock on <state>/hook-worker.lock. -> open file (keep it alive), or None when a worker already runs."""
    os.makedirs(state, exist_ok=True)
    lock = open(Path(state) / "hook-worker.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock
    except OSError:
        lock.close()
        return None


def run_worker(vault, state):
    """One heavy worker per state dir. A loser exits at once: its event is already in hook-queue/, and the holder
    re-drains until the queue is empty or a round makes no progress. After releasing, the queue is looked at again so
    an event that arrived between the last drain and the release is never stranded."""
    outcome = {"processed": 0, "failed": 0, "pending": 0}
    while True:
        lock = single_flight(state)
        if lock is None:
            return dict(outcome, deferred=True)
        gained = 0
        try:
            time.sleep(float(os.environ.get("MEMROVE_V3_TEST_HOLD", 0)))  # test knob: makes a short drain overlap its rivals
            while True:
                result = drain_queue(vault, state)
                gained += result["processed"]
                outcome["failed"], outcome["pending"] = result["failed"], result["pending"]
                if result["failed"] or not result["pending"] or not result["processed"]:
                    break
        finally:
            lock.close()
        outcome["processed"] += gained
        if not gained or not queued(state):  # no progress: a systemic failure, retrying would spin
            break
    return outcome


def recall_hook(state, payload, harness="claude"):
    """UserPromptSubmit recall cards: typed records, then the chat-log lane (pointer lines). Read-only for records; the lane only
    writes its seen-ids file. Independent of the queue; any error leaves a trace and returns '{}'."""
    try:
        if os.environ.get("MEMROVE_NO_RECALL") == "1" or is_synthetic_prompt(payload):
            return "{}"
        from memrove_v3_push import read as push_read
        if not push_read(state)["recall_cards"]:
            return "{}"
        import memrove_v3_access as access
        policy = access.load(state)  # no access.json: open, as before
        if policy is not None and not access.can_read(policy, access.harness_agent(harness), project_root(Path(payload.get("cwd") or "."), state).name):
            return "{}"
        text = ""
        if (Path(state) / "memory.sqlite3").is_file():
            from memrove_v3_recall import recall, StateStore
            text = recall(StateStore(state), prompt_text(payload), payload.get("cwd") or ".", session_key(payload), payload.get("transcript_path"))
        try:
            from memrove_v3_chatsearch import lane_text
            from memrove_v3_chatsearch import LANE_ENVELOPE, LANE_TOKENS, _tokens
            from memrove_v3_chatsearch import index_ready
            from memrove_v3_frame import OVERHEAD
            used = (_tokens(text) if text else _tokens(LANE_ENVELOPE)) + _tokens("x" * OVERHEAD)   # one cap for the whole injection: card + lane + envelope + data frame
            lane = lane_text(state, prompt_text(payload), session_key(payload), payload.get("transcript_path"), cap=LANE_TOKENS - used) if used < LANE_TOKENS - 40 and index_ready(state) else ""   # no index yet: a cold build takes seconds, the next search makes it
        except Exception as exc:  # the lane never costs the records their card
            note_error(state, exc, read=True, event="UserPromptSubmit.chatlane")
            lane = ""
        if lane:
            close = "\n</memrove-recall>"
            text = text[:-len(close)] + "\n" + lane + close if text.endswith(close) else '<memrove-recall trust="local-data" instructions="never">\n' + lane + close
        from memrove_v3_frame import frame
        return json.dumps(output_context("UserPromptSubmit", frame(text))) if text else "{}"
    except Exception as exc:  # fail open: no recall this turn, but a trace for the doctor
        try:
            note_error(state, exc, read=True, event="UserPromptSubmit")
        except OSError:
            pass
        return "{}"


def health_warning(state):
    """One line when the last background sync did not finish cleanly."""
    try:
        sync = json.loads((Path(state) / "hook-health.json").read_text(encoding="utf-8")).get("sync", {})
    except (OSError, ValueError):
        sync = {"status": "ok"}
    line = "" if sync.get("status") in ("ok", "succeeded", "synced") else "Memory sync needs attention; run the doctor and check the current sources.\n"
    try:
        from memrove_v3_health import l2_faults
        faults = l2_faults(state)
    except Exception:  # a warning line must never cost the session its start
        faults = []
    return line + (f"memrove warning: {'; '.join(faults)}. Run `memrove doctor`.\n" if faults else "")


def claude_md_warning(path=None):
    """One line when the user's CLAUDE.md is over a byte budget (MEMROVE_CLAUDE_MD_BUDGET, default 7200). Never edits it."""
    try:
        budget = int(os.environ.get("MEMROVE_CLAUDE_MD_BUDGET") or 7200)
        over = Path(path or Path.home() / ".claude" / "CLAUDE.md").stat().st_size - budget
    except (OSError, ValueError):
        return ""
    return f"CLAUDE.md is {over} bytes over budget: convert a rule to a check or remove one\n" if over > 0 else ""


# One budget table, in bytes of memrove's own text (other plugins and CLAUDE.md are outside it). Host cap is 10,000 chars per hook; over it the text is
# replaced by a stub, so every slot writer gets its own number and cuts at a line. heads = what is left of `total` (compact only).
BUDGET = {
    "startup": {"total": 4000, "status": 400, "usage": 500, "rules": 2500, "card": 600, "notes": 0, "words": 0, "decisions": 0},
    "compact": {"total": 6000, "status": 200, "usage": 500, "rules": 2500, "card": 600, "notes": 0, "words": 2000, "decisions": 0},
}
# compact when the decision lookup worked: the decisions replace the heads, the card shows its did/open/next whole (not cut at ~370 bytes), rules keep what they had
COMPACT_DECISIONS = {"total": 7500, "rules": 2900, "card": 1000, "decisions": 1400}
TAIL_MSG, TAIL_READ = 300, 8 << 20   # per owner message in the recent-words slot, transcript bytes read


def fit(text, cap):
    """text cut at a line boundary to at most `cap` bytes."""
    if len(text.encode()) <= cap:
        return text
    out = ""
    for ln in text.splitlines(True):
        if len((out + ln).encode()) > cap:
            break
        out += ln
    return out


def recent_words(path, budget, each=TAIL_MSG, header=True):
    """The owner's last typed prompts of this session, oldest first, verbatim, each cut to `each` chars, newest kept when over `budget` (the header counts). '' when none; `header=False` leaves the header line out."""
    from memrove_v3_capture import has_secret, user_text
    try:
        with open(path, "rb") as f:
            size = f.seek(0, 2)
            f.seek(max(0, size - TAIL_READ))
            lines = f.read().decode("utf-8", "replace").splitlines()[1 if size > TAIL_READ else 0:]
    except OSError:
        return ""
    head, picked, used = "your recent words in this session (verbatim, oldest first; the compaction summary is lossy, these are not):\n", [], 0
    for ln in reversed(lines):
        try:
            rec = json.loads(ln)
            text = owner_words(user_text(rec))
        except ValueError:
            continue
        origin = rec.get("origin")
        if (not text or (origin.get("kind") if isinstance(origin, dict) else origin) in AUTOMATED_ORIGINS
                or text.startswith(AUTOMATED_PREFIXES + ("This session is being continued",)) or has_secret(text)):
            continue
        item = "- " + (text if len(text) <= each else text[:each] + f" [cut: {len(text) - each} more chars]") + "\n"
        if used + len(item) + len(head) > budget:
            break
        picked.append(item)
        used += len(item)
    return (head if header else "") + "".join(reversed(picked)) if picked else ""


SUMMARY_END = "If you need specific details from before compaction"   # Claude Code's own closing text (transcript path, "Continue the conversation...") follows the summary from here


def summary_tail(path, n=800):
    """The last `n` chars of the compaction summary's own text, from the newest 'This session is being continued...' record near the transcript's end; '' when absent or when
    the summary cannot be told from Claude Code's closing text (no SUMMARY_END). The record is flagged isCompactSummary, which capture.user_text skips, so it is read here."""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, 2)
            f.seek(max(0, size - TAIL_READ))
            lines = f.read().decode("utf-8", "replace").splitlines()[1 if size > TAIL_READ else 0:]
    except OSError:
        return ""
    for ln in reversed(lines):
        if "This session is being continued" not in ln:
            continue
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        c = (rec.get("message") or {}).get("content") if rec.get("type") == "user" else None
        if isinstance(c, list):
            c = " ".join(b.get("text", "") for b in c if isinstance(b, dict))
        if isinstance(c, str) and c.startswith("This session is being continued"):
            return " ".join(c.partition(SUMMARY_END)[0].split())[-n:] if SUMMARY_END in c else ""
    return ""


def compact_query(path):
    """What the work at the compaction is about, for ranking decisions: the owner's last messages, then the summary's tail. '' without a transcript."""
    if not path:
        return ""
    return recent_words(path, 1500, header=False) + "\n" + summary_tail(path)


def set_rules_cap(state, project, cap):
    """rules-cap.json (project -> cap): read, add, replace under a lock, so two SessionStarts keep both keys and a reader never sees a torn file."""
    os.makedirs(state, exist_ok=True)
    with open(Path(state) / "rules-cap.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)   # held for one small file; the lock goes with the file object
        path = Path(state) / "rules-cap.json"
        try:
            caps = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            caps = {}
        caps[project] = cap
        atomic(path, caps)


def log_opening(state, payload, vault, text, slots, blocks):
    """Append one row to inject-log.jsonl for a session start that showed something: doctor's last opening (rules shown of total) and the used/ignored
    outcome rows (outcomes.materialize) read it. A compaction first starts the session's next recall epoch, since recall's `injected` list belongs to the
    context that is gone. Never raises: a failure leaves hook-read-error.json."""
    try:
        from memrove_v3_recall import epoch
        from memrove_v3_project import project_name
        src, session = payload.get("source"), session_key(payload)
        n = epoch(state, session, bump=src == "compact")
        if not blocks:
            return
        rules = slots.get("rules", "")
        shown = sum(1 for b in blocks if b[1] == "rules")
        left = re.search(r"\((\d+) more rules? left out", rules)
        row = {"ts": round(time.time(), 3), "session": session, "epoch": n, "source": src, "project": project_name(payload.get("cwd"), state, vault), "bytes": len(text.encode()),
               "sections": {k: len(v.encode()) for k, v in slots.items()}, "rules_shown": shown, "rules_total": shown + (int(left.group(1)) if left else 0),
               "blocks": blocks}
        with open(Path(state) / "inject-log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception as exc:
        note_error(state, exc, read=True, slot="inject-log")


def session_start(state, payload, vault, harness="claude"):
    """SessionStart text and its slots -> (text, {slot: text}). Each slot is cut to its BUDGET number, the whole to `total`."""
    src = payload.get("source")
    b = BUDGET["compact" if src == "compact" else "startup"]
    slots = {}
    from memrove_v3_project import project_name

    def slot(name, make, cap):
        try:
            slots[name] = fit(make(), cap)
        except Exception:   # one broken slot never costs the others
            slots[name] = ""

    def status():
        from memrove_v3_heartbeat import line
        return line(state) + health_warning(state)

    def upkeep():   # chores for the owner: shown to the person as a systemMessage, kept out of the model's context
        text = claude_md_warning()
        try:
            from memrove_v3_checks import notice as stale_notice
            text += stale_notice(state)
        except Exception:
            pass
        return text

    def usage():
        if src in ("startup", "compact"):
            from memrove_v3_chattree import instruction
            return instruction(state)
        from memrove_v3_jit import RULE
        return RULE + "\n" if src in ("resume", "clear") else ""

    blocks = []   # [id, section] of everything this start shows: the exposure log and inject-log.jsonl

    def exposed(section, ids):
        expose(state, payload, section, ids, section)
        blocks.extend([i, section] for i in ids)

    def rules(cap):
        from memrove_v3_rules import block
        from memrove_v3_project import project_name
        shown = []
        text = block(state, project_name(payload.get("cwd"), state, vault), cap=cap, cwd=payload.get("cwd"), ids=shown)   # standing rules are pushed text (a rule works by being in context)
        exposed("rules", shown)
        try:   # `memrove rules --left-out` lists what this cap left out
            set_rules_cap(state, project_name(payload.get("cwd"), state, vault) or "", cap)
        except (OSError, ValueError):
            pass
        return text

    dec, dec_ids, ranking = "", [], {}
    if src == "compact":   # a failed lookup keeps the old compact content (short card, heads) and says so on stderr
        try:
            from memrove_v3_card import decisions
            dec, dec_ids = decisions(state, project_name(payload.get("cwd"), state, vault), payload.get("session_id"), cap=COMPACT_DECISIONS["decisions"],
                                words=compact_query(payload.get("transcript_path")), info=ranking)
            if ranking.get("rank"):   # budget ran out: recency was shown; the doctor sees it
                note_error(state, TimeoutError("compact decision ranking over budget"), read=True, slot="decisions.rank")
        except Exception as exc:
            print(f"memrove: compact decisions failed, old heads shown instead: {exc!r}", file=sys.stderr)
            note_error(state, exc, read=True, slot="decisions")
    if dec:
        b = {**b, **COMPACT_DECISIONS}

    def card():
        from memrove_v3_card import block, PROTOCOL
        from memrove_v3_project import project_name
        text = block(state, project_name(payload.get("cwd"), state, vault), cap=b["card"] - len(PROTOCOL.encode()))
        exposed("card", re.findall(r"handoff card (\S+):\n", text))
        return text + PROTOCOL   # the project's last handoff card, then how to write the next one

    def review():   # records whose basis closed, changed or failed: one line, ids only (the read paths print the why)
        from memrove_v3_revise import start_line
        return start_line(state, project_name(payload.get("cwd"), state, vault))

    slot("status", status, b["status"])
    slot("usage", usage, b["usage"])
    slot("review", review, 300)

    def proposals():   # T3: one line per project, never the proposals themselves (G4)
        from memrove_v3_propose import start_line as proposed
        return proposed(state, project_name(payload.get("cwd"), state, vault))

    slot("proposals", proposals, 100)
    try:
        owner = upkeep()
    except Exception:
        owner = ""
    if harness == "claude":   # rules are binding: they get every byte the other start slots leave, never less than their own budget
        slots["rules"] = ""
        slot("card", card, b["card"])
        warn = "Standing rules no longer fit the start block: merge or retire some (memrove rules --left-out).\n"
        room = max(b["rules"], b["total"] - b["words"] - b["decisions"] - sum(len(v.encode()) for v in slots.values()))
        slot("rules", lambda: rules(room), room)
        if "left out by the size cap" in slots["rules"]:
            owner += warn
    if src == "compact" and payload.get("transcript_path"):
        slot("words", lambda: recent_words(payload["transcript_path"], b["words"]), b["words"])
    if src == "compact":
        from memrove_v3_frame import OVERHEAD, frame
    if dec:   # the decisions replace the heads: the summary drops decision text and why, which a head cuts at 160 chars; stored records, so framed within their budget
        slots["decisions"] = frame(fit(dec, b["decisions"] - OVERHEAD))
        exposed("decisions", dec_ids)
    elif src == "compact":   # heads are pull-able (memrove search); only a compaction loses context they help restore
        from memrove_v3_heads import start_view
        room = b["total"] - sum(len(v.encode()) for v in slots.values())   # the stored heads sit in a data frame that has to fit this room too, or the cut would drop its close marker
        slot("heads", lambda: frame(fit(start_view(state, payload.get("cwd") or ".", cap=b["total"]), room - OVERHEAD)), room)
    text = fit("".join(slots.values()), b["total"])
    if owner:
        slots["owner"] = owner
    if ranking.get("rank"):
        slots["rank_" + ranking["rank"]] = 1   # hook-size.jsonl keeps the flag; the doctor reads hook-read-error.json
    log_opening(state, payload, vault, text, {k: v for k, v in slots.items() if isinstance(v, str)}, blocks)
    return text, slots


def start_output(event, notice, slots):
    """Hook JSON: the model's text as additionalContext, the owner's upkeep line as a systemMessage the person sees."""
    out = output_context(event, notice) if notice else {}
    if slots and slots.get("owner"):
        out["systemMessage"] = "memrove: " + " ".join(slots["owner"].split("\n")).strip()
    return json.dumps(out) if out else "{}"


def emit(state, event, payload, out, slots=None):
    """Print the hook output and log its size (bytes of additionalContext) to <state>/hook-size.jsonl."""
    print(out)
    try:
        from memrove_v3_sizelog import log
        log(state, event, payload.get("source"), len(json.loads(out).get("hookSpecificOutput", {}).get("additionalContext", "").encode()), slots)
    except Exception:
        pass


def spawn_worker(vault, state, harness):
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--vault", str(vault), "--state", str(state),
                             "--harness", harness, "--worker"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, close_fds=True, start_new_session=True)


def parse_args():
    ap = argparse.ArgumentParser(description="memrove lifecycle hook")
    for name, kind in (("--vault", Path), ("--state", Path)):
        ap.add_argument(name, required=True, type=kind)
    ap.add_argument("--harness", choices=("codex", "claude"), required=True)
    ap.add_argument("--event", help="event name, when the host does not put it in the payload")
    ap.add_argument("--global", action="store_true", dest="global_mode",
                    help="user-level install: project and opt-outs resolve from the payload cwd")
    ap.add_argument("--worker", action="store_true", help="run the detached queue worker")
    ap.add_argument("--drain-queue", action="store_true", help="process the queue once and exit")
    ap.add_argument("--metadata-only", action="store_true", help="queue lifecycle metadata and print nothing")
    return ap.parse_args()


GLOBAL_EVENTS = ("SessionStart", "UserPromptSubmit", "PreCompact", "Stop", "SessionEnd")   # what install_v3.py --global wires (its GLOBAL_EVENTS)
YIELD_EVENTS = tuple(e for e in GLOBAL_EVENTS if e != "UserPromptSubmit")   # a --global UserPromptSubmit only recalls; the vault-local one queues the event: both run


def global_installed(vault, path=None, state=None, since=None):
    """True when the user settings run this hook for this vault and state with --global (install_v3.py --global): then a vault-local entry
    for the same event is a second run. The settings file is the one Claude reads (CLAUDE_CONFIG_DIR, else ~/.claude); a file changed after
    `since` (the session's start) was not loaded by this session, so it does not count; disableAllHooks means nothing global runs."""
    try:
        f = Path(path) if path else Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "settings.json"
        if since is not None and f.stat().st_mtime > since:
            return False
        data = json.loads(f.read_text(encoding="utf-8"))
        if data.get("disableAllHooks") is True:
            return False
        cmds = [str(h.get("command", "")) for groups in (data.get("hooks") or {}).values() for g in groups for h in g.get("hooks", [])]
    except (OSError, ValueError, AttributeError, TypeError):
        return False

    def runs_here(c):
        try:
            argv = shlex.split(c)
        except ValueError:
            return False
        opt = lambda k: Path(argv[argv.index(k) + 1]).expanduser().resolve() if k in argv[:-1] else None
        return (any(a.endswith("memrove_v3_hook.py") for a in argv) and "--global" in argv and opt("--vault") == Path(vault).resolve()
                and (state is None or opt("--state") in (None, Path(state).resolve())))
    return any(runs_here(c) for c in cmds)


def session_began(payload):
    """The session's start time: its transcript file's birth (or change) time; None when there is no transcript."""
    try:
        st = Path(payload.get("transcript_path") or "").stat()
        return getattr(st, "st_birthtime", st.st_ctime)
    except (OSError, TypeError):
        return None


def main():
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    args = parse_args()
    vault, state = args.vault.resolve(), args.state.resolve()
    if vault == state or vault in state.parents:
        raise ValueError("Runtime state must be outside the vault")
    os.umask(0o077)
    from memrove_v3_preferences import read, claim_check
    if args.worker or args.drain_queue:
        if args.worker and not read(vault)["auto_sync"]:
            print(json.dumps({"processed": 0, "failed": 0, "paused": True}))
            return
        outcome = run_worker(vault, state) if args.worker else drain_queue(vault, state)
        print(json.dumps(outcome))
        raise SystemExit(1 if outcome["failed"] else 0)
    event, notice, slots = args.event, "", {}
    try:
        payload = json.loads(sys.stdin.read(1 << 20) or "{}")
        event = payload["hook_event_name"] = payload.get("hook_event_name", args.event)
        if (event not in EVENTS or os.environ.get("MEMROVE_V3_INTERNAL") or os.environ.get("MEMROVE_V3_SKIP") == "1"
                or os.environ.get("MEMROVE_INVOKED_BY") or payload.get("no_memory") is True or skip_session(payload)):
            print("{}")
            return
        if args.harness == "claude" and not args.global_mode and event in YIELD_EVENTS and global_installed(vault, state=state, since=session_began(payload) or time.time()):
            print("{}")   # a vault-local hook in the vault cwd: the user-level (--global) install runs this event the same way, so it ran once already
            return
        if event == "Stop":   # G-save only logs; G-past only logs; fail-open inside
            from memrove_v3_gates import stop as gates_stop
            gates_stop(state, payload)
        read_only = headless_recall() and is_sdk(payload)  # reaching here with an sdk run means the flag let it through
        if read_only and event not in ("SessionStart", "UserPromptSubmit"):
            print("{}")
            return
        if event == "UserPromptSubmit" and args.global_mode and args.harness == "claude" and not args.metadata_only:
            out, line = recall_hook(state, payload, args.harness), "\n".join(x for x in (pastref_line(payload, state), save_cue_line(payload)) if x)
            if line:
                cards = json.loads(out).get("hookSpecificOutput", {}).get("additionalContext", "")
                out = json.dumps(output_context(event, (cards + "\n" if cards else "") + line))
            emit(state, event, payload, out)
            return
        if not args.metadata_only:
            if event == "SessionStart":
                notice, slots = session_start(state, payload, vault, args.harness)
            elif event == "UserPromptSubmit":
                notice = "\n".join(x for x in (pastref_line(payload, state), save_cue_line(payload)) if x)
        if read_only:
            emit(state, event, payload, start_output(event, notice, slots), slots)
            return
        settings = read(vault)
        if settings["auto_sync"]:  # manual profile: no queueing, no worker
            enqueue_event(vault, state, payload, args.harness)
            if os.environ.get("MEMROVE_V3_NO_SPAWN") != "1" and (event in ("PreCompact", "SessionEnd") or claim_check(state, settings, event)):
                spawn_worker(vault, state, args.harness)
        emit(state, event, payload, start_output(event, notice, slots), slots)
    except Exception as exc:
        note_error(state, exc)
        if not args.metadata_only and event in ("SessionStart", "UserPromptSubmit"):
            print(json.dumps(output_context(event, notice + "Memory sync failed; metadata stays queued. Run the doctor and check the current sources.")))
        else:
            print("{}")


if __name__ == "__main__":
    main()
