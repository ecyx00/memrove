"""Push observability for the session opening: one warning line, shown only when something is wrong; doctor shows the same signals in full.

Signals: J2 windows pending or quarantined, daily J2 cap near its limit, the last hook error, title-only context, rules not fully visible.
Everything here is best-effort and read-only: a health check must never cost the session its context.
"""
import json
from pathlib import Path
import time

CAP_WARN = .8  # share of the daily J2 cap
STALE_DAYS = 7  # a last opening older than this is shown, not trusted


def _json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def j2_state(state):
    """The J2 queue's own status (memrove_v3_queue.status); last_error is kept only when it is newer than the last success."""
    from memrove_v3_queue import status
    st = status(state)
    err = st.get("last_error")
    if err and (st.get("last_ok") or 0) >= (err.get("at") or 0):
        err = None
    return dict(st, last_error=err)


def l2_faults(state, deep=False):
    """Faults of the cascade's EG2 daemon (L2), [] when the cascade is off or healthy. Cheap (config, a file test, l2-status.json from the embed job)
    so the session start can show it; deep=True (doctor only) also runs the daemon python against mlx and makes one real embed call."""
    from memrove_v3_hybrid import config
    cfg = config(state)
    if not cfg.get("cascade"):
        return []
    py = cfg.get("daemon_python")
    if py and not Path(py).is_file():
        return [f"L2 daemon python missing: {py} (recall falls back to the static model; fix daemon_python in recall-config.json)"]
    out = []
    err = _json(Path(state) / "l2-status.json", {}).get("error")
    if err:
        out.append(f"L2 vectors not built: {err}")
    if deep:
        import subprocess
        import sys
        try:
            r = subprocess.run([py or sys.executable, "-c", "import mlx.core"], capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return out + [f"L2 daemon python cannot run: {type(exc).__name__}"]
        if r.returncode:
            return out + [f"L2 daemon python cannot import mlx ({py or sys.executable})"]
        import memrove_v3_embed as emb
        try:
            if emb.ensure_daemon(py, cfg.get("daemon_idle", 600)):
                emb.DaemonEmbedder(timeout=60).embed_query(["doctor check"])
            else:
                out.append("L2 daemon does not start")
        except OSError:
            out.append("L2 embed call failed (weights missing or the model does not load)")
    return out


def signals(state, title_only=(), rules_total=0, rules_shown=0):
    """-> [short fault descriptions]; empty when everything is fine."""
    out = []
    try:
        out += l2_faults(state)
    except Exception:
        pass
    try:
        j = j2_state(state)
        if j["quarantined"]:
            out.append(f"J2: {j['quarantined']} window(s) quarantined")
        if j["pending"]:
            out.append(f"J2: {j['pending']} session(s) not yet summarized")
        by = j.get("by_job") or {}
        used = ", ".join(f"{k} {v}" for k, v in sorted(by.items(), key=lambda kv: -kv[1]))
        if j["pending"] and j["cap_used"] >= j["cap"]:
            out.append(f"J2 starved: cap spent ({used}) with {j['pending']} session(s) waiting")
        elif j["cap_hit_today"] or j["cap_used"] >= j["cap"] * CAP_WARN:
            out.append(f"daily LLM cap {j['cap_used']}/{j['cap']} ({used})")
        if j["last_error"]:
            e = j["last_error"]
            out.append(f"{'J2' if e.get('where') == 'j2' else 'LLM'} last error at {e.get('where')}: {e.get('error')}")
        err = _json(Path(state) / "hook-error.json", {})
        if err.get("error"):
            out.append(f"last hook error: {err['error']}")
        err = _json(Path(state) / "hook-read-error.json", {})   # read side (recall, session start): shown for a day, no effect on the worker cadence
        if err.get("error") and time.time() - (err.get("at") or 0) < 86400:
            out.append(f"last read-side hook error: {err['error']} ({err.get('slot') or err.get('event') or '?'})")
    except Exception:
        pass
    if title_only:
        out.append("title-only context (" + ", ".join(title_only) + ")")
    if rules_shown < rules_total:
        out.append(f"rules not fully visible ({rules_shown}/{rules_total}; `memrove search rule`)")
    return out


def line(sigs):
    return ("memrove warning: " + "; ".join(sigs) + ". Run `memrove doctor`.\n") if sigs else ""


def report(state):
    """Doctor view: the signals, the J2 state, and the last opening's per-section byte counts (from inject-log, written by the SessionStart hook).
    A last opening older than STALE_DAYS is not a verdict on today's rules cap: it is shown as stale and leaves the signals alone."""
    state = Path(state)
    last = {}
    try:
        for ln in (state / "inject-log.jsonl").read_text(encoding="utf-8").splitlines()[-50:]:
            e = json.loads(ln)
            if e.get("source") in ("startup", "clear") and "sections" in e:
                last = e
    except (OSError, ValueError):
        pass
    age = (time.time() - (last.get("ts") or 0)) / 86400 if last else 0
    stale = age > STALE_DAYS
    shown = {} if stale else last
    sigs = signals(state, shown.get("title_only", ()), shown.get("rules_total", 0), shown.get("rules_shown", 0))
    try:
        deep = l2_faults(state, deep=True)
    except Exception as exc:  # not silent: a broken check is itself a finding
        deep = [f"L2 check failed: {type(exc).__name__}: {exc}"]
    sigs += [f for f in deep if f not in sigs]
    return {"signals": sigs,
            "j2": j2_state(state), "last_opening": {k: last.get(k) for k in ("source", "bytes", "sections", "rules_total", "rules_shown", "title_only")} if last else None,
            **({"last_opening_stale_days": round(age)} if stale else {})}


HOOK_EVENTS = ("SessionStart", "UserPromptSubmit", "PreCompact", "Stop", "SessionEnd")
# Must equal scripts/install_v3.JIT_EVENTS minus timeouts (tests/v3_hook_read_state_test.py compares them).
JIT_WIRED = (("SubagentStart", None), ("PreToolUse", "AskUserQuestion"), ("PreToolUse", "Bash|Agent|Monitor|Write"), ("PostToolUse", "Write|Edit|MultiEdit"))


def wiring(vault, home=None):
    """Doctor view of the hook wiring in the settings files that apply in the vault directory (home .claude/settings*.json and the vault's own):
    `double` = hook events wired in more than one file (both fire, two injections and two queue events), `missing_jit` = installer JIT entries no file has.
    Read-only; the fix is the installer's (one place, `--global` only)."""
    home, vault = Path(home or Path.home()), Path(vault)
    files = [home / ".claude" / n for n in ("settings.json", "settings.local.json")] + [vault / ".claude" / n for n in ("settings.json", "settings.local.json")]
    where, jit = {}, set()
    for f in dict.fromkeys(p.resolve() for p in files):
        for event, groups in (_json(f, {}).get("hooks") or {}).items():
            for g in groups:
                for h in g.get("hooks", []):
                    cmd = h.get("command", "")
                    if "memrove_v3_hook.py" in cmd:
                        where.setdefault(event, []).append(str(f))
                    if "memrove_v3_jit.py" in cmd:
                        jit.add((event, g.get("matcher")))
    return {"double": {e: fs for e, fs in where.items() if len(fs) > 1},
            "missing_jit": [{"event": e, "matcher": m} for e, m in JIT_WIRED if (e, m) not in jit]}
