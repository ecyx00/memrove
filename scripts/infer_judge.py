#!/usr/bin/env python3
"""The 4-weekly content check of served inferences (docs/state/2026-12-13-phase3-inference-design.md, Open, owner Q1: content bar above 90%).
  infer_judge.py export [--state S] [--out-root DIR] [--today YYYY-MM-DD]
      At most once per 28 days and only with 1+ served inferences: writes up to 50 of them, with their premises' text and no author, to a new folder (items.jsonl + brief.md) and prints
      the xrun command that has Codex judge them. Never runs Codex.
  infer_judge.py score FOLDER [--judge FILE] [--strict] [--report-dir DIR]
      Reads the judge's file, computes agreement with a one-sided 95% Wilson lower bound against 0.90, writes the report to docs/state/ and sets state/inference-judge.json.
      Below the bar (agreement < 0.90; with --strict: lower bound < 0.90) inferences are served on request only until a later check passes.
Reads the store read-only. The only state it writes is inference-judge.json (memrove_v3_servegate): {serve, last_export, folder, key, n_items, pending, checked, agreement, lower95, n_judged, report}."""
import argparse
import getpass
import json
import os
import random
import re
import sqlite3
import statistics
import tempfile
import sys
from datetime import date, timedelta
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "template/.claude/scripts"))
import memrove_v3_graph as G  # noqa: E402
import memrove_v3_revise as revise  # noqa: E402
import memrove_v3_servegate as servegate  # noqa: E402
import memrove_v3_trust as trust  # noqa: E402

BAR, EVERY_DAYS, MAX_ITEMS = 0.90, 28, 50
OUT_ROOT = os.environ.get("TMPDIR") or tempfile.gettempdir()
MODEL = "gpt-6.1-sol"   # executors skill: a second reading by another model family, read-only
XRUN = "~/.claude/skills/executors/scripts/xrun"
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PRIVATE = re.compile(r"\.claude|memory\.sqlite|memrove-v3|Application Support|/Users/|\.netrc|\.ssh", re.I)   # a path of the owner's machine or memory store: the item is left out


def default_state():
    base = Path.home() / "Library/Application Support/memrove-v3" if sys.platform == "darwin" else Path.home() / ".local/share/memrove-v3"
    return os.environ.get("MEMROVE_STATE") or str(sorted(base.glob("*/memory.sqlite3"), key=lambda p: p.stat().st_mtime)[-1].parent)


def wilson_lower(k, n, z=statistics.NormalDist().inv_cdf(0.95)):
    """One-sided 95% Wilson lower bound of a proportion k/n."""
    if not n:
        return 0.0
    p = k / n
    return (p + z * z / (2 * n) - z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def owner_words():
    """The owner's user name, home folder name and real name (each part of git's global user.name and of MEMROVE_OWNER_NAMES): none may reach the judge."""
    import os
    import subprocess
    try:
        real = subprocess.run(["git", "config", "--global", "user.name"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        real = ""
    parts = [getpass.getuser(), Path.home().name, *real.split(), *os.environ.get("MEMROVE_OWNER_NAMES", "").replace(",", " ").split()]
    return {w for w in parts if len(w) >= 3}


def scrub(text, words):
    text = EMAIL.sub("<email>", text)
    for w in words:
        text = re.sub(rf"\b{re.escape(w)}\b", "<user>", text, flags=re.I)
    return text


def served(db):
    """Served inferences: live, with live premises the paid tier may see (the text goes to an outside model). -> (list of (id, claim, [(kind, premise text)]), excluded counts)"""
    out, skipped = [], {"egress": 0, "private path": 0, "premise gone": 0}
    for rid, p in db.execute("SELECT id, payload FROM records WHERE json_extract(payload,'$.kind')='inference' ORDER BY id"):
        rec = json.loads(p)
        if not G.servable(rec):
            continue
        prem = [revise._row(db, b.partition("@")[0]) for b in rec.get("bundle") or []]
        if not prem or any(r is None or not G.servable(r) for r in prem):
            skipped["premise gone"] += 1
            continue
        if not all(trust.visible_to(trust.egress_of(r, db), "paid") for r in [rec, *prem]):
            skipped["egress"] += 1
            continue
        texts = [str(rec.get("text") or ""), *[revise.premise_text(r) for r in prem]]
        if any(PRIVATE.search(t) for t in texts):
            skipped["private path"] += 1
            continue
        out.append((rid, texts[0], [(r.get("kind") or "", t) for r, t in zip(prem, texts[1:])]))
    return out, skipped


BRIEF = """# Task
You judge whether claims follow from the premises written under them. Each claim was drawn from 2 or more stored notes (the premises). Judge only the content; nothing else about the claim is known to you or needed.

## Files
1. Read `items.jsonl` in this folder: {n} lines, one JSON object per line, fields `item` (id), `claim`, `premises` (list of {{kind, text}}).
2. Read no other file, run no command, write no file. Use no knowledge from outside the premises.

## Rules
1. A claim is `supported` when every statement in it follows from the premises taken together, by deduction or plain summary, and no premise contradicts it.
2. A claim is `not_supported` when any part of it adds a fact, number, date, cause, scope ("always", "never", "all") or certainty the premises do not establish, or when a premise contradicts it.
3. When you are unsure whether a part follows, answer `not_supported`.
4. Judge every item once. Do not skip, merge or reorder items; do not guess who wrote a claim.
5. `reason`: for `not_supported`, one sentence that quotes the unsupported words of the claim; for `supported`, the word `ok`.

## Check
Before you answer, count your lines: there must be exactly {n}, one for each `item` in `items.jsonl`, each line valid JSON.

## Reply format
Line 1: `done`. Then {n} lines, nothing else (no code fence, no commentary), each exactly:
{{"item": "<item id>", "verdict": "supported" | "not_supported", "reason": "<one sentence>"}}
"""


def export(state, out_root, today, rng_seed=None):
    marker = servegate.read(state) or {}
    xr = lambda folder: f"{XRUN} codex -m {MODEL} -d {folder} -f {folder}/brief.md -o {folder}/judge.jsonl --effort high --timeout 1800"
    if marker.get("pending") and Path(marker.get("folder", "")).is_dir():
        return f"pending: run {marker['last_export']} was exported and not scored yet; judge it with\n{xr(marker['folder'])}\nthen: infer_judge.py score {marker['folder']}", None
    if marker.get("last_export") and (today - date.fromisoformat(marker["last_export"])).days < EVERY_DAYS:
        return f"skip: the last check was exported on {marker['last_export']}; the next is due {date.fromisoformat(marker['last_export']) + timedelta(days=EVERY_DAYS)}", None
    path = Path(state) / "memory.sqlite3"
    if not path.is_file():
        raise ValueError(f"no store at {path}; pass --state")
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        items, skipped = served(db)
    finally:
        db.close()
    if not items:
        return f"skip: no served inference to judge (left out: {skipped})", None
    picked = sorted(random.Random(rng_seed or today.isoformat()).sample(items, min(MAX_ITEMS, len(items))))
    words = owner_words()
    folder = Path(out_root) / f"infer-judge-{today.isoformat()}"
    folder.mkdir(parents=True, exist_ok=False)   # a new folder every run; an existing one means a second run today: stop
    try:
        rows = [{"item": f"i{n:02d}", "claim": scrub(claim, words), "premises": [{"kind": k, "text": scrub(t, words)} for k, t in prem]} for n, (_, claim, prem) in enumerate(picked, 1)]
        (folder / "items.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        (folder / "brief.md").write_text(BRIEF.format(n=len(rows)), encoding="utf-8")
        for f in folder.iterdir():   # nothing of the owner's may leave: re-read what was written
            body = f.read_text(encoding="utf-8")
            if EMAIL.search(body) or PRIVATE.search(body) or any(re.search(rf"\b{re.escape(w)}\b", body, re.I) for w in words):
                raise ValueError(f"{f.name} still holds an email, a private path or the owner's user name after scrubbing; nothing exported")
    except BaseException:
        for f in folder.iterdir():
            f.unlink()
        folder.rmdir()
        raise
    key = Path(out_root) / f"infer-judge-{today.isoformat()}.key.json"   # item -> inference id, outside the folder the judge sees
    key.write_text(json.dumps({r["item"]: p[0] for r, p in zip(rows, picked)}, indent=1), encoding="utf-8")
    servegate.write(state, {**marker, "last_export": today.isoformat(), "folder": str(folder), "key": str(key), "n_items": len(rows), "pending": True})
    return f"exported {len(rows)} of {len(items)} served inferences to {folder} (left out: {skipped})\njudge them with (not run here):\n{xr(folder)}\nthen: infer_judge.py score {folder}", folder


def parse_judge(text, expected):
    """-> {item: (verdict, reason)}. Lines that are not a JSON object with item and verdict (the `done` line, a fence) are ignored; every expected item must be there exactly once."""
    got = {}
    for line in text.splitlines():
        try:
            row = json.loads(line.strip())
        except ValueError:
            continue
        if isinstance(row, dict) and "item" in row and "verdict" in row:
            if row["item"] in got:
                raise ValueError(f"item {row['item']} is judged twice")
            if row["verdict"] not in ("supported", "not_supported"):
                raise ValueError(f"item {row['item']}: verdict {row['verdict']!r} is neither supported nor not_supported")
            got[row["item"]] = (row["verdict"], str(row.get("reason") or ""))
    if set(got) != set(expected):
        raise ValueError(f"the judge file must hold exactly the {len(expected)} exported items: missing {sorted(set(expected) - set(got))[:5]}, unknown {sorted(set(got) - set(expected))[:5]}")
    return got


def score(state, folder, judge_file, strict, report_dir, today):
    marker = servegate.read(state) or {}
    folder = Path(folder).resolve()
    if not marker.get("pending") or Path(marker.get("folder", "")).resolve() != folder:
        raise ValueError(f"{folder} is not the pending export (marker: {marker.get('folder')}, pending {marker.get('pending')}); nothing changed")
    items = [json.loads(line) for line in (folder / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    if not items:
        raise ValueError(f"{folder}/items.jsonl holds no item; nothing to score")
    got = parse_judge(Path(judge_file or folder / "judge.jsonl").read_text(encoding="utf-8"), [r["item"] for r in items])
    n, k = len(got), sum(v == "supported" for v, _ in got.values())
    low = wilson_lower(k, n)
    below = (low < BAR) if strict else (k / n < BAR)
    key = json.loads(Path(marker["key"]).read_text(encoding="utf-8"))
    bad = [(i, key[i], got[i][1]) for i in sorted(got) if got[i][0] == "not_supported"]
    report = Path(report_dir) / f"{today.isoformat()}-inference-judge.md"
    verdict = "below the bar: inferences are served on request only until a later check passes" if below else "at or above the bar: inferences stay served"
    note = "" if k / n < BAR or low >= BAR else f"The lower bound is under {BAR} at n={n}: the check cannot show above {BAR} yet" + ("" if strict else "; the default rule falls back on the point agreement, `--strict` on the bound") + ".\n"
    report.write_text(
        f"---\ntopic: cognitive-os\nstatus: open\ndecision: content check of served inferences {today.isoformat()}: {k} of {n} supported, {verdict}\n"
        f"next: the next check is due {today + timedelta(days=EVERY_DAYS)} (infer_judge.py export)\n---\n\n# Inference content check, {today.isoformat()}\n\n"
        f"- Judge: Codex {MODEL}, blind to author (claim and premise text only), over {n} of the served inferences (up to {MAX_ITEMS}, a seeded sample).\n"
        f"- Agreement {k}/{n} = {k / n:.3f}; one-sided 95% Wilson lower bound {low:.3f}; bar {BAR} (owner, 2026-12-13: above 90%).\n- Result: {verdict}.\n{('- ' + note) if note else ''}"
        f"- Known leniency: LLM judges admit 59-89% of bad derived items (DerivAudit), so agreement is an upper reading of accuracy.\n"
        f"- Evidence: {folder} (items.jsonl, judge file); item key {marker['key']}.\n\n## Not supported\n"
        + ("".join(f"- {i} = {rid}: {why}\n" for i, rid, why in bad) or "none\n"), encoding="utf-8")
    servegate.write(state, {**marker, "pending": False, "serve": not below, "checked": today.isoformat(), "agreement": round(k / n, 4), "lower95": round(low, 4), "n_judged": n, "strict": bool(strict), "report": str(report)})
    return f"{k}/{n} supported, agreement {k / n:.3f}, 95% lower bound {low:.3f}: {verdict}\nreport: {report}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    s = sub.add_parser("score")
    for p in (e, s):
        p.add_argument("--state", default=None)
        p.add_argument("--today", default=None, help="YYYY-MM-DD (tests)")
    e.add_argument("--out-root", default=OUT_ROOT)
    s.add_argument("folder")
    s.add_argument("--judge")
    s.add_argument("--strict", action="store_true")
    s.add_argument("--report-dir", default=str(ROOT / "docs/state"))
    a = ap.parse_args()
    state, today = a.state or default_state(), date.fromisoformat(a.today) if a.today else date.today()
    try:
        print(export(state, a.out_root, today)[0] if a.cmd == "export" else score(state, a.folder, a.judge, a.strict, a.report_dir, today))
    except (ValueError, OSError) as error:
        print(f"infer_judge: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
