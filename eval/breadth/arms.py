#!/usr/bin/env python3
"""Arms of the subject gate: `new` (round 3: strong tier of words + dense by RRF), `dense` (best window only), `words` (session BM25 only), top 40 each;
round 4: `card` (the strong tier decided by the Haiku subject cards: the query's subject is core in a window, most core windows first; memrove_v3_subcard.tier)
and `r3cut` (the control: `new` cut per query to the number of lines the `card` arm lists, so the two have the same length).

  arms.py eval --state STORE [--json OUT]        core/mention recall @10/@20/@40 and lines per query on the 32 dev questions (gold.jsonl + gate2.jsonl)
  arms.py pool --state STORE --out F.jsonl [--queries Q.jsonl] [--seed N]
        the union of the `card` and `new` arms' top 40 per query (`r3cut` is a prefix of `new`) as {qid, session, window (<= 600 chars), first} lines, shuffled, no arm names.
        Q.jsonl: one {"qid", "query"} per line; without it the dev questions are used.
Needs modeld (the query vector). Reads STORE only; run it on a clone."""
import argparse, json, random, sqlite3, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import subject_gate as sg   # noqa: E402  (also puts template/.claude/scripts on the path)
import memrove_v3_chatsearch as cs   # noqa: E402
import memrove_v3_subject as subject   # noqa: E402
import memrove_v3_subcard as subcard   # noqa: E402

ARMS = ("new", "dense", "words", "card", "r3cut")
POOL = ("card", "new")
CUTS = (10, 20, 40)


def dev():
    """-> [(qid, query, gold)] of the 32 dev questions."""
    queries = json.load(open(HERE / "queries.json"))
    out = []
    for name in ("gold.jsonl", "gate2.jsonl"):
        for g in map(json.loads, open(HERE / name)):
            qid = g.get("source_msg_id") or g["id"]
            out.append((qid, g.get("query") or queries[qid], g["gold"]))
    return out


def arm_of(state, q, ev, name):
    """-> (sessions, weak or folded count) of one arm; `card` and `r3cut` come as a pair, the control as long as the card arm's list."""
    if name in ("card", "r3cut"):
        t = subcard.tier(state, q, ev)
        top = [k for k, *_ in t["strong"]][:subject.LINES]
        return (top, t["folded"]) if name == "card" else (subject.arm(ev, "new", len(top))[0], t["folded"])
    return subject.arm(ev, name)


def evaluate(state, json_out=None):
    cs.sync(state)
    db = sqlite3.connect(f"file:{state}/chatlog/search.db?mode=ro", uri=True)
    tot, rows = {}, []
    for qid, q, gold in dev():
        segs = [(int(m[1]), int(m[2])) for x in gold if (m := sg.SEG.match(x["session"]))]
        lines = {s: db.execute("SELECT id, session FROM m WHERE src = 'claude' AND id BETWEEN ? AND ?", s).fetchall() for s in segs}
        ev = subject.evidence(state, q)
        row = {"qid": qid, "query": q}
        for a in ARMS:
            top, weak = arm_of(state, q, ev, a)
            row[a] = {"lines": len(top), "weak": weak}
            for lab in ("core", "mention"):
                gs = [x for x in gold if x["label"] == lab]
                for c in CUTS:
                    got = set(top[:c])
                    hit = sum(sg.recalled(state, x, got, lines[(int(m[1]), int(m[2]))] if (m := sg.SEG.match(x["session"])) else []) for x in gs)
                    row[a][f"{lab}@{c}"] = [hit, len(gs)]
                    t = tot.setdefault((a, f"{lab}@{c}"), [0, 0])
                    t[0] += hit
                    t[1] += len(gs)
            t = tot.setdefault((a, "lines"), [0, 0])
            t[0] += len(top)
            t[1] += 1
            t = tot.setdefault((a, "gold"), [0, 0])   # listed sessions that are in gold, core or mention: a lower bound of precision, gold is not exhaustive
            t[0] += sum(any(sg.recalled(state, x, {k}, lines[(int(m[1]), int(m[2]))] if (m := sg.SEG.match(x["session"])) else []) for x in gold) for k in top)
            t[1] += len(top)
            t = tot.setdefault((a, "coregold"), [0, 0])   # the same, core gold only
            t[0] += sum(any(x["label"] == "core" and sg.recalled(state, x, {k}, lines[(int(m[1]), int(m[2]))] if (m := sg.SEG.match(x["session"])) else []) for x in gold) for k in top)
            t[1] += len(top)
        rows.append(row)
    print("arm    lines/q  " + "  ".join(f"core@{c}" for c in CUTS) + "  " + "  ".join(f"mention@{c}" for c in CUTS) + "  precision lower bound (core or mention gold)  core-gold precision")
    for a in ARMS:
        f = lambda k: f"{100 * tot[a, k][0] / max(tot[a, k][1], 1):.1f}% ({tot[a, k][0]}/{tot[a, k][1]})"
        print(f"{a:6}{tot[a, 'lines'][0] / tot[a, 'lines'][1]:6.1f}   " + "  ".join(f(f"core@{c}") for c in CUTS) + "  " + "  ".join(f(f"mention@{c}") for c in CUTS) + f"  {100 * tot[a, 'gold'][0] / max(tot[a, 'gold'][1], 1):.1f}%  {100 * tot[a, 'coregold'][0] / max(tot[a, 'coregold'][1], 1):.1f}%")
    if json_out:
        Path(json_out).write_text(json.dumps(rows, ensure_ascii=False, indent=1))


def pool(state, out, queries=None, seed=0):
    """Union of the arms' top 40 per query -> shuffled JSONL of {qid, session, window, first}; nothing in a line says which arm listed it."""
    qs = [(r["qid"], r["query"]) for r in map(json.loads, open(queries))] if queries else [(a, b) for a, b, _ in dev()]
    cs.sync(state)
    rows, per = [], {}
    for qid, q in qs:
        ev = subject.evidence(state, q)
        keys = list(dict.fromkeys(k for a in POOL for k in arm_of(state, q, ev, a)[0]))
        info = subject._info(state, keys)
        per[qid] = 0
        for k in keys:
            if info[k]:
                win = subject.best_window(state, k, q, ev[2].get(k, ()))
                rows.append({"qid": qid, "session": k, "window": " ".join(cs.redact(win).split())[:600], "first": cs.redact(info[k][3])})
                per[qid] += 1
    random.Random(seed).shuffle(rows)
    Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(json.dumps({"pairs": len(rows), "per_query": per}, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("eval", "pool"))
    ap.add_argument("--state", required=True)
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--queries")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    evaluate(a.state, a.json) if a.cmd == "eval" else pool(a.state, a.out, a.queries, a.seed)
