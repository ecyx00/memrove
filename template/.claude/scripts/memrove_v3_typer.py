"""The edge typer: one job that gives the save-time `near` edges a type. OFF unless state/llm-config.json says graph_typer: true.
It writes edges only: never retires, replaces or edits a record (`supersedes` is not an answer it may give). Its edges carry origin `typed`, so an agent's or owner's edge
always outranks them, and the read path shows them as `?` lines. Queue: table typer_queue (own queue; the old linker's graph_seen and graph-pending.txt are not used).
Queue states: queued -> (typed edge written: row deleted) | (answered `none`: left) | (MAX_TRIES calls with no usable answer: left). A call that did not run
(disabled, over the daily cap, reserved, budget) leaves every row as it was: that is retryable, and nothing is counted."""
import json
import sys

import memrove_v3_graph as G

TYPES = ('rests_on', 'refines', 'contradicts', 'relates')   # never supersedes
MAX_TRIES = 3
BATCH = 8
CLIP = 320
NOT_RUN = ('disabled', 'budget', 'cap', 'reserved', 'usage-unreadable')
SYSTEM = ('You type links between records of a personal memory. Each PAIR has two records, A and B, found similar by text. For each pair answer with one type: '
          'rests_on (A builds on B), refines (A narrows or sharpens B), contradicts (A and B disagree), relates (same subject, none of those) or none (not really related). '
          'Give a short why (one sentence, in the records\' own terms). Never say one record replaces the other. '
          'Answer with JSON only: {"pairs":[{"n":<pair number>,"type":"...","why":"..."}]}.')


def enabled(state):
    import memrove_v3_queue as queue
    return queue.flag(state, 'graph_typer')


def queued(db, limit=BATCH):
    G.ensure(db)
    return db.execute("SELECT src, dst, tries FROM typer_queue WHERE state='queued' ORDER BY ts, src, dst LIMIT ?", (limit,)).fetchall()


def _text(db, rid):
    row = db.execute('SELECT payload FROM records WHERE id=?', (rid,)).fetchone()
    r = json.loads(row[0]) if row else {}
    return ' '.join(f"{r.get('title') or ''} {r.get('text') or ''}".split())[:CLIP]


def apply(db, pairs, answer):
    """Write the answers. -> (typed, left): edges written, rows that left the queue without one. Unknown or malformed items are skipped and counted as no answer."""
    got = {}
    for item in answer.get('pairs') if isinstance(answer, dict) and isinstance(answer.get('pairs'), list) else []:
        if isinstance(item, dict) and isinstance(item.get('n'), int) and 0 <= item['n'] < len(pairs):
            got[item['n']] = item
    typed = left = 0
    prov = G.provenance('job:typer', 'model', model='haiku', job='typer')
    for n, (src, dst, tries) in enumerate(pairs):
        if not db.execute("SELECT 1 FROM typer_queue WHERE src=? AND dst=? AND state='queued'", (src, dst)).fetchone() \
                or not all(db.execute('SELECT 1 FROM records WHERE id=?', (i,)).fetchone() for i in (src, dst)):
            continue   # the pair left the queue or a record was forgotten while the model ran (the model call is outside the transaction): write nothing
        item = got.get(n)
        kind, why = (item or {}).get('type'), ' '.join(str((item or {}).get('why') or '').split())
        if kind == 'none':   # the model sees no link: the near edge stays as coverage, the pair leaves the queue
            db.execute("UPDATE typer_queue SET state='left' WHERE src=? AND dst=?", (src, dst))
            left += 1
        elif kind in TYPES and why:
            res = G.type_edge(db, src, dst, kind, why, prov)   # kept: a higher origin already typed the pair; tombstoned: the pair was called unrelated meanwhile
            db.execute('DELETE FROM typer_queue WHERE (src=? AND dst=?) OR (src=? AND dst=?)', (src, dst, dst, src))
            typed += res in ('new', 'updated')
        else:   # no usable answer for this pair: counted, and asked again until MAX_TRIES
            db.execute("UPDATE typer_queue SET tries=tries+1, state=CASE WHEN tries+1>=? THEN 'left' ELSE state END WHERE src=? AND dst=?", (MAX_TRIES, src, dst))
            left += tries + 1 >= MAX_TRIES
    return typed, left


def run(engine, vault, state, limit=BATCH, budget=None, dry_run=False):
    """One batch. -> {'queued', 'asked', 'typed', 'left', 'stopped'}; stopped: off | empty | <llm status reason> | failed | ''. Never runs unless the switch is on."""
    import memrove_v3_llm as llm
    with engine.store._connect() as db:
        G.ensure(db)
        total = db.execute("SELECT count(*) FROM typer_queue WHERE state='queued'").fetchone()[0]
        res = {'queued': total, 'asked': 0, 'typed': 0, 'left': 0, 'stopped': ''}
        if not enabled(state):
            res['stopped'] = 'off'
            return res
        pairs = queued(db, limit)
        if not pairs:
            res['stopped'] = 'empty'
            return res
        payload = json.dumps({'pairs': [{'n': n, 'A': _text(db, s), 'B': _text(db, d)} for n, (s, d, _) in enumerate(pairs)]}, ensure_ascii=False)
    res['asked'] = len(pairs)
    if dry_run:
        res['stopped'] = 'dry-run'
        return res
    status = {}
    data = llm.call(state, vault, 'typer', payload, budget=budget, system=SYSTEM, status=status, meta={'pairs': len(pairs)})
    if data is None:
        res['stopped'] = status.get('reason') or 'failed'
        return res   # no answer at all (timeout, 429, 5xx, budget): an outage, so the pairs stay queued with their tries unchanged; only an answer without a usable item counts (apply)
    with engine.store._connect() as db:
        res['typed'], res['left'] = apply(db, pairs, data)
    return res


def main(argv, vault, state, open_engine):
    import argparse
    ap = argparse.ArgumentParser(prog='memrove graph typer', description='type the near edges with one Haiku call per batch; off unless llm-config.json has graph_typer: true')
    ap.add_argument('--limit', type=int, default=BATCH)
    ap.add_argument('--calls', type=int, default=1, help='own call budget for this run')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)
    res = run(open_engine(), vault, state, args.limit, {'left': args.calls, 'calls': 0, 'cost': 0.0}, args.dry_run)
    print(json.dumps(res))
    return 0 if res['stopped'] in ('', 'off', 'empty', 'dry-run') else 1
