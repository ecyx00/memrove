"""Serving gate of inferences (design Open, owner Q1): `scripts/infer_judge.py` writes state/inference-judge.json after the 4-weekly content check; a result below the 0.90 bar sets
`serve: false`, and read paths that offer inferences unasked (recall, search, card, subrecall: `infer.arrange`) then show none. On request (show, why, reason, infer) is unchanged.
No file = serving (nothing has been judged yet). A file that cannot be read fails closed: not served unasked, and `status` says why."""
import json
import os
from pathlib import Path

FILE = "inference-judge.json"


def path(state):
    return Path(state) / FILE


def read(state):
    """-> the marker dict, or None when there is no file. Raises ValueError (and OSError) for a file that exists and cannot be read as a JSON object."""
    try:
        data = json.loads(path(state).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(data, dict):
        raise ValueError(f"{FILE} is not a JSON object")
    return data


def serving(state):
    try:
        data = read(state)
    except (OSError, ValueError):
        return False
    return data is None or data.get("serve") is not False


def status(state):
    """One word for `memrove doctor`: what serves and why."""
    try:
        data = read(state)
    except (OSError, ValueError) as error:
        return f"on request only: {FILE} unreadable ({type(error).__name__}); fix or delete it"
    if data is None:
        return "served: no content check has run yet"
    state_word = "served" if data.get("serve") is not False else "on request only (the last content check was below the bar)"
    return f"{state_word}; last check {data.get('checked') or 'pending'}" + (f", agreement {data['agreement']} of n={data['n_judged']}, 95% lower bound {data['lower95']}" if data.get("checked") else "")


def write(state, data):
    """Atomic: a reader never sees half a file."""
    target = path(state)
    tmp = target.with_name(target.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)
