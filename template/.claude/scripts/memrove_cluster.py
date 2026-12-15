"""Tree step of the subject layer: python memrove_cluster.py STATE MODEL, run by memrove_v3_subject.build under a python that has numpy and scipy (the packaged runtime
imports the standard library only, so this is its own process, like memrove_modeld.py). Prints the stats as JSON."""
import json
import sys
import time

import numpy as np
from scipy.cluster.hierarchy import linkage

import memrove_v3_subject as sj


def cluster(state, model):
    """Average-link tree (cosine) over the windows of subjects.db, written as a new version and made current by one rename. Needs numpy, scipy."""
    db = sj._subjects_db(state)
    rows = db.execute("SELECT w.id, w.session, v.v FROM w JOIN v ON v.h = w.h AND v.model = ? ORDER BY w.id", (model,)).fetchall()
    n = len(rows)
    X = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float32).reshape(n, -1)
    Z = linkage(X, method="average", metric="cosine")
    lo, hi, order, stack = [0] * (n - 1), [0] * (n - 1), [], [2 * n - 2]
    while stack:
        x = stack.pop()
        if x >= n:
            k = x - n
            lo[k], hi[k] = len(order), len(order) + int(Z[k, 3])
            stack += [int(Z[k, 1]), int(Z[k, 0])]
        else:
            order.append(x)
    names = sorted({r[1] for r in rows})
    ix = {s: i for i, s in enumerate(names)}
    ver = int(time.time())
    d = sj._dir(state) / "subject-tree"
    d.mkdir(exist_ok=True)
    sj.chatlog.write_json(d / f"{ver}.json", {"model": model, "sessions": names, "pos_session": [ix[rows[o][1]] for o in order], "pos_wid": [rows[o][0] for o in order],
                                           "lo": lo, "hi": hi, "dist": [round(float(x), 4) for x in Z[:, 2]]})
    sj.chatlog.write_json(d / "current", {"version": ver})
    for old in sorted(d.glob("*.json"))[:-2]:   # readers that loaded the previous version are done within seconds
        old.unlink()
    return {"version": ver, "windows": n, "sessions": len(names)}


if __name__ == "__main__":
    print(json.dumps(cluster(sys.argv[1], sys.argv[2])))
