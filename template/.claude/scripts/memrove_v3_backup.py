"""Backup and restore of a vault + state dir pair (requirement items 300-302). Stdlib only, no model call.

Layout of a backup dir: Vault/, state/, manifest.json (sha256 of every file + record count).
SQLite files (.sqlite3 and .db) are copied through the sqlite3 backup API (a consistent snapshot, WAL included); the chat log is copied under chatlog/lock.
Restore refuses non-empty targets (it never overwrites live data), checks the copy against the manifest and reports
whether the store and the vault agree (every live record's source file exists with the stored hash)."""
import base64
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time

SKIP = ("-wal", "-shm", "-journal")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _files(root):
    """Everything but SQLite side files and lock files (`lock`, `llm.lock`, ...); a note called Blockchain-notes.md is a note."""
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and not p.name.endswith(SKIP) and p.name != "lock" and p.suffix != ".lock")


def _copy_tree(src, dst, skip=lambda rel: False):
    for p in _files(src):
        if skip(p.relative_to(src)):
            continue
        out = Path(dst) / p.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix in (".sqlite3", ".db"):
            with sqlite3.connect(p) as a, sqlite3.connect(out) as b:
                a.backup(b)
            b.close()
            a.close()
        else:
            shutil.copy2(p, out)


def consistency(vault, state):
    """Store vs vault: -> {records, missing: [id], changed: [id]}. Tombstones, source_missing and store-only records need no file."""
    out = {"records": 0, "missing": [], "changed": []}
    db_path = Path(state) / "memory.sqlite3"
    if not db_path.exists():
        return out
    db = sqlite3.connect(db_path)
    try:
        rows = [json.loads(r[0]) for r in db.execute("SELECT payload FROM records")]
        owned = {r[0] for r in db.execute("SELECT id FROM markdown_sources")}
    finally:
        db.close()
    out["records"] = len(rows)
    for r in rows:
        if r.get("status") in ("deleted_by_user", "source_missing") or r["id"] not in owned or not r.get("source"):
            continue
        f = Path(vault) / r["source"]
        if not f.is_file():
            out["missing"].append(r["id"])
        elif r.get("source_sha256") and _sha(f) != r["source_sha256"]:
            out["changed"].append(r["id"])  # edited since the last sync: the next sync picks it up, not an error
    return out


def backup(vault, state, dest):
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("backup destination must be empty or missing")
    _copy_tree(vault, dest / "Vault")
    import memrove_v3_chatlog as chatlog
    with chatlog.lock(state, wait=True) if (Path(state) / "chatlog").is_dir() else contextlib.nullcontext(True):  # log, seen.txt and cursors are copied at one moment
        _copy_tree(state, dest / "state")
    files = {str(p.relative_to(dest)): _sha(p) for p in sorted(dest.rglob("*")) if p.is_file()}
    check = consistency(dest / "Vault", dest / "state")
    (dest / "manifest.json").write_text(json.dumps({"at": time.time(), "vault": str(Path(vault).resolve()), "state": str(Path(state).resolve()), "files": files, "consistency": check}, indent=1), encoding="utf-8")
    return {"status": "backed_up", "dest": str(dest), "files": len(files), "consistency": check}


def _swap(text, pairs):
    """Replace old absolute paths; PowerShell -EncodedCommand blobs (base64 UTF-16LE) are decoded, swapped and re-encoded."""
    def enc(m):
        inner = base64.b64decode(m.group(2)).decode("utf-16-le")
        for a, b in pairs:
            inner = inner.replace(a, b)
        return m.group(1) + base64.b64encode(inner.encode("utf-16-le")).decode()
    text = re.sub(r"(-EncodedCommand )([A-Za-z0-9+/=]+)", enc, text)
    for a, b in pairs:
        text = text.replace(a, b)
    return text


def rebind(manifest, vault, state):
    """Point the restored state at the target vault/state: store binding, install record (commands + the managed files it
    pins, with their hashes), last-update.json, and the managed files themselves. -> list of what changed.
    Old paths come from the manifest (new backups) or the store binding + .memrove-runtime.json (older backups)."""
    vault, state = Path(vault).resolve(), Path(state).resolve()
    old_vault, old_state = manifest.get("vault"), manifest.get("state")
    db_path = state / "memory.sqlite3"
    if db_path.exists():
        db = sqlite3.connect(db_path)
        try:
            row = db.execute("SELECT value FROM metadata WHERE key='vault_root'").fetchone()
        finally:
            db.close()
        old_vault = old_vault or (row and row[0])
    runtime = vault / ".memrove-runtime.json"
    if not old_state and runtime.is_file():
        old_state = json.loads(runtime.read_text(encoding="utf-8")).get("state")
    pairs = [(a, str(b)) for a, b in ((old_vault, vault), (old_state, state)) if a and a != str(b)]
    if not pairs:
        return []
    done = []
    if db_path.exists():
        db = sqlite3.connect(db_path)
        try:
            with db:
                db.execute("UPDATE metadata SET value=? WHERE key='vault_root'", (str(vault),))
        finally:
            db.close()
        done.append("store vault_root")
    record = state / "v3-install.json"
    data = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else None
    for name, entry in (data or {}).get("files", {}).items():
        f = vault / name
        if not f.is_file():
            continue
        raw = f.read_bytes()
        new = _swap(raw.decode("utf-8"), pairs).encode("utf-8")
        if new != raw:
            f.write_bytes(new)
            entry["installed_hash"] = hashlib.sha256(new).hexdigest()
            entry["installed_content"] = base64.b64encode(new).decode()
            done.append(name)
    if data:
        data["commands"] = [_swap(c, pairs) for c in data.get("commands", [])]
        record.write_text(json.dumps(data, indent=2), encoding="utf-8")
        done.append("v3-install.json")
    last = state / "last-update.json"
    if last.is_file() and any(a in last.read_text(encoding="utf-8") for a, _ in pairs):
        last.write_text(_swap(last.read_text(encoding="utf-8"), pairs), encoding="utf-8")
        done.append("last-update.json")
    return done


def restore(src, vault, state):
    src = Path(src)
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    bad = [name for name, sha in manifest["files"].items() if not (src / name).is_file() or _sha(src / name) != sha]
    if bad:
        raise ValueError("backup is damaged: " + ", ".join(bad[:5]))
    for target in (vault, state):
        if Path(target).exists() and any(Path(target).iterdir()):
            raise ValueError(f"{target} is not empty; move it aside first, restore never overwrites")
    _copy_tree(src / "Vault", vault)
    _copy_tree(src / "state", state)
    rebound = rebind(manifest, vault, state)
    check = consistency(vault, state)
    return {"status": "restored" if not check["missing"] else "restored_inconsistent", "consistency": check, "rebound": rebound,
            "next": "run `sync` then `doctor`; a restore only counts once a capture/sync/inject/recall cycle works"}


OWED = "rotation-owed"
LEFT = "rotation-left.json"   # ids and file names of the last snapshot that still held forgotten keys, never text
LEFT_WAIT = 6 * 3600


def owe(state, ids):
    """A hard forget finished its scan and checkpoint: one marker file per forget (name = time + hash of the ids, content = that hash, never text) says a rotation is owed.
    Separate files, not one flag: a forget that lands while the worker copies is not in the worker's list, so its marker outlives the clear."""
    d = Path(state) / OWED
    d.mkdir(exist_ok=True)
    h = hashlib.sha256(",".join(ids).encode()).hexdigest()
    f = d / f"{time.time_ns()}-{h[:16]}"
    fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, h.encode())
        os.fsync(fd)  # a power loss must not drop a debt the forget already promised
    finally:
        os.close(fd)
    dfd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


RUNNING_WAIT = 3600  # a rotation copy takes minutes; "rotation running" with a debt older than an hour is a stuck worker, not a busy one


def owed_age(state):
    """Seconds since the oldest owed marker was written (its name starts with time_ns); 0 when none is owed."""
    d = Path(state) / OWED
    stamps = [int(p.name.split("-")[0]) for p in d.iterdir()] if d.is_dir() else []
    return time.time() - min(stamps) / 1e9 if stamps else 0


def run_owed(state):
    """Worker: rotate once for all markers present now, delete exactly those after a rotation that did not raise. -> {} when nothing is owed, else a reason or rotate's result.
    A pending trace forget keeps the markers (the text is not yet hidden everywhere); a raise keeps them too (retryable: the next worker run tries again).
    The snapshot is checked by forgotten keys, not text (the markers hold hashes only): a derived row in it that names a forgotten key keeps every older backup and the markers."""
    import fcntl
    import memrove_v3_trace as trace
    d = Path(state) / OWED
    with open(Path(state) / "rotate.lock", "a+") as lock:  # own lock: the copy takes minutes and must not stall the llm.lock jobs; the OS frees it on a crash
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"rotated": False, "reason": "rotation running"}
        owed = sorted(d.iterdir()) if d.is_dir() else []
        if not owed:
            return {}
        if queued := [p.name for p in trace.dir_of(state).glob("forget-pending.*") if p.is_file()]:
            return {"rotated": False, "reason": "forget queued: " + ",".join(queued)}
        held, names = Path(state) / LEFT, [p.name for p in owed]
        with contextlib.suppress(OSError, ValueError):  # a left snapshot is retried only when a new forget arrives or after LEFT_WAIT: each try copies the whole state dir
            last = json.loads(held.read_text(encoding="utf-8"))
            if last.get("owed") == names and time.time() - last.get("at", 0) < LEFT_WAIT:
                return {"rotated": False, "reason": "snapshot held forgotten keys at the last try", "left": last.get("left", [])}
        out = rotate(state)
        if out.get("left"):  # the snapshot still holds forgotten content: the debt stays
            held.write_text(json.dumps({"owed": names, "at": time.time(), "left": out["left"][:20]}), encoding="utf-8")
            return out
        held.unlink(missing_ok=True)
        for p in owed:
            p.unlink(missing_ok=True)
        return out


def rotate(state, texts=()):
    """After a verified forget: snapshot the state dir into state/backups/<utc time>/, check the copy (sqlite integrity, no forgotten text in it outside the raw L0 files),
    then delete every older backup: state/backups/* and every state/*.bak* (by count: only the fresh snapshot stays). Does nothing when no older backup exists.
    -> {"rotated": bool, "deleted": [names], "left": [names]}; when the snapshot holds a forgotten text nothing is deleted and `left` names the files."""
    import memrove_v3_forgetscan as forgetscan
    import memrove_v3_chatlog as chatlog
    state = Path(state)
    root = state / "backups"
    old = sorted(p for p in state.glob("*.bak*")) + (sorted(root.iterdir()) if root.is_dir() else [])
    if not old:
        return {"rotated": False, "deleted": [], "left": []}
    dest = root / (time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + f"{time.time_ns() % 10**9:09d}Z")
    skip = lambda rel: rel.parts[0] == "backups" or ".bak" in rel.parts[0]
    try:
        with chatlog.lock(state, wait=True) if (state / "chatlog").is_dir() else contextlib.nullcontext(True):
            _copy_tree(state, dest, skip)
        for f in dest.rglob("*"):
            if f.suffix in (".sqlite3", ".db"):
                with contextlib.closing(sqlite3.connect(f)) as db:
                    if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":  # a page-for-page copy: structure is what a bad copy breaks; integrity_check (index vs table) took 3x longer on the 1.5 GB trace db
                        raise ValueError(f"snapshot copy of {f.relative_to(dest)} fails quick_check")
        raw = {dest / p.relative_to(state) for p in forgetscan.raw_log(state)}
        left = (forgetscan.find(dest, texts, skip=raw) if texts else []) + forgetscan.derived_left(dest)
    except BaseException:  # a partial snapshot would count as an old backup next try and fill the disk that probably failed it
        shutil.rmtree(dest, ignore_errors=True)
        raise
    if left:
        shutil.rmtree(dest)
        return {"rotated": False, "deleted": [], "left": [p if isinstance(p, str) else str(p.relative_to(dest)) for p in left]}
    for p in old:
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    return {"rotated": True, "deleted": [p.name for p in old], "left": []}
