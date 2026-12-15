"""Markdown vault <-> store reconciliation. Runs in process; no services, no model calls."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from memrove_v3 import MemoryStore, RevisionConflict, STORE_ONLY, VISIBILITY, _json, is_forgotten
import memrove_v3_graph as graph
from memrove_v3_kinds import NON_SERVABLE
import memrove_v3_near as near
import memrove_v3_topics as topics
from memrove_v3_links import Links
from memrove_v3_projections import OWNED, project_record, split_user_note
from memrove_v3_preferences import read as read_preferences
import memrove_v3_trust as trust
from memrove_v3_secrets import redact as redact_secrets, record as record_redactions

DEAD_REPLACER = (set(NON_SERVABLE) - {"superseded"}) | {"merged", "untrusted"}  # a replacer in one of these closes nothing; a `superseded` one (A<-B<-C) still holds A closed
JUDGED = ("assessments", "assessment_state", "rule", "reassess_checked", "reassess", "llm_verdict", "evidence_state", "evidence_refs", "restate_dup_of")  # model verdicts: store state, a note file never holds them
SKIP_NAMES = {"agents.md", "claude.md", "gemini.md", "skill.md", "hooks.md", "config.md", "settings.md",
              "instructions.md", "codex.md", "setup.md", "install.md"}
SNAP_DIR = "wiki/_sources/snap"  # third-party raw snapshots with nested YAML: not owner memory
SKIP_DIRS = {"node_modules", "receipts", "__pycache__"}
GATE_KEYS = ("visibility", "trust", "trusted", "remote_allowed")  # narrowing keys must sit at the top level
UNSUPPORTED = "unsupported YAML metadata; use JSON frontmatter"
STATUSES = ("inbox", "active", "waiting", "blocked", "done", "cancelled")


def _hash(data) -> str:
    raw = data.encode() if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()

_UNRESOLVED = set()   # journals whose OSError this process already reported


def atomic(path, text, expect=None) -> bool:
    """Write through a temp file in the same directory, then rename over the target. expect=<bytes>: compare-and-swap, the target must
    still hold exactly these bytes right before the rename, else nothing is replaced and False is returned.
    shortcut: a writer without a lock can still land inside the microseconds between that compare and the rename; only a lock all writers take closes it."""
    path = Path(path)
    os.makedirs(path.parent, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".memrove-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        if expect is not None and path.read_bytes() != expect:
            return False
        os.replace(temp, path)
        return True
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


# --- front matter -------------------------------------------------------------------------------

_QUOTED = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\']|\'\')*\'')
_PLACEHOLDER = re.compile(r"\{\{[^{}\n]*\}\}")
_KEY = r"([^\W\d][\w-]*):[ \t]*(.*)"


def _quoted(text):
    return json.loads(text) if text[0] == '"' else text[1:-1].replace("''", "'")


def _flow(text):
    """`[a, "b"]`: items are never coerced to numbers or booleans."""
    if not text.endswith("]"):
        raise ValueError(UNSUPPORTED)
    rest, items = text[1:-1].strip(), []
    while rest:
        found = _QUOTED.match(rest) or re.match(r"[^,]+", rest)
        item = found[0].strip()
        if item[0] not in "\"'" and set(item) & set("[]{}"):
            raise ValueError(UNSUPPORTED)
        items.append(_quoted(item) if item[0] in "\"'" else item)
        rest = rest[found.end():].strip()
        if rest:
            if not rest.startswith(",") or not rest[1:].strip():
                raise ValueError(UNSUPPORTED)
            rest = rest[1:].strip()
    return items


def _value(text):
    text = text.strip()
    if not text:
        return None
    if _PLACEHOLDER.fullmatch(text):  # an Obsidian Templater tag stays literal until it is expanded
        return text
    if text[0] in "|>&*!{":
        raise ValueError(UNSUPPORTED)
    if text[0] == "[":
        return _flow(text)
    if text[0] in "\"'":
        found = _QUOTED.match(text)
        if not found or not re.fullmatch(r"(\s+#.*)?", text[found.end():]):
            raise ValueError(UNSUPPORTED)
        return _quoted(found[0])
    plain = re.split(r"(?:^|\s)#", text, maxsplit=1)[0].rstrip()
    if not plain:
        raise ValueError(UNSUPPORTED)
    try:
        return json.loads(plain)  # numbers, true/false/null
    except ValueError:
        return plain


def _block(lines):
    """Indented lines under an empty `key:`: one list (`- x`) or one flat mapping (`k: v`)."""
    indent = re.match(r" +", lines[0])
    if not indent or any(not line.startswith(indent[0]) or line[len(indent[0]):][:1] in (" ", "\t") for line in lines):
        raise ValueError(UNSUPPORTED)
    bodies = [line[len(indent[0]):] for line in lines]
    if all(b.startswith("- ") for b in bodies):
        return [_quoted(b[2:].strip()) if b[2:].lstrip()[:1] in ("\"", "'") else b[2:].strip() for b in bodies]
    mapping = {}
    for body in bodies:
        found = re.fullmatch(_KEY, body)
        if not found or found[1] in mapping:
            raise ValueError(UNSUPPORTED)
        value = _value(found[2])
        if found[1] in GATE_KEYS or (found[1] in ("status", "kind") and value == "untrusted"):
            raise ValueError(f"nested {found[1]} is not applied; move it to top-level frontmatter")
        mapping[found[1]] = value
    return mapping


def parse(text) -> tuple:
    """-> (metadata, body). JSON front matter, or flat YAML: scalars, inline lists, block lists, one-level mappings."""
    parts = text.removeprefix("\ufeff").splitlines(keepends=True)  # a BOM is not part of the first line
    if not parts or parts[0].strip() != "---":
        return {}, text  # no front matter
    end = next((i for i in range(1, len(parts)) if parts[i].strip() == "---"), None)
    if end is None:
        raise ValueError("unterminated frontmatter")
    header, body = "".join(parts[1:end]).strip(), "".join(parts[end + 1:])
    if header.startswith("{"):
        meta = json.loads(header)
        if not isinstance(meta, dict):
            raise ValueError("frontmatter must be an object")
        return meta, body
    meta, rows, i = {}, header.splitlines(), 0
    while i < len(rows):
        row, i = rows[i], i + 1
        if not row.strip() or row.lstrip().startswith("#"):
            continue
        found = re.fullmatch(_KEY, row)
        if not found or found[1] in meta:
            raise ValueError(UNSUPPORTED)
        key, raw = found.groups()
        style = re.fullmatch(r"([|>])[+-]?(\s+#.*)?", raw.strip())
        if style:  # block scalar: every following indented (or blank) line is text
            lines = []
            while i < len(rows) and (not rows[i].strip() or rows[i].startswith(" ")):
                lines.append(rows[i])
                i += 1
            while lines and not lines[-1].strip():
                lines.pop()
            pad = min((len(x) - len(x.lstrip()) for x in lines if x.strip()), default=0)
            lines = [x[pad:] for x in lines]
            meta[key] = ("\n".join(lines) if style[1] == "|" else re.sub(r"(?<!\n)\n(?!\n)", " ", "\n".join(lines))) + "\n"
            continue
        if raw.strip().startswith("{"):  # one-line JSON object
            try:
                meta[key] = json.loads(raw)
            except ValueError:
                raise ValueError(UNSUPPORTED) from None
            if not isinstance(meta[key], dict) or any(k in GATE_KEYS for k in meta[key]):
                raise ValueError(UNSUPPORTED)
            continue
        if raw.strip():
            meta[key] = _value(raw)
            continue
        nested = []
        while i < len(rows) and rows[i].startswith((" ", "\t")):
            if rows[i].startswith("\t"):
                raise ValueError(UNSUPPORTED)
            nested.append(rows[i])
            i += 1
        meta[key] = _block(nested) if nested else None
    return meta, body


def render(metadata, body) -> str:
    return "---\n" + json.dumps(metadata, ensure_ascii=False, indent=2) + "\n---\n" + body


def edit_front(text, fields):
    """`text` with only the lines of the keys in `fields` changed (a falsy value drops the key); every other byte (BOM, comments, key order, line endings,
    body) stays. -> None when the front matter cannot be edited that way (none, unreadable, not the JSON form render() writes or flat YAML), or when the
    result does not parse back to the expected fields."""
    lines = text.removeprefix("﻿").splitlines(keepends=True)
    try:
        meta, body = parse(text)
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except (ValueError, StopIteration):
        return None
    if not meta:
        return None
    eol = lines[0][len(lines[0].rstrip("\r\n")):] or "\n"
    want = {**meta, **{k: v for k, v in fields.items() if v}}
    for k in [k for k, v in fields.items() if not v]:
        want.pop(k, None)
    head = "".join(lines[1:end])
    if head.lstrip().startswith("{"):   # the JSON form render() writes: only that exact form is rewritten, so only the changed keys' lines differ
        dump = lambda m: json.dumps(m, ensure_ascii=False, indent=2).replace("\n", eol) + eol
        if head != dump(meta):
            return None
        new = dump({**{k: v for k, v in fields.items() if v and k not in meta}, **want})   # a new key goes first: no line before it needs a comma (dropping the last key still changes the comma of the line before: JSON allows no trailing one)
    else:   # flat YAML: replace or drop the key's own line (and its indented lines); a missing key is appended before the closing ---
        out, skip, done = [], False, set()
        for row in lines[1:end]:
            found = None if row[:1].isspace() else re.fullmatch(_KEY, row.rstrip("\r\n"))
            if found and found[1] in fields:
                skip = not found[2].strip() or bool(re.fullmatch(r"[|>][+-]?(\s+#.*)?", found[2].strip()))   # only a block value owns the indented lines under it; under a scalar they are comments or blanks: kept
                if fields[found[1]]:
                    out.append(f"{found[1]}: {json.dumps(fields[found[1]], ensure_ascii=False)}{eol}")
                    done.add(found[1])
            elif skip and row[:1] in (" ", "\t"):
                continue
            else:
                skip = False
                out.append(row)
        new = "".join(out) + "".join(f"{k}: {json.dumps(v, ensure_ascii=False)}{eol}" for k, v in fields.items() if v and k not in done)
    text = text[:len(text) - len("".join(lines))] + lines[0] + new + "".join(lines[end:])
    try:
        return text if parse(text) == (want, body) else None
    except ValueError:
        return None


# --- engine -------------------------------------------------------------------------------------

class SyncEngine:  # reconciles Markdown files with the store; owns the write-ahead journal
    def __init__(self, vault_root, state_dir):
        store = self.store = MemoryStore(state_dir, vault_root)
        self.root, self.state = store.vault_root, store.state_dir
        self.journal = self.state.joinpath("markdown-journal")
        os.makedirs(self.journal, mode=0o700, exist_ok=True)
        with store._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS markdown_sources(id TEXT PRIMARY KEY, source TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS scan_state(source TEXT PRIMARY KEY, mtime_ns INTEGER NOT NULL, size INTEGER NOT NULL)")
        self.links = Links(self.store)
        self.rollback = self.state.joinpath("markdown-rollback")
        self.resolve_rollbacks()

    def resolve_rollbacks(self, db=None):
        """A process killed between a note write and its commit leaves a journal here (memrove_v3_suspense._Journal): put each note back to its text
        from before the write, unless the store already holds the write (the commit happened). Under the write lock (`db` when the caller holds it
        already: sync), so a live writer finishes first. A file that is not a journal is moved to bad/ and never stops memrove."""
        if not any(self.rollback.glob("*.json")):
            return
        if db is None:
            with self.store._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                return self.resolve_rollbacks(db)
        for entry in sorted(self.rollback.glob("*.json")):
            try:
                entries = json.loads(entry.read_text(encoding="utf-8"))
                if not isinstance(entries, list) or not all(isinstance(e, dict) and all(isinstance(e.get(k), str) for k in ("source", "old", "sha")) for e in entries):
                    raise ValueError("not a list of {source, old, sha}")
                for e in reversed(entries):
                    path = self._path(e["source"])
                    row = db.execute("SELECT json_extract(payload,'$.source_sha256') FROM records WHERE json_extract(payload,'$.source')=?", (e["source"],)).fetchone()
                    if path.is_file() and _hash(path.read_bytes()) == e["sha"] and not (row and row[0] == e["sha"]):
                        atomic(path, e["old"])
                entry.unlink(missing_ok=True)
            except OSError as exc:  # kept: the next command tries again; said once per process (the engine start and each sync inside one command run this)
                if entry.name not in _UNRESOLVED:
                    _UNRESOLVED.add(entry.name)
                    print(f"memrove: rollback journal {entry.name} not resolved: {exc}", file=sys.stderr)
            except ValueError as exc:  # unreadable, foreign or damaged (also a bad source path): it will never resolve, so it must not be retried every time
                try:
                    self.rollback.joinpath("bad").mkdir(exist_ok=True)
                    entry.replace(self.rollback / "bad" / entry.name)
                except OSError:
                    pass
                print(f"memrove: rollback journal {entry.name} is not a journal ({exc}); moved to {self.rollback.name}/bad/", file=sys.stderr)

    def projection_helpers(self) -> tuple:
        return (_hash, atomic, render)

    def _path(self, relative, existing: bool = False):
        """Absolute path of a vault-relative source; refuses escapes and symlinks."""
        parts = Path(relative).parts if isinstance(relative, str) else None
        if not parts or Path(relative).is_absolute() or ".." in parts:
            raise ValueError("relative source required")
        path = self.root.joinpath(relative)
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("source outside vault")
        if any(self.root.joinpath(*parts[:n]).is_symlink() for n in range(1, len(parts) + 1)):
            raise ValueError("symlink source rejected")
        if existing and not path.is_file():  # the caller needs to read it
            raise ValueError("source missing")
        return path

    # secret filter -------------------------------------------------------------------------------

    def _clean(self, value, hits):
        """Redact secrets in every string of a nested value; `hits` collects the counts."""
        if isinstance(value, str):
            text, count = redact_secrets(value, self.state)
            hits.append(count)
            return text
        if isinstance(value, dict):
            return {k: self._clean(v, hits) for k, v in value.items()}
        if isinstance(value, list):
            return [self._clean(v, hits) for v in value]
        return value

    def _protect(self, text, metadata):
        """-> (text, metadata, redaction count); metadata is cleaned only where free text can sit."""
        if not read_preferences(self.root)["secret_filter"]:
            return text, metadata, 0
        hits = []
        free = {k: self._clean(metadata[k], hits) for k in ("title", "next_action", "facts") if k in metadata}
        return self._clean(text, hits), dict(metadata, **free), sum(hits)

    # scanning ------------------------------------------------------------------------------------

    @staticmethod
    def _overrides(prev, meta, body):
        """From a hand-edited memrove-owned note only verdict, pin and appended text are taken."""
        changes = {}
        verdict = meta.get("verdict")
        if verdict in ("keep", "reject", "pin"):
            changes.update(verdict=verdict, status="rejected" if verdict == "reject" else "active", pinned=verdict == "pin")
        if meta.get("pin") is True:
            changes["pinned"] = True
        note = split_user_note(body, prev["text"])
        if note:
            changes["user_note"] = note
        new = {k: v for k, v in prev.items() if note or k != "user_note"} | changes
        return dict(new, revision=prev["revision"] + 1) if new != prev else prev

    def _read(self, relative, db):
        """Parse one source into a record; an owned note resolves to its stored record. None = not indexed."""
        raw = self._path(relative, existing=True).read_bytes()
        meta, body = parse(raw.decode("utf-8"))
        if meta.get("kind") == "task" and body.lstrip().startswith("---"):
            raise ValueError("task has embedded frontmatter; reconcile metadata and body explicitly")
        if meta.get("kind") == "receipt" or meta.get("generated") is True:
            return None
        if relative.startswith(OWNED):
            row = db.execute("SELECT payload FROM records WHERE id=? OR json_extract(payload,'$.source')=?",
                             (str(meta.get("id")), relative)).fetchone()
            if row:
                prev = json.loads(row[0])
                if prev.get("status") == "deleted_by_user":
                    return None
                if prev["source_sha256"] != _hash(raw):
                    prev = self._overrides(prev, meta, body)
                    self._overridden.add(prev["id"])
                return prev
        record = self.store._validate(dict(meta, source=relative, text=body,
                                           id=meta.get("id") or "md-" + _hash(relative)[:24],
                                           kind=meta.get("kind") or "note"))
        if record["source_sha256"] != _hash(raw):
            raise ValueError("source changed while scanning")
        return record

    def _scan(self, known, db):
        """known=None reads everything; otherwise only files whose (mtime_ns, size) differ from it."""
        records, warnings, dupes = {}, [], set()
        self._overridden, self._present, self._reparsed, stamps = set(), set(), set(), {}
        for here, dirs, files in os.walk(self.root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.casefold() not in SKIP_DIRS
                             and not (Path(here) / d).is_symlink()
                             and (Path(here) / d).relative_to(self.root).as_posix() != SNAP_DIR)
            for name in sorted(files):  # stable order, so duplicate reports are stable
                low = name.casefold()
                if name.startswith(".") or not low.endswith(".md") or low in SKIP_NAMES or low.startswith("setup-"):
                    continue
                relative = (Path(here) / name).relative_to(self.root).as_posix()
                self._present.add(relative)
                try:
                    info = (Path(here) / name).stat()
                    stamp = (info.st_mtime_ns, info.st_size)  # taken before the read: a racing edit is re-read next time
                    if known is not None and known.get(relative) == stamp:
                        continue
                    self._reparsed.add(relative)
                    record = self._read(relative, db)
                except (ValueError, OSError, UnicodeError) as exc:  # one bad file must not stop the scan
                    warnings.append({"source": relative, "reason": str(exc)})
                    continue
                if record is None:
                    stamps[relative] = stamp + (None,)
                    continue
                if record["id"] in records:
                    dupes.add(record["id"])
                records[record["id"]] = record
                stamps[relative] = stamp + (record["id"],)
        for rid in dupes:
            records.pop(rid)
        # duplicates stay unstamped, so every scan reports them again
        self._stamps = {k: v for k, v in stamps.items() if v[2] not in dupes}
        return records, warnings, [{"id": i, "reason": "duplicate source id; all copies quarantined"} for i in sorted(dupes)]

    def _recover(self):
        """Finish source writes a crash interrupted. -> (journal files done, conflicts)."""
        done, conflicts = [], []
        for entry in sorted(self.journal.glob("*.json")):
            try:
                intent = json.loads(entry.read_text(encoding="utf-8"))
                path = self._path(intent["source"])
                actual = _hash(path.read_bytes()) if path.exists() else None  # None: file not there yet
                if actual == intent["old_hash"]:
                    atomic(path, intent["content"])
                elif actual != _hash(intent["content"]):
                    conflicts.append({"source": intent["source"], "reason": "recovery conflict; manual edit preserved"})
                    continue
                done.append(entry)
            except (ValueError, OSError, KeyError) as exc:  # unreadable journal entry
                conflicts.append({"journal": entry.name, "reason": str(exc)})
        return done, conflicts

    @staticmethod
    def _tombstone(db, rid, payload):
        """A user-deleted owned note stays as a deleted_by_user record, so it never comes back."""
        graph.close_record(db, rid, json.loads(payload), datetime.now(timezone.utc).date().isoformat(), event="deleted_by_user", status="deleted_by_user")

    def _mark_source_missing(self, db, gone):
        """A record whose every derived_from source is gone leaves recall but stays for the audit trail."""
        from memrove_v3_projections import update_record
        dead = ("deleted_by_user", "source_missing")

        def alive(source):
            if source.startswith("transcript:"):
                return os.path.isfile(source[11:])
            row = db.execute("SELECT payload FROM records WHERE id=?", (source,)).fetchone()
            return bool(row) and json.loads(row[0]).get("status") not in dead

        ids = [r[0] for r in db.execute("SELECT DISTINCT records.id FROM records, json_each(records.payload,'$.derived_from') j "
                                        f"WHERE j.value IN ({','.join('?' * len(gone))})", tuple(gone))]
        for rid in ids:
            rec = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])
            if rec.get("status") not in dead and not any(alive(s) for s in rec["derived_from"]):
                update_record(self, rid, {"status": "source_missing", "status_before": rec.get("status")}, db)

    def fields_to_file(self, rec, keys, drop=()):
        """Write payload fields into the source file's front matter, so a store rebuilt from the vault keeps them (a close, a reflect mark); `drop` keys leave it (a reopen).
        rec["source_sha256"] follows the new bytes, so sync does not see a hand edit."""
        try:
            path = self._path(rec["source"], existing=True)
            old = path.read_bytes().decode("utf-8")  # bytes, not read_text: no newline translation
        except (KeyError, ValueError, OSError):
            return  # no file behind this record
        if (text := edit_front(old, {**{k: rec[k] for k in keys if rec.get(k)}, **dict.fromkeys(drop)})) is None:  # only the changed keys' lines are edited
            print(f"memrove: {rec['source']}: front matter cannot be edited safely; {', '.join(keys)} kept in the store only", file=sys.stderr)
            return
        if text == old:
            return
        atomic(path, text)
        rec["source_sha256"] = _hash(text)

    def _close_superseded(self, db):
        """A supersede is two writes (the new record, then the old one's close): a kill between them leaves both live. Every sync finishes it: an open record that a
        live record lists in `supersedes`, or that lists a live record in `superseded_by`, is closed at the newer one's valid_from. The same pairs get their supersedes edge
        (graph.declare_supersedes), closed old record or not, and the model-typed edges are then demoted (graph.demote_model_edges). -> n closed"""
        graph.ensure(db)
        today = datetime.now(timezone.utc).date().isoformat()
        ids = lambda v: [] if v is None else json.loads(v) if v.startswith("[") else [v]  # superseded_by is a list, or a bare id when reflect wrote it
        pairs = set()  # (newer, older): one scan of records, then point lookups by id (a join of records with records scanned 120 s on the live store)
        for rid, sup, by in db.execute("SELECT id, json_extract(payload,'$.supersedes'), json_extract(payload,'$.superseded_by') FROM records "
                                       "WHERE json_extract(payload,'$.supersedes') != '[]' OR json_extract(payload,'$.superseded_by') IS NOT NULL"):
            pairs.update((rid, old) for old in ids(sup) if old != rid)
            pairs.update((new, rid) for new in ids(by) if new != rid)
        info = {}

        def get(rid):
            if rid not in info:
                row = db.execute("SELECT json_extract(payload,'$.status'), json_extract(payload,'$.valid_from') FROM records WHERE id=?", (rid,)).fetchone()
                info[rid] = row and (row[0] or "", row[1])
            return info[rid]
        by_old = {}  # one write per old record, even when two newer ones list it
        for new, old in sorted(pairs):
            n, o = get(new), get(old)
            if not n or not o or o[0] in ("deleted_by_user", "source_missing") or n[0] in DEAD_REPLACER:
                continue
            graph.declare_supersedes(db, new, old)
            cur = by_old.setdefault(old, [n[1] or today, []])
            cur[0] = min(cur[0], n[1] or today)
            cur[1].append(new)
        closed = 0
        for old, (start, by) in by_old.items():
            rec = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (old,)).fetchone()[0])
            if rec.get("valid_to") is None:  # the same write as Core._patch("close"): store state plus the file's valid_to line
                graph.close_record(db, old, rec, start, superseded_by=list(dict.fromkeys([*graph.as_list(rec.get("superseded_by")), *by])),
                                   prepare=lambda r: (self.fields_to_file(r, ("valid_to", "invalid_recorded_at")), r)[1])
                closed += 1
        graph.drop_unlisted_supersedes(db)  # a settle undone or a list edited out: the edge goes with the list
        graph.demote_model_edges(db)
        return closed

    def sync(self, full=True):
        """Bring the store in line with the Markdown files. full=False (hook path) reads only changed files."""
        with self.store._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self.resolve_rollbacks(db)  # a writer killed since this engine was built left notes ahead of the store: put them back before they are read
            done, conflicts = self._recover()
            known = None if full else {r[0]: (r[1], r[2]) for r in db.execute("SELECT source,mtime_ns,size FROM scan_state")}
            records, warnings, dupes = self._scan(known, db)
            conflicts += dupes
            owned = dict(db.execute("SELECT id,source FROM markdown_sources"))
            if full:
                gone = set(owned) - records.keys()
            else:  # gone: file vanished, or was re-read and no longer yields the record
                gone = {i for i, src in owned.items()
                        if src not in self._present or (src in self._reparsed and i not in records)}
            deleted = 0
            for rid in gone:
                row = db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
                if row and owned[rid].startswith(OWNED):
                    if json.loads(row[0]).get("status") != "deleted_by_user":
                        self._tombstone(db, rid, row[0])
                    continue
                if row:
                    db.execute("INSERT INTO events(event_type,record_id,revision,record) VALUES ('delete',?,?,?)",
                               (rid, json.loads(row[0])["revision"], row[0]))
                    db.execute("DELETE FROM records WHERE id=?", (rid,))
                    graph.drop_record(db, rid, hard=False)  # a file missing may come back: an agent's or owner's edge is closed, not deleted, and its undo stays; the rest goes
                    topics.drop_record(db, rid)  # nor an attach, its log or its ledger row
                    deleted += 1
                db.execute("DELETE FROM markdown_sources WHERE id=?", (rid,))
            records = {k: v for k, v in records.items() if not is_forgotten(db, dict(v, id=k))}  # hard-forgotten: never comes back
            fresh = []  # records this sync stored for the first time: each waits for a topic (topics.queue_new)
            stored = []  # records this sync stored or changed: each gets its near edges below, in this transaction
            for rid, record in records.items():
                row = db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
                before = json.loads(row[0]) if row else None
                if before and rid not in self._overridden and before["source_sha256"] == record["source_sha256"]:
                    record = dict(before, source=record["source"])  # same Markdown: the store holds fields (assessments, status, rule) the file never had; a moved file keeps its new path
                elif before and rid in owned and rid not in self._overridden:
                    changed = before["source_sha256"] != record["source_sha256"]
                    record["revision"] = max(record["revision"], before["revision"] + changed)
                if rid in self._overridden:
                    record = project_record(self, record)
                if before and before.get("valid_to") and not record.get("valid_to"):
                    record["valid_to"] = before["valid_to"]  # a close (Core.update) is store state; a file rebuild must not reopen it
                    if before.get("invalid_recorded_at") and not record.get("invalid_recorded_at"):
                        record["invalid_recorded_at"] = before["invalid_recorded_at"]
                    record["revision"] = max(record["revision"], before["revision"] + 1)  # the restore changes validity: a compare-and-set that read `before` must fail
                prior = before or json.loads((db.execute("SELECT record FROM events WHERE record_id=? AND event_type='delete' ORDER BY sequence DESC LIMIT 1", (rid,)).fetchone() or ["{}"])[0])  # a file that comes back after its row was deleted: the row it had
                same_text = bool(prior) and str(prior.get("text") or "").strip() == str(record.get("text") or "").strip()  # a census pointer was matched to the old text: an edit voids it
                for k in (("unverified", "reflect") if before else ()) + ((STORE_ONLY + JUDGED) if same_text else ()):  # a touched note (bytes changed, text not) keeps its verdicts; reflect marks and the census's pointers are store state too (Core.reflect, memrove_v3_census)
                    if prior.get(k) is not None and record.get(k) is None:  # `is None`: message 0 is a real pointer
                        record[k] = prior[k]
                if before and not record["source"].startswith(OWNED) and (record.get("status") or "active") == "active" and before.get("status") not in (None, "active", "deleted_by_user"):
                    record["status"] = before["status"]  # B11: a store-only status (review flag, verdict, retire) outlives a hand edit of a file that only says the default; a file that names another status wins
                    if before.get("status_before") is not None:
                        record["status_before"] = before["status_before"]
                if prior.get("first_seen"):  # first_seen is write once: set when the row is born, then every rewrite (and a restore) carries it
                    record["first_seen"] = prior["first_seen"]
                elif before is None:  # a row not yet stamped stays so until `memrove provenance --apply`
                    record.setdefault("first_seen", datetime.now(timezone.utc).isoformat(timespec="seconds"))
                payload = _json(record)  # canonical form, comparable with the stored one
                if row and rid not in owned and row[0] != payload:
                    conflicts.append({"id": rid, "reason": "id already owned by another record"})
                    continue
                if before and rid in self._overridden and before["revision"] == record["revision"]:
                    db.execute("UPDATE records SET payload=? WHERE id=?", (payload, rid))  # new file hash only
                elif not row or row[0] != payload:
                    db.execute("INSERT OR REPLACE INTO records VALUES (?,?)", (rid, payload))
                    stored.append(record)
                    if not row:
                        fresh.append(record)
                    db.execute("INSERT INTO events(event_type,record_id,revision,record) VALUES (?,?,?,?)",
                               ("update" if row else "ingest", rid, record["revision"], payload))
                db.execute("INSERT OR REPLACE INTO markdown_sources VALUES (?,?)", (rid, record["source"]))
            if gone:
                self._mark_source_missing(db, gone)
            self.links.forget(gone, db)
            names = self.links.name_map(db)
            for record in records.values():
                self.links.derive(record, db, names)
            self.links.derive_missing(db)
            self._close_superseded(db)
            warnings += near.link_all(db, self.state, stored)  # one savepoint per record: a failure is a warning and loses that record's edges, never the save
            for record in fresh:  # an inference indexed from its file (a killed infer, a rebuilt store) gets the links infer writes in its transaction
                if record.get("kind") in ("inference", "connection") and graph.servable(record):   # a connection's bundle holds its two ends the same way; one savepoint each: a failure is a warning (infer.violations names the record), never a failed sync
                    import memrove_v3_infer as infer
                    db.execute("SAVEPOINT relink")
                    try:
                        infer.relink(db, record)
                        db.execute("RELEASE relink")
                    except Exception as exc:
                        db.execute("ROLLBACK TO relink")
                        db.execute("RELEASE relink")
                        warnings.append({"source": record.get("source") or record["id"], "reason": f"relink: {type(exc).__name__}: {exc}"})
            try:  # the author's topic key becomes the attach; a record gone by any path loses its rows (I1, I5). A failure is reported, the sync goes on.
                for record in fresh:
                    topics.queue_new(db, record)
                topics.sync_front(db)
                topics.sweep(db)
            except sqlite3.Error as exc:
                warnings.append({"source": "topics", "reason": f"{type(exc).__name__}: {exc}"})
            graph.close_orphan_edges(db)  # edges written before a close/forget reached them: end them now
            if known is None:
                db.execute("DELETE FROM scan_state")
            else:
                db.executemany("DELETE FROM scan_state WHERE source=?", [(s,) for s in set(known) - self._present])
            db.executemany("INSERT OR REPLACE INTO scan_state VALUES (?,?,?)", [(k, v[0], v[1]) for k, v in self._stamps.items()])
        for entry in done:
            entry.unlink(missing_ok=True)  # the intended write is on disk and indexed
        try:
            import memrove_v3_triggers
            memrove_v3_triggers.compile(self.root, self.state)  # the PreToolUse hook reads this file, never the DB
        except Exception:
            pass
        return {"status": "conflict" if conflicts else "degraded" if warnings else "succeeded", "indexed": len(records),
                "mode": "full" if full else "incremental", "deleted": deleted, "warnings": warnings, "conflicts": conflicts}

    # creating sources ----------------------------------------------------------------------------

    def _create(self, source, metadata, text, kind):
        """Write a new source through the journal, sync, and read the record back. -> (record, sync result, redactions)."""
        text, metadata, redacted = self._protect(text, metadata)
        path, content = self._path(source), render(metadata, text + "\n")
        entry = self.journal / (_hash(source) + ".json")
        with self.store._connect() as db:
            db.execute("BEGIN IMMEDIATE")  # no second creator between the checks and the write
            if path.exists():
                raise ValueError("source exists; preserve and edit deliberately")
            if kind == "task" and db.execute("SELECT 1 FROM records WHERE id=?", (metadata["id"],)).fetchone():
                raise ValueError("task id exists")
            if entry.exists():  # an earlier write never finished
                raise RevisionConflict("pending source operation; sync and resolve first")
            atomic(entry, _json({"source": source, "old_hash": None, "content": content, "kind": kind}))
            atomic(path, content)
        result = self.sync(full=False)  # the index must see the new file before we read it back; only changed files are re-read (a full rescan per create cost seconds on 20k files)
        rid = metadata.get("id", "md-" + _hash(source)[:24])
        if any(isinstance(x, dict) and (x.get("source") == source or x.get("id") == rid)
               for key in ("warnings", "conflicts") for x in result[key]):
            raise RevisionConflict(f"{kind} requires projection review")
        with self.store._connect() as db:
            row = db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()
        record = json.loads(row[0]) if row else {}
        if record.get("source") != source or record.get("source_sha256") != _hash(content) or path.read_bytes() != content.encode():
            raise RevisionConflict(f"created {kind} source readback mismatch")
        if redacted:
            record_redactions(self.state, redacted)
        return record, result, redacted

    def note_create(self, source, text, metadata=None):
        """Create notes/ or knowledge/ Markdown plus its record. Returns the redaction and sync summary."""
        if not (isinstance(text, str) and text.strip()) or not (metadata is None or isinstance(metadata, dict)):
            raise ValueError("note text and metadata required")
        if text.lstrip().startswith("---"):
            raise ValueError("text must be body only; put frontmatter fields in metadata")
        if not source.startswith(("notes/", "knowledge/")) or not source.endswith(".md"):
            raise ValueError("new semantic notes belong under notes/ or knowledge/")
        meta = {k: v for k, v in (metadata or {}).items() if not (k in ("project", "kind", "status", "updated_at") and v is None)}
        if meta.get("kind") in ("task", "receipt") or meta.get("generated"):
            raise ValueError("managed note kinds require their dedicated command")
        if "id" in meta and (not isinstance(meta["id"], str) or not meta["id"].strip()):
            raise ValueError("record id must be nonempty text")
        if not isinstance(meta.get("facts", {}), dict) or meta.get("visibility", "internal") not in VISIBILITY:
            raise ValueError("invalid facts or visibility")
        supersedes = [meta["supersedes"]] if isinstance(meta.get("supersedes"), str) else meta.get("supersedes", [])
        if not isinstance(supersedes, list) or not all(isinstance(v, str) for v in supersedes) or meta.get("id") in supersedes:
            raise ValueError("supersedes must list other record ids")
        with self.store._connect() as db:
            old = db.execute("SELECT payload FROM records WHERE id=?", (meta.get("id"),)).fetchone()
        if old and json.loads(old[0]).get("status") == "deleted_by_user":
            raise ValueError("record was deleted by the user")
        _, result, redacted = self._create(source, trust.stamp(meta), text, "note")
        return {"status": "succeeded", "source": source, "redacted": redacted, "secrets_redacted": redacted,
                "warnings": result["warnings"], "conflicts": result["conflicts"],
                "source_sync": {"status": result["status"], "warnings": result["warnings"], "conflicts": result["conflicts"]}}

    def task_create(self, source, text, metadata):
        """Create tasks/ Markdown plus its record. Needs an id, an owner and a status."""
        if not isinstance(source, str) or not source.startswith("tasks/") or not source.endswith(".md"):
            raise ValueError("task-create source must be a tasks/ Markdown path")
        if not isinstance(text, str) or not text.strip() or not isinstance(metadata, dict) or text.lstrip().startswith("---"):
            raise ValueError("task body and metadata required")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", str(metadata.get("id"))):
            raise ValueError("stable task id required")
        if not isinstance(metadata.get("owner"), str) or not metadata["owner"].strip():
            raise ValueError("explicit task owner required")
        if metadata.get("status") not in STATUSES:
            raise ValueError("valid explicit task status required")
        record, result, redacted = self._create(source, dict(metadata, kind="task", revision=1), text, "task")
        return dict(record, redacted=redacted, secrets_redacted=redacted, warnings=result["warnings"],
                    conflicts=result["conflicts"], source_sync={"status": result["status"]})
