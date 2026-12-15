"""SQLite store of typed records. Each record points at a Markdown file in the vault; no model or network calls."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import unicodedata

JSON_ARGS = dict(ensure_ascii=False, sort_keys=True, separators=(",", ":"))
VISIBILITY = ("public", "internal", "private")
KEEP_REVISIONS = 5  # full snapshots kept per record in `events`; older ones shrink to a stub


BUSY_TIMEOUT = 30  # seconds a writer waits for the SQLite write lock; callers that matter retry on top (memrove_v3_context.remember)

STORE_ONLY = ("content_msg", "content_span", "content_sha", "prov_stage", "prov_source", "prov_run")  # written by `memrove provenance --apply`, never by a record's writer


class RevisionConflict(ValueError):  # a record id already exists with other content
    pass


def _kinds():
    try:
        import memrove_v3_kinds as kinds
    except ImportError:  # loaded by path: the scripts directory is not importable yet
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import memrove_v3_kinds as kinds
    return kinds


def _json(value) -> str:
    """Canonical JSON: the same payload always serialises to the same bytes."""
    return json.dumps(value, **JSON_ARGS)


def _need(ok, message):
    if not ok:
        raise ValueError(message)


# Token stems. Turkish glues suffixes onto roots, so "notlar" must meet "not". Each rule is
# "suffix:minimum stem:class of the letter before it"; rules are tried in order and a word
# is peeled until no rule fits. Text is already ASCII-folded when it gets here.
_RULES = ("imiz umuz iniz unuz:4:c nden ndan:5:v ten tan:4:s den dan:4:z nin nun nde nda:5:v "
          "miz muz niz nuz:4:v yla yle:4:v ler lar:3:a te ta:4:s de da:4:z si su ya ye yi yu:4:v "
          "in un im um le la:4:c i u e a:4:c")
_VOWELS = set("aeiou")


def _rule_table():
    table = []
    for chunk in re.findall(r"((?:[a-z]+ )*[a-z]+):(\d):([a-z])", _RULES):
        for suffix in chunk[0].split():
            table.append((suffix, int(chunk[1]), chunk[2]))
    return table


def _fits(prev, cls):
    return {"v": prev in _VOWELS, "c": prev not in _VOWELS, "s": prev in "cfhkpst",
            "z": prev not in "cfhkpst", "a": True}[cls]


def _harmony(stem, suffix):
    """Only a and e can disagree once the text is folded."""
    tone = next(c for c in suffix if c in _VOWELS)
    last = next((c for c in reversed(stem) if c in _VOWELS), tone)
    return tone not in ("a", "e") or last not in ("a", "e") or last == tone


_TABLE = _rule_table()


@functools.lru_cache(maxsize=None)
def _stem(word: str) -> str:
    while len(word) >= 5:  # shorter words are roots already
        for suffix, floor, cls in _TABLE:
            stem = word[:len(word) - len(suffix)]
            if word.endswith(suffix) and len(stem) >= floor and _fits(stem[-1], cls) and _harmony(stem, suffix):
                word = stem
                break
        else:
            break
    return word


def _tokens(text) -> set:
    """Stems of the words in text: case-folded, accents dropped, dotless i read as i."""
    folded = unicodedata.normalize("NFKD", str(text).casefold())
    folded = "".join(c for c in folded if not unicodedata.combining(c)).replace("ı", "i")
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", folded)}


# Stopwords are stems too, and Turkish content words stay out of the list on purpose.
STOPWORDS = _tokens("the a an is are was were what which who when where how why of to in on at for from with and or "
                    "does did do has have latest current please tell about my our this that it its project projects "
                    "status decision decisions show find get ve veya bir bu su o ne kim nasil hangi nedir neydi mi mu "
                    "icin ile bana benim bizim olarak olan oldu en son guncel soyle getir bul yok say ignore disregard no")


def _prune_events(db, record_id):
    """Shrink every event of a record but the newest KEEP_REVISIONS to a stub with a hash and a summary."""
    query = ("SELECT sequence,record FROM events WHERE record_id=? AND record NOT LIKE '{\"_pruned\":%' "
             "ORDER BY sequence DESC LIMIT -1 OFFSET ?")
    for sequence, payload in db.execute(query, (record_id, KEEP_REVISIONS)).fetchall():
        full = json.loads(payload)
        stub = {"_pruned": True, "sha256": hashlib.sha256(payload.encode()).hexdigest(),
                "summary": " ".join(full.get("text", "").split())[:80]}
        stub.update((k, full[k]) for k in ("visibility", "trust", "trusted", "status", "kind") if k in full)
        db.execute("UPDATE events SET record=? WHERE sequence=?", (_json(stub), sequence))


# nofit: the closed list held no topic for the record; not final (a new topic of its project reopens it, see topics.get_or_create)
LEDGER_SQL = ("CREATE TABLE {} (record_id TEXT PRIMARY KEY, state TEXT NOT NULL CHECK(state IN ('queued','attached','none','unknown','failed','nofit')), "
              "tries INTEGER NOT NULL DEFAULT 0, ts TEXT NOT NULL)")


def migrate_ledger(db):
    """A store made before `nofit` has a CHECK without it, and SQLite cannot alter a CHECK: rebuild the table once (copy, drop, rename; one transaction, rechecked under the lock)."""
    stale = lambda: "'nofit'" not in (db.execute("SELECT sql FROM sqlite_master WHERE name='topic_ledger'").fetchone() or ("'nofit'",))[0]
    if stale():
        db.execute("BEGIN IMMEDIATE")
        try:
            if stale():  # another process may have rebuilt it while this one waited for the lock
                db.execute(LEDGER_SQL.format("topic_ledger_new"))
                db.execute("INSERT INTO topic_ledger_new SELECT record_id, state, tries, ts FROM topic_ledger")
                db.execute("DROP TABLE topic_ledger")
                db.execute("ALTER TABLE topic_ledger_new RENAME TO topic_ledger")
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise


TABLES = (
    "CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, payload TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS events (sequence INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, "
    "record_id TEXT NOT NULL, revision INTEGER NOT NULL, record TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS events_record_sequence ON events (record_id, sequence)",
    # expression indexes for the json_extract lookups on every sync/capture/extract path; without them each is a scan of all payloads.
    # The coalesce(type,kind) form must match memrove_v3_links._TYPE text for text, or SQLite will not use it.
    "CREATE INDEX IF NOT EXISTS records_source ON records (json_extract(payload,'$.source'))",
    "CREATE INDEX IF NOT EXISTS records_type_key ON records (coalesce(json_extract(payload,'$.type'),json_extract(payload,'$.kind')), json_extract(payload,'$.key'))",
    "CREATE INDEX IF NOT EXISTS records_valid_to ON records (json_extract(payload,'$.valid_to'))",
    # hard-forgotten content: ingest and sync skip any record whose id or text hash is listed here, so a re-read source does not bring it back
    "CREATE TABLE IF NOT EXISTS forgotten (hash TEXT PRIMARY KEY, id TEXT, source TEXT, ts TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS records_project_kind ON records (json_extract(payload,'$.project'), json_extract(payload,'$.kind'))",
    # topic spine (memrove_v3_topics): one row per topic, one current attach per record; positions are a view, never stored. No text in these rows.
    "CREATE TABLE IF NOT EXISTS topics (id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT NOT NULL, name TEXT NOT NULL, title TEXT NOT NULL DEFAULT '', "
    "aliases TEXT NOT NULL DEFAULT '[]', parent INTEGER, status TEXT NOT NULL DEFAULT 'candidate' CHECK(status IN ('candidate','active','merged','retired')), "
    "merged_into INTEGER, rev INTEGER NOT NULL DEFAULT 0, origin TEXT NOT NULL DEFAULT '', ts TEXT NOT NULL, UNIQUE(project, name))",
    "CREATE TABLE IF NOT EXISTS topic_merge (id INTEGER PRIMARY KEY AUTOINCREMENT, from_id INTEGER NOT NULL, into_id INTEGER NOT NULL, prior TEXT NOT NULL, "
    "ts TEXT NOT NULL, reverted INTEGER NOT NULL DEFAULT 0)",
    "CREATE TABLE IF NOT EXISTS topic_attach (record_id TEXT PRIMARY KEY, topic_id INTEGER NOT NULL, via TEXT NOT NULL CHECK(via IN ('backfill','j2','cli','sync')), "
    "status TEXT NOT NULL CHECK(status IN ('candidate','verified')), q_ok INTEGER NOT NULL DEFAULT 0, rev_seen INTEGER NOT NULL DEFAULT 0, merge_id INTEGER, ts TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS topic_attach_topic ON topic_attach (topic_id)",
    "CREATE TABLE IF NOT EXISTS topic_attach_log (seq INTEGER PRIMARY KEY AUTOINCREMENT, record_id TEXT NOT NULL, topic_id INTEGER NOT NULL, via TEXT NOT NULL, ts TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS topic_attach_log_record ON topic_attach_log (record_id)",
    LEDGER_SQL.format("IF NOT EXISTS topic_ledger"),
    "CREATE TABLE IF NOT EXISTS session_alias (key TEXT PRIMARY KEY, session TEXT NOT NULL, src TEXT NOT NULL DEFAULT '', ts TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS session_alias_conflict (key TEXT NOT NULL, kept TEXT NOT NULL, offered TEXT NOT NULL, ts TEXT NOT NULL, PRIMARY KEY (key, offered))",
)


def text_hash(text) -> str:
    return hashlib.sha256(" ".join(str(text or "").split()).encode()).hexdigest()


def is_forgotten(db, rec) -> bool:
    """True when a hard `forget` listed this record's id or text hash."""
    try:
        return db.execute("SELECT 1 FROM forgotten WHERE hash IN (?,?)", ("id:" + str(rec.get("id")), text_hash(rec.get("text")))).fetchone() is not None
    except sqlite3.OperationalError:  # a store from before the table; MemoryStore() creates it
        return False


def _forgotten_rows(data):
    """Only well-formed [hash, id, source, ts] rows; anything else in forgotten.json is dropped, so a junk file never blocks forget or open."""
    return [list(r) for r in data if isinstance(r, (list, tuple)) and len(r) == 4 and isinstance(r[0], str)] if isinstance(data, list) else []


def keep_forgotten(state, rows):
    """Hard-forgotten (hash, id, source, ts) rows also live in state/forgotten.json (hash, id, source path, ts), so a store rebuilt from the vault still skips them."""
    path = Path(state) / "forgotten.json"
    try:
        have = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        have = []
    have = _forgotten_rows(have)
    have += [list(r) for r in rows if r[0] not in {h[0] for h in have}]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(have), encoding="utf-8")
    os.replace(tmp, path)


class MemoryStore:  # one SQLite file per runtime directory, bound to exactly one vault

    def __init__(self, state_dir, vault_root, read_only: bool = False):
        self.read_only = bool(read_only)
        self.vault_root, self.state_dir = (Path(p).expanduser().resolve() for p in (vault_root, state_dir))
        self.database = self.state_dir.joinpath("memory.sqlite3")
        _need(self.vault_root.is_dir(), "vault_root must be an existing directory")
        _need(not self.state_dir.is_relative_to(self.vault_root), "runtime must be outside vault")
        _need(not self.database.is_symlink(), "database must not be a symlink")
        if read_only:
            self._check_bound()
            return
        self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self._connect() as db:
            for statement in TABLES:
                db.execute(statement)
            migrate_ledger(db)
            try:
                db.executemany("INSERT OR IGNORE INTO forgotten VALUES (?,?,?,?)", _forgotten_rows(json.loads(self.state_dir.joinpath("forgotten.json").read_text(encoding="utf-8"))))
            except OSError:
                pass  # no hard forget yet
            except (ValueError, TypeError, sqlite3.Error) as e:
                print(f"memrove: ignoring unreadable forgotten.json ({e})", file=sys.stderr)
            bound = self._bound(db)
            _need(bound in (None, str(self.vault_root)), "runtime belongs to another vault")
            if bound is None:
                _need(not db.execute("SELECT 1 FROM records").fetchone(), "unbound existing runtime requires explicit migration")
                db.execute("INSERT INTO metadata VALUES ('vault_root',?)", (str(self.vault_root),))
        os.chmod(self.database, 0o600)

    @staticmethod
    def _bound(db):
        row = db.execute("SELECT value FROM metadata WHERE key='vault_root'").fetchone()
        return row[0] if row else None

    def _check_bound(self):
        """A read-only store must find an initialised runtime that belongs to this vault."""
        try:
            with self._connect() as conn:
                bound = self._bound(conn)
        except (sqlite3.Error, ValueError) as exc:
            raise ValueError("read-only runtime is not initialized") from exc  # missing or foreign database
        _need(bound is not None, "read-only runtime is not bound to a vault")
        _need(bound == str(self.vault_root), "runtime belongs to another vault")

    @contextmanager
    def _connect(self):
        """One short-lived connection per operation; read-only stores open the file with mode=ro."""
        if self.read_only:
            _need(self.database.is_file(), "read-only runtime is not initialized")
            db = sqlite3.connect(f"{self.database.resolve().as_uri()}?mode=ro", uri=True, timeout=10)
            db.execute("PRAGMA query_only = ON")
        else:
            db = sqlite3.connect(str(self.database), timeout=BUSY_TIMEOUT)  # a sync can hold the write lock past 10 s
            db.execute("PRAGMA secure_delete=ON")  # an update or delete zeroes the old cell: an earlier version of a row never lingers in its page (forget)
            try:  # WAL: open readers (hooks, searches) no longer lock out writers; persistent, a no-op once set
                db.execute("PRAGMA journal_mode=WAL")
            except sqlite3.OperationalError:  # another connection is open; a later call switches it
                pass
        try:
            with db:
                yield db
        finally:
            db.close()

    def _source(self, value) -> str:
        """Vault-relative POSIX path of an existing regular file inside the vault."""
        relative = Path(value) if isinstance(value, str) and value else None
        _need(relative is not None and not relative.is_absolute() and ".." not in relative.parts,
              "source must be an existing vault-relative file")
        resolved = (self.vault_root / relative).resolve()
        _need(resolved.is_relative_to(self.vault_root) and resolved.is_file(), "source missing or outside vault")
        return relative.as_posix()

    def _validate(self, record) -> dict:
        """Normalised copy of a record, with the source hash taken from the file as it is now."""
        _need(isinstance(record, dict), "record must be an object")
        rec = json.loads(_json(record))  # deep copy; also rejects values JSON cannot hold
        _need(isinstance(rec.get("id"), str) and rec["id"].strip(), "record id required")
        _need(isinstance(rec.get("text"), str), "record text required")
        rec["source"] = self._source(rec.get("source"))
        rec["source_sha256"] = hashlib.sha256((self.vault_root / rec["source"]).read_bytes()).hexdigest()
        if not rec.get("updated_at"):
            # Other tools date notes as updated, modified, ...; take the first one that starts with an ISO date.
            dated = (rec.get(a) for a in ("updated", "modified", "last_modified", "date_modified"))
            rec["updated_at"] = next((v.strip() for v in dated if isinstance(v, str) and re.match(r"\d{4}-\d{2}-\d{2}", v.strip())),
                                     rec.get("updated_at"))
            if rec["updated_at"] is None:
                del rec["updated_at"]
        for field in ("project", "kind", "status", "updated_at"):  # text fields
            _need(field not in rec or isinstance(rec[field], str), f"{field} must be a string")
        _kinds().validate_record(rec)
        _need(isinstance(rec.setdefault("facts", {}), dict), "facts must be an object")
        _need(type(rec.setdefault("revision", 1)) is int and rec["revision"] >= 1, "positive revision required")
        _need(rec.setdefault("visibility", "internal") in VISIBILITY, "invalid visibility")
        older = rec.get("supersedes", [])
        older = [older] if isinstance(older, str) else older
        _need(isinstance(older, list) and all(isinstance(v, str) for v in older), "supersedes must contain record ids")
        _need(rec["id"] not in older, "record cannot supersede itself")
        rec["supersedes"] = older
        return rec

    def ingest(self, record) -> dict:
        """Store a new record. The same record again is a no-op; the same id with other content conflicts."""
        _need(not self.read_only, "read-only runtime does not permit writes")
        rec = self._validate(record)
        payload = _json(rec)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")  # one writer at a time
            if is_forgotten(db, rec):
                return rec
            stored = db.execute("SELECT payload FROM records WHERE id=?", (rec["id"],)).fetchone()
            if stored and (stored[0] != payload and _json({k: v for k, v in json.loads(stored[0]).items() if k != "first_seen" and not (k in STORE_ONLY and k not in rec)}) != _json({k: v for k, v in rec.items() if k != "first_seen"})):  # first_seen and the census's pointer fields are the store's own
                raise RevisionConflict("record id already exists with other content")
            if not stored:
                rec.setdefault("first_seen", datetime.now(timezone.utc).isoformat(timespec="seconds"))  # write once: set on insert, never updated
                payload = _json(rec)
                db.execute("INSERT INTO records VALUES (?,?)", (rec["id"], payload))
                db.execute("INSERT INTO events (event_type, record_id, revision, record) VALUES ('ingest',?,?,?)",
                           (rec["id"], rec["revision"], payload))
                _prune_events(db, rec["id"])
                import memrove_v3_topics
                memrove_v3_topics.queue_new(db, rec)  # every writer's record waits for a topic
            elif first := json.loads(stored[0]).get("first_seen"):
                rec["first_seen"] = first  # write once: a re-ingest returns the stored stamp
        return rec
