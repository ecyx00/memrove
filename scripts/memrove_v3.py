#!/usr/bin/env python3
"""memrove command line: chat memory, saved records, project views and maintenance.

Readers other than Claude Code, Codex or an interactive terminal (opencode, Gemini, scripts) see only records their tier may see
(egress labels): MEMROVE_READER=local|paid|free sets the tier by hand."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True  # a read-only command must not write .pyc files next to the installed scripts
HERE = Path(__file__).resolve().parent
MODULES = HERE if (HERE / "memrove_v3_sync.py").exists() else HERE.parent / "template/.claude/scripts"
sys.path.insert(0, str(MODULES))

SEARCH_SOURCES = ("claude", "codex", "antigravity", "chatgpt", "cursor", "notebooklm", "copilot", "opencode", "antigravity-overview")
RECORD_KINDS = ("decision", "rejected", "lesson", "preference", "note")
WRITES_STATE = {"sync", "remember", "infer", "connect", "proposals", "backfill", "rule-scope", "card", "trigger"}  # every other command opens the store read-only
TOPIC_WRITES = ("backfill", "merge", "revert", "undo-model")  # of `topic`, only these write (a dry run reads); `topic <query>`, `topic --list` and `why` open the store read-only


def default_state(vault) -> Path:
    """Mutable state lives outside the vault, one directory per canonical vault path."""
    if sys.platform == "darwin":
        base = Path.home().joinpath("Library", "Application Support")
    else:
        base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return base / "memrove-v3" / hashlib.sha256(str(vault).encode()).hexdigest()[:16]


def project_name(cwd: Path, state=None) -> str:
    """Project of a directory: the same root rule the hook and recall use."""
    from memrove_v3_project import project_root
    return project_root(cwd, state).name


def current_session(cwd: Path):
    """Session id from the environment, else the newest Claude Code transcript of this directory."""
    sid = os.environ.get("CLAUDE_CODE_SESSION_ID") or os.environ.get("MEMROVE_SESSION")
    if sid:
        return sid
    folder = Path.home() / ".claude/projects" / re.sub(r"[^A-Za-z0-9]", "-", str(cwd))
    newest = max(folder.glob("*.jsonl"), key=lambda f: f.stat().st_mtime, default=None) if folder.is_dir() else None
    return newest.stem if newest else None


def ex_session():
    import memrove_v3_exposure as ex
    return ex.env_session()


def _expose(state, path, ids, slot):
    """Exposure log of a give command (ids and a query hash only); a log problem never costs the command. Opening a record also logs `edge_open` for each edge line of this session that pointed at it."""
    try:
        import memrove_v3_exposure as ex
        ids = list(ids or ())
        if not ids and path in ("search", "brief") and slot:   # a search that found nothing still counts as "searched" for G-ask: one row keyed by its query hash
            ids = [f"none:{slot}"]
        import memrove_v3_revise as revise
        shas = {}
        if path in revise.OPENED and (Path(state) / "memory.sqlite3").is_file():   # an open records the sha of what it showed; a chat message number is no record: no sha
            import sqlite3
            try:
                db = sqlite3.connect(f"{(Path(state) / 'memory.sqlite3').resolve().as_uri()}?mode=ro", uri=True, timeout=2)
                try:
                    shas = {i: revise.sha_of(rec) for i in ids if (rec := revise._row(db, str(i).removeprefix("rec:")))}
                finally:
                    db.close()
            except sqlite3.Error:   # locked: the open is still logged, with no sha (`reason` then keeps it out, as for an old row)
                shas = {}
        ex.log(state, path, ids, slot, ex.env_session(), shas)
        if path in ("show", "zoom"):
            for i in ids:
                ex.log_edge_open(state, i, ex.env_session())
    except Exception:
        pass


def qhash_of(query):
    import memrove_v3_exposure as ex
    return ex.qhash(query)


# --- parser ---------------------------------------------------------------------------------------

def opt(*flags, **kw):
    return flags, kw


def msg_id(v):
    """A chat-log message number, or a stable import id (x-<hash>). Forms copied from output are read too: `#123`, `123+4` and `123 4` give 123."""
    v = v.strip().lstrip("#")
    return v if v.startswith("x-") else int(re.split(r"[+\s|]", v, maxsplit=1)[0])


ON_OFF = dict(choices=("on", "off"))
SETTLE_OPTIONS = [
    opt("new"), opt("neighbour"), opt("--replaces", action="store_true"), opt("--rests-on", action="store_true"), opt("--refines", action="store_true"),
    opt("--contradicts", action="store_true"), opt("--why-link", help="why the two records are linked (one sentence); required for every relation but --replaces"),
    opt("--unrelated", action="store_true", help="they are not related: the pair is never offered or linked again"),
    opt("--unlink", action="store_true", help="remove the links between the pair (not a replaces link: use --undo); the other end may be a write-up path"), opt("--undo", action="store_true", help="take the newest change to the pair back (a --keep too)"),
    opt("--keep", action="store_true", help="review answer: <new> still holds although its basis <neighbour> changed; needs --why-link, answers that one change"),
    opt("--retire", action="store_true", help="review answer: <new> is retired because its basis <neighbour> no longer holds; what rests on <new> is flagged in turn")]
COMMANDS = {
    "init": ("Initialise local state; installs no hooks or services", []),
    "sync": ("Reconcile Markdown sources into local state", []),
    "wake": ("Chat memory: print the view (id+n|summary lines for the whole history), one part at a time", [
        opt("part", nargs="?", type=int, default=1), opt("--all", action="store_true", help="print every part")]),
    "zoom": ("Chat memory: open line id+n into the two lines it was made from; n=1 gives message id whole", [
        opt("id", type=msg_id), opt("n", type=int, nargs="?", default=1), opt("--page", type=int, default=1)]),
    "date": ("Chat memory: the date and time of message id", [opt("id", type=msg_id)]),
    "doc": ("Print a docs write-up (or one section) that a search handle points to; indexed doc roots only", [
        opt("path"), opt("--section", help="heading of the section to print; default the whole file")]),
    "brief": ("Reading list of one topic: its design/research/state docs (paths and decisions, no bodies) and live decision records", [
        opt("topic"), opt("--project", help="default: project of the current directory"), opt("--max", type=int, default=30, help="docs at most"),
        opt("--cwd", default=".")]),
    "rebrief": ("Metric: owner prompts that ask for the same thing again in another session", [
        opt("--out", default="/tmp/e71-out/rebrief-pairs.jsonl"), opt("--min-score", type=float, default=0.5),
        opt("--since", help="only prompts from YYYY-MM-DD on")]),
    "chatlog": ("Chat memory: run, status, stability, prepare, apply, ingest, search", [
        opt("action", choices=("run", "status", "stability", "prepare", "apply", "ingest", "search")),
        opt("--since", help="run: only messages from YYYY-MM-DD on; search: from this ISO date or datetime on"),
        opt("--lean-before", metavar="YYYY-MM-DD", help="run: before that day keep only user messages and final agent answers"),
        opt("--home", type=Path, help="run: where .claude/.codex/.gemini live (default: the home directory)"),
        opt("--max-calls", type=int, help="run: claude -p calls for this run (default: chatlog_cap in llm-config.json minus today's)"),
        opt("--dry-run", action="store_true", help="run: ingest and project the calls, make none"),
        opt("--no-force", action="store_true", help="run: keep the gate (20 nodes ready, view over its limit, or oldest waited 4 h)"),
        opt("batch_id", nargs="?", help="apply: the batch_id `prepare` printed (raw reply on stdin); search: the query"),
        opt("--no-ingest", action="store_true", help="prepare: skip the ingest (the transport ran it already)"),
        opt("--until", help="search: only messages up to this ISO date (inclusive) or datetime"),
        opt("--json", action="store_true", help="prepare: print {batch_id, system, prompt, node_ids} (or {})"),
        opt("--error", help="apply: the transport's error text instead of a reply (a refusal halves the batch)"),
        opt("--last", type=int, default=50, help="stability: appends measured")]),
    "backfill": ("Run the session-note Haiku job over old transcripts, oldest first, under its own call cap", [
        opt("--transcripts", required=True, type=Path, help="directory of *.jsonl transcripts"),
        opt("--max-calls", type=int, default=60, help="hard cap on Haiku calls for this run"),
        opt("--since", help="only transcripts modified on or after YYYY-MM-DD"),
        opt("--rescan", metavar="SESSION_ID|all", help="rewind that session's (or every) J2 cursor to 0 and reprocess"),
        opt("--rebuild-threads", metavar="PROJECT|all", help="drop memrove-owned threads and cards of that project, reset its cursors, rebuild"),
        opt("--dry-run", action="store_true", help="print the session count and estimated cost only")]),
    "import-sessions": ("Import past Codex / Antigravity sessions: the user's own turns, no model calls, idempotent", [
        opt("--harness", choices=("codex", "antigravity"), required=True),
        opt("--dry-run", action="store_true", help="report what would be imported; write nothing"),
        opt("--home", type=Path, help="home directory holding .codex / .gemini"),
        opt("--sample", type=int, default=5, help="sample size in the report")]),
    "import-chats": ("Import chat history the live log does not read (Antigravity overview.txt, web exports) under stable x-<hash> ids; idempotent; then Haiku subject cards for the new sessions (llm off: none)", [
        opt("--source", help="one reader name (default: all)"),
        opt("--full", action="store_true", help="also the agent's narration messages (default: user turns and final answers)"),
        opt("--dry-run", action="store_true", help="count only; write nothing"),
        opt("--extract", action="store_true", help="then run J2 (Haiku) over the imported messages and link the new records"),
        opt("--max-cost", type=float, default=1.0, help="extract: stop at this many dollars"),
        opt("--home", type=Path, default=Path.home(), help="home directory holding .gemini / .codex")]),
    "backup": ("Copy vault and state (consistent SQLite snapshot plus manifest) into an empty --dest", [
        opt("--dest", required=True, type=Path)]),
    "restore": ("Restore a backup into an empty vault and state directory; never overwrites", [
        opt("--from", dest="source", required=True, type=Path)]),
    "doctor": ("Hook health, pending queue, writer heartbeats and size reports", []),
    "recall-stats": ("Were injected cards opened, cited or ignored? Counts and rates; read-only", [
        opt("--days", type=int, default=7), opt("--json", action="store_true"),
        opt("--real-use", action="store_true", help="instead: do the injected memory lines fire in the live transcripts, and get followed?"),
        opt("--backfill", action="store_true", help="first run the detector over transcripts into a temp copy of the decision log"),
        opt("--backfill-live", action="store_true", help="like --backfill but append the outcomes to the live decision log")]),
    "incidents-backfill": ("Owner-correction detector over the chat log of the last N days; read-only on the state, writes incidents.sqlite3 and positives.txt to --out", [
        opt("--out", required=True, type=Path), opt("--days", type=int, default=60), opt("--workers", type=int, default=6),
        opt("--positives", type=int, default=50, help="how many random correction-of-memory owner message ids to list")]),
    "preferences": ("Control the automatic background sync, the secret filter and recall cards", [
        opt("--profile", choices=("normal", "economical", "manual")), opt("--auto-sync", **ON_OFF),
        opt("--interval-minutes", type=int), opt("--secret-filter", **ON_OFF),
        opt("--recall-cards", help="Claude per-prompt recall cards (default off; MEMROVE_NO_RECALL=1 still wins)", **ON_OFF)]),
    "companion-compact": ("Move older Last-Session/Threads entries verbatim into a private archive; deletes nothing", [
        opt("--dry-run", action="store_true", help="report what would move without writing")]),
    "search": ("Chat messages and saved records in one ranked list: id|date|kind|snippet (rec:<id> for a record)", [
        opt("query", nargs="?", default=""), opt("--limit", type=int, help="hits (default 8; with --records 10)"),
        opt("--since", help="only from this date on (YYYY-MM-DD or ISO datetime)"), opt("--until", help="only up to this date, inclusive"),
        opt("--history", action="store_true", help="also show entries a newer topic head replaced"),
        opt("--records", action="store_true", help="records only, all kinds, JSON"),
        opt("--compact", action="store_true", help="with --records: one line per hit"),
        opt("--json", action="store_true", help="JSON hits from Core.recall: access policy of --agent applied, chat and records merged"),
        opt("--as-of", help="with --json: only what existed up to this day (YYYY-MM-DD)"),
        opt("--source", choices=SEARCH_SOURCES, help="messages of one source only (no records or heads)")]),
    "subject": ("The sessions where a query's subject is a main thread (Haiku subject cards: core in at least one window), most core windows first, then counts of the folded and the uncarded sessions and one line of related subjects; before cards exist, round 3's ranking. --keys / --build / --cards / --nodes / --merges maintain the layer", [
        opt("query", nargs="?", default=""), opt("--keys", action="store_true", help="write the session key into old chat-log lines (once; only keyless lines change)"),
        opt("--build", action="store_true", help="window vectors (EmbeddingGemma through modeld) and the tree; needs python with numpy and scipy (recall-config tree_python)"),
        opt("--cards", action="store_true", help="Haiku subject cards for every window that has none (2 claude processes at once, --max-calls own cap instead of the daily one)"),
        opt("--max-calls", type=int, default=400, help="with --cards or --merges: the run's own call cap"),
        opt("--nodes", action="store_true", help="the node view: node count, the 10 largest nodes, Haiku-confirmed merges"),
        opt("--merges", action="store_true", help="name vectors propose node merges, Haiku confirms them (asked once per pair; needs modeld)")]),
    "reflect": ("Nightly audit: marks, merges and closes (valid_to, never deletes) what two model passes agree on; dry unless --apply (calls the model; MEMROVE_NO_LLM=1 skips it)", [
        opt("--apply", action="store_true", help="act; without it nothing is written"), opt("--dry", action="store_true", help="the default; kept for old callers"), opt("--day", help="default: today"), opt("--until"), opt("--project")]),
    "show": ("One memory in full (id or unique prefix from a recall card)", [opt("id")]),
    "trace": ("Tool calls, tool results and subagent text of Claude Code transcripts (secrets masked): t:<id>|date|project|session|kind|snippet", [
        opt("query", nargs="?", default=""), opt("--limit", type=int, default=8, help="hits (default 8)"),
        opt("--open", type=int, metavar="ID", help="one block in full, read back from its transcript (the id after t:)"),
        opt("--sync", action="store_true", help="index the transcripts now, newest first, resumable; stops at 2 GiB free disk (creates the index on first use)"),
        opt("--budget", type=float, help="with --sync: seconds after which no new transcript starts")]),
    "bridge": ("Join records to the chat log (source_msg_id, edge status, dangling concepts); dry unless --apply (the Haiku step calls the model)", [
        opt("--apply", action="store_true", help="write; without it nothing in the store changes"), opt("--dry", action="store_true", help="the default; kept for symmetry"),
        opt("--no-llm", action="store_true", help="code stages only"), opt("--max-calls", type=int, help="Haiku call budget (default 40; with --provenance: unlimited)"), opt("--cache", help="JSON file that keeps Haiku picks between runs"),
        opt("--provenance", action="store_true", help="content + authority pointers per p/obs/l/q record (needs the model; --apply writes them, --no-llm is ignored)"),
        opt("--chat-state", type=Path, help="with --provenance: state dir holding the chat log (default: --state)"),
        opt("--out", help="write the per-record result (ids and counts only) to this JSON file")]),
    "wiki": ("Concept wiki tools for the writer agent: evidence | check | publish | source fetch | research catalog", [
        opt("action", choices=("check", "research", "source", "evidence", "publish")),
        opt("page", nargs="?", help="check/publish: the page file; research: catalog; source: fetch"),
        opt("rest", nargs="*", help="source fetch: <repo|paper|model>:<id>"),
        opt("--topic", action="append", default=[], help='evidence: "Title::terms=a,b::sym=s1::docs=a::msg=id::chat=q1|q2::roots=proj=/abs::skip=w"'),
        opt("--slug", help="source: page slug (default: last part of the id)")]),
    "grab": ("One-key capture into wiki sources: install | remove | status | hotkey | add | process | done | list", [
        opt("rest", nargs=argparse.REMAINDER, help="arguments of the grab subcommand (see: memrove grab --help)")]),
    "project": ("Where a project stands: latest decisions (superseded marked), open loops, last session", [
        opt("name", nargs="?", help="project name (default: the project of the current directory)"),
        opt("--max-bytes", type=int, default=5000)]),
    "graph": ("Link graph: neighbors <id|title> | hub <project> | related \"<text>\" | link <a> <b> --type T --why W | concept <name> | run", [
        opt("rest", nargs=argparse.REMAINDER, help="arguments of the graph subcommand (see: memrove graph --help)")]),
    "rules": ("Standing rules pushed to a project's sessions: id|scope|sentence", [
        opt("--project", help="default: project of the current directory"), opt("--left-out", action="store_true", help="only the rules the size cap leaves out of the push"),
        opt("--cwd", default=".")]),
    "rule-scope": ("Set where a standing rule applies: global or one project name (overrides the model's judgement)", [
        opt("id"), opt("scope", help="'global' or a project name"),
        opt("--audience", choices=("all", "main"), help="main: the rule is about the owner's own session, so delegated agents are not given it (default: unchanged)")]),
    "remember": ("Save one decision, rejected option, lesson, preference or note; prints the id", [
        opt("text"), opt("--kind", required=True, choices=RECORD_KINDS), opt("--why"),
        opt("--project", help="default: project root name of --cwd"),
        opt("--user", action="store_true", help="the owner said this (origin user_explicit); needs --quote, checked against the user messages of the chat log"),
        opt("--quote", help="with --user: the owner's exact words (16+ chars) as written in their message, in their own language; refused when no user message holds them"),
        opt("--session", help="default: CLAUDE_CODE_SESSION_ID, else the newest transcript of --cwd"),
        opt("--replaces", "--supersedes", dest="supersedes", action="append", default=[], metavar="ID", help="record id (or unique prefix) this one replaces; pass it when this save reverses or narrows an earlier record; repeatable"),
        opt("--rests-on", action="append", default=[], metavar="ID", help="record id (or unique prefix) this one builds on; repeatable, each needs a --why-link in the same order; `none` says it builds on nothing (a decision or rejection that follows records this session opened must say one or the other)"),
        opt("--why-link", action="append", default=[], metavar="SENTENCE", help="why the matching --rests-on record is linked (not --why, which is the record's own reason)"),
        opt("--from", dest="from_msg", type=int, help="chat-log message id the idea came from; needs --span"),
        opt("--span", help="5+ words copied verbatim from that message; checked by code, a fake one refuses the save"),
        opt("--check", help="read-only shell line that exits 0 while the record is true (allowlisted, 5 s); dry-run now, refused if it fails"),
        opt("--scope", help="where it was measured: repo, workload, n"),
        opt("--topic", help="slug of the topic this decision belongs to; the newest entry per topic is its head"),
        opt("--trigger-tool", action="append", default=[], help="tool name the PreToolUse hook matches (Bash, Agent, ...); repeatable; needs --trigger"),
        opt("--trigger", help="regex over the command (Bash) or the JSON tool_input; the hook shows this record when a --trigger-tool call matches"),
        opt("--trigger-cwd", help="regex the working directory must also match"),
        opt("--trigger-deny", action="store_true", help="refuse the tool call instead of warning"),
        opt("--cwd", default=".")]),
    "reason": ("Premises for a new conclusion: reason \"<question>\" | reason <record id>. Code lists the live records you have not opened in this session (what the record rests on, exceptions, what rests on it, "
               "refinements, replacers, its topic) with id@sha and why each was picked; no model. Reason over them; abstains when none qualifies", [
        opt("query"), opt("--project", help="default: the project of --cwd; a question seeds from it and project-less records"),
        opt("--session", help="default: CLAUDE_CODE_SESSION_ID, else the newest transcript of --cwd"), opt("--cwd", default=".")]),
    "infer": ("Save a conclusion drawn from 2+ stored records: infer \"<claim>\" --from <id>@<sha>,<id>@<sha> --why \"<why it follows>\". Code checks every premise (live, visible to you, not an inference, one project, "
              "sha = the text `show` or `reason` printed) and saves the claim, its premises and their links in one step, or nothing. It is served labelled `inference (from ...)` and reviewed like any record that rests on others", [
        opt("text", help="the claim"), opt("--from", dest="premises", action="append", required=True, metavar="ID@SHA[,ID@SHA]", help="the premises, each with the sha `memrove show` prints; at least 2, repeatable or comma-separated"),
        opt("--why", required=True, help="one line: why the claim follows from the premises"), opt("--session", help="default: CLAUDE_CODE_SESSION_ID, else the newest transcript of --cwd"), opt("--cwd", default=".")]),
    "connect": ("Join two records of different projects or topics through a structure they share: connect <idA> <idB> --how \"<the structure both share>\" --why \"<what it changes>\". "
                "Both must have been served to this session (search, show, brief, or a remember candidate); one project needs two different topic attaches. Saved as a `connection` record resting on both ends, "
                "id = the pair (a second connect returns exists, or refreshed when an end changed or the record was closed); `show` and `brief` of either end print it as `connection (A <-> B; by <agent>): how` while both ends are live and unchanged", [
        opt("id_a", metavar="idA"), opt("id_b", metavar="idB"), opt("--how", required=True, help="the structure both records share (not the subject)"),
        opt("--why", required=True, help="what the connection changes: what to do or avoid differently"),
        opt("--session", help="default: CLAUDE_CODE_SESSION_ID, else the newest transcript of --cwd"), opt("--cwd", default=".")]),
    "proposals": ("Inferences the nightly pass proposed (T3, never served as knowledge): `proposals` lists this project's open ones; `show <id>` prints the premises' text and the quoted spans; "
                  "`accept <id> --why \"<your own words>\"` saves it as an inference (refused when a premise changed, when --why is empty or copies the proposal, or when it was answered); "
                  "`reject <id> --why \"<reason>\"` keeps a tombstone that blocks the same premises; `candidates` = the clusters tonight's pass would send (no model call); "
                  "`status` = flag, G3 numbers and the last nights; `on --user --quote \"<owner's words>\"` / `off` = the T3 flag", [
        opt("rest", nargs="*", help="list | show ID | accept ID | reject ID | candidates | status | on | off"), opt("--why", help="accept and reject: your own words"),
        opt("--project", help="default: the project of --cwd"), opt("--user", action="store_true", help="on: the owner says so (needs --quote)"),
        opt("--quote", help="on: the owner's exact words, checked against the user messages of the chat log"),
        opt("--session", help="default: CLAUDE_CODE_SESSION_ID, else the newest transcript of --cwd"), opt("--cwd", default=".")]),
    "topic": ("Topic spine: `topic <query>` the matched topics with their dated positions and evidence message ids (open one with `zoom <id> 1`); `topic --list`; "
              "`topic backfill [--dry-run] [--limit N] [--reseed]` attaches the live decision/rejected/lesson/preference records to topics (Haiku, closed list built per project first; under llm.lock and the daily cap); "
              "`topic undo-model --via backfill [--dry-run]` takes back the attaches to model-named topics and those topics; `topic merge <from> <into>`, `topic revert <merge id>`", [
        opt("rest", nargs="*", help="a query, or backfill | undo-model | merge FROM INTO | revert MERGE_ID"), opt("--list", action="store_true", help="list the topics"),
        opt("--via", default="backfill", choices=("backfill", "j2"), help="undo-model: which writer's attaches to take back"),
        opt("--origin", default="model", choices=("model", "cli", "writeup", "thread"), help="undo-model: attaches to topics of this origin (cli topics stay, their records are asked again)"),
        opt("--project", help="query: default the project of --cwd, then every project; --list and backfill: all projects"),
        opt("--dry-run", action="store_true", help="backfill: count what would be attached; write and ask nothing"), opt("--limit", type=int, help="backfill: at most this many records"),
        opt("--reseed", action="store_true", help="backfill: run the thread/write-up seed again (it is skipped once done; a seed that could not read an input is not marked done)"),
        opt("--max-calls", type=int, help="backfill: the run's own call cap instead of the daily one"), opt("--budget", type=int, default=1500, help="output size in tokens"), opt("--cwd", default=".")]),
    "why": ("Why a record exists: the records it replaces and was replaced by, what it rests on and answers, its topic, and the chat messages behind each", [
        opt("id"), opt("--budget", type=int, default=1500, help="output size in tokens"),
        opt("--raw", action="store_true", help="after the answer, print the source chat messages in full (id, speaker, date), capped at --raw-chars"),
        opt("--raw-chars", type=int, default=4000, help="--raw: total characters of message text printed")]),
    "census": ("Provenance census of the live decision/lesson/rejected/preference records, each line n of N: pointer present, resolves to a chat-log message, span/quote found in it, "
               "reachable by `search` on its own rare words, first_seen set. Read only; no model", [
        opt("--no-reach", action="store_true", help="skip the reachability pass (it runs one search per record)"), opt("--limit", type=int, default=20, help="failing ids printed per line"),
        opt("--out", help="write every failing id to this JSON file")]),
    "provenance": ("Fill what code can prove: a missing content_msg (record text found in one message of its own session), content_sha on pointers whose span checks out, first_seen on rows without one. "
                   "Dry unless --apply; --apply journals every change, --undo JOURNAL takes a journal back. Never overwrites a content_msg; no model", [
        opt("--apply", action="store_true", help="write the plan"), opt("--undo", metavar="JOURNAL", help="take a journal back"),
        opt("--journal", help="--apply: journal file (default: <state>/provenance-<time>.jsonl)"), opt("--sample", type=int, default=20, help="proposed matches printed with record and message text"),
        opt("--out", help="write the whole plan (ids, fields, reasons) to this JSON file")]),
    "settle": ("Answer a neighbour a save showed: settle <new-id> <neighbour-id> --replaces | --rests-on | --refines | --contradicts (each with --why-link \"<why>\") | --unrelated | --unlink (removes the pair's links; the neighbour may be a write-up path) | --undo (takes the newest change to the pair back) | --keep --why-link \"<why it still holds>\" | --retire (answer a `review:` line: <new> is the flagged record, <neighbour> the basis it names)", SETTLE_OPTIONS),
    "link": ("Same as settle (an alias): link <id> <id> --replaces | --rests-on | --refines | --contradicts --why-link \"<why>\" | --unrelated | --unlink | --undo", SETTLE_OPTIONS),
    "delete": ("Take a wrong record out of use: delete <id> --why \"<reason>\" (tombstone: reversible, what rests on it gets a `review:` line). The owner's own record needs --user --quote; --hard erases the text, derived copies and backups "
               "(always --user --quote; --dry lists what would go; --project/--session scope only with --hard); --undo <id> restores a tombstone this command made", [
        opt("id", nargs="?"), opt("--why", help="the reason, one sentence (kept in the audit row)"), opt("--hard", action="store_true", help="erase: needs --user --quote"),
        opt("--dry", action="store_true", help="--hard: list what would go, delete nothing"), opt("--undo", action="store_true", help="restore a tombstone made by delete (not a hard one)"),
        opt("--user", action="store_true", help="the owner says so (needs --quote)"), opt("--quote", help="with --user: the owner's exact words (16+ chars), checked against the user messages of the chat log"),
        opt("--project", help="scope: every record of the project (--hard only)"), opt("--session", help="scope: every record of the session (--hard only)"),
        opt("--chat-message", nargs="+", metavar="REF", help="imported or chat-log messages (imports:<id>, chatlog:<n>, or a bare number (chat log) / x-... id (import)): --hard erases memrove's copy (the dashboard's erase; needs --user --quote), without it they are only hidden; --dry lists them")]),
    "dashboard": ("Local page (127.0.0.1, random token in the URL) to see what memrove holds - records, imported chats, personal-data matches - and delete what you choose; Ctrl-C stops it", [
        opt("--port", type=int, default=0, help="default: a free port"), opt("--no-open", action="store_true", help="print the URL, do not open the browser")]),
    "trigger": ("Make a record fire in the PreToolUse hook: trigger <id> --tool T --match RX (RX runs on tool_input.command if a string, else the JSON tool_input) [--cwd RX] [--deny]; trigger --list; trigger <id> --clear", [
        opt("id", nargs="?"), opt("--tool", action="append", default=[]), opt("--match"), opt("--cwd"),
        opt("--deny", action="store_true"), opt("--clear", action="store_true"), opt("--list", action="store_true")]),
    "pack": ("Push block of one arm as memory looked at a past moment (replay): none | rules | card | graph", [
        opt("--arm", required=True, choices=("none", "rules", "card", "graph")), opt("--project", required=True), opt("--prompt", default=""),
        opt("--as-of", required=True, help="ISO time; only records, cards and rules from before it"), opt("--exclude-session", default="", help="session whose records must not appear"),
        opt("--cap", type=int, default=1500), opt("--cache", type=Path, help="card draft cache (default ~/.cache/memrove-pack)"),
        opt("--transcripts", type=Path, help="Claude Code projects directory (default ~/.claude/projects)")]),
    "card": ("Write this session's handoff card (the next session in this project starts with it); rewrites the card in place", [
        opt("--did", action="append", default=[], help="what was done; repeatable"), opt("--why", action="append", default=[], help="why; repeatable"),
        opt("--open", action="append", default=[], help="what is still open; repeatable"), opt("--next", default="", help="the first step next time"),
        opt("--project", help="default: project root name of --cwd"), opt("--session", help="default: CLAUDE_CODE_SESSION_ID, else the newest transcript of --cwd"),
        opt("--cwd", default="."), opt("--repair-dates", action="store_true", help="one-time repair: give cards drafted without a date their draft day; writes no card")]),
}


def parser():
    root = argparse.ArgumentParser(prog="memrove", description=__doc__)
    root.add_argument("--vault", required=True, type=Path, help="existing vault directory")
    root.add_argument("--state", type=Path, help="local state directory outside the vault")
    root.add_argument("--agent", help="agent name for the access policy and the record (default: env MEMROVE_AGENT, else claude-code)")
    sub = root.add_subparsers(dest="command", metavar="command", required=True)
    for name, (help_text, options) in COMMANDS.items():
        command = sub.add_parser(name, help=help_text)
        for flags, kw in options:
            command.add_argument(*flags, **kw)
    return root


# --- helpers --------------------------------------------------------------------------------------

class Context:
    """Vault and state of one run, with lazily opened store and sync engine."""

    def __init__(self, vault: Path, state: Path):
        self.vault, self.state = vault, state

    def store(self, read_only=True):
        from memrove_v3 import MemoryStore
        return MemoryStore(self.state, self.vault, read_only=read_only)

    def engine(self):
        from memrove_v3_sync import SyncEngine
        return SyncEngine(self.vault, self.state)

    def core(self):
        from memrove_core import Core
        return Core(self.vault, self.state)


def agent_of(args):
    return args.agent or os.environ.get("MEMROVE_AGENT") or "claude-code"  # = memrove_core.DEFAULT_AGENT, not imported: every command would pay for Core


def emit(result, ensure_ascii=True):
    print(json.dumps(result, ensure_ascii=ensure_ascii, indent=2))
    return 0


# --- commands -------------------------------------------------------------------------------------

def cmd_init(args, ctx):
    return emit({"initialized": True, "state": str(ctx.state), "network": False, "hooks_installed": False, "optional_provider": None})


def cmd_sync(args, ctx):
    return emit(ctx.engine().sync())


def cmd_chat(args, ctx):
    """wake / zoom / date / chatlog read and write the chat log only; no record store."""
    import memrove_v3_chattree as tree
    import memrove_v3_chatsearch as chat_search
    state, command = ctx.state, args.command
    if command == "wake":
        print(tree.wake_all(state) if args.all else tree.wake(state, args.part))
    elif command == "zoom":
        print(tree.zoom(state, args.id, args.n, args.page))
        _expose(state, "zoom", [str(args.id)], f"n={args.n}")
    elif command == "date":
        print(tree.date_of(state, args.id))
    elif args.action == "run":
        log = lambda message: print(message, file=sys.stderr)
        print(json.dumps(tree.run(state, ctx.vault, args.home, args.since, args.max_calls, args.dry_run, log,
                                  args.lean_before, not args.no_force), indent=2))
    elif args.action == "prepare":
        print(json.dumps(tree.prepare(state, ctx.vault, args.home, ingest=not args.no_ingest), ensure_ascii=False))
    elif args.action == "ingest":
        print(json.dumps(tree.ingest_only(state, args.home)))
    elif args.action == "apply":
        if not args.batch_id:
            raise ValueError("apply needs the batch_id")
        print(json.dumps(tree.apply(state, args.batch_id, None if args.error else sys.stdin.read(), args.error)))
    elif args.action == "search":
        if not (args.batch_id or args.since or args.until):
            raise ValueError("search needs a query or --since / --until")
        print(chat_search.search(state, args.batch_id or "", since=args.since, until=args.until))
    elif args.action == "status":
        print(json.dumps(tree.status(state), indent=2))
    else:
        print(json.dumps(tree.replay_stability(state, args.last), indent=2))
    return 0


def cmd_incidents_backfill(args, ctx):
    import memrove_v3_incidents as inc
    return emit(inc.backfill(ctx.state, ctx.vault, args.out, args.days, args.workers, args.positives))


def cmd_rebrief(args, ctx):
    import memrove_v3_pastref
    print(memrove_v3_pastref.rebrief_command(ctx.state, args.out, args.min_score, args.since))
    return 0


def cmd_doc(args, ctx):
    import memrove_v3_docsearch
    print(memrove_v3_docsearch.show(args.path, args.section))
    _expose(ctx.state, "doc", [str(Path(args.path).expanduser().resolve())], args.section)   # an opened doc counts as served for the use gates
    try:   # an open of a write-up an edge line pointed at
        import memrove_v3_exposure as ex
        ex.log_edge_open(ctx.state, str(Path(args.path).expanduser().resolve()), ex.env_session())
    except Exception:
        pass
    return 0


def cmd_grab(args, ctx):
    """Capture tool. It reads no store; only `process` writes a memrove note, through the same remember path as the CLI."""
    import memrove_v3_grab as grab

    def note(text, why):
        from memrove_v3_context import remember
        # a capture belongs to no project: _general is the wiki's cross-project marker
        return remember(ctx.engine(), "note", text, why, "_general", False, current_session(Path.cwd()))

    return grab.main(args.rest, vault=ctx.vault, state=ctx.state, note=note)


def cmd_brief(args, ctx):
    import memrove_v3_docsearch as ds
    cwd = Path(args.cwd).expanduser().resolve()
    cwd = ds.root_of(args.project) or cwd if args.project else cwd   # --project names a repo: ask from its root
    out = ds.brief(ctx.state, args.topic, cwd, args.project or project_name(cwd, ctx.state), args.max)
    print(out)
    import memrove_v3_exposure as ex
    _expose(ctx.state, "brief", ex.shown(out), qhash_of(args.topic))   # a doc path or record the brief printed counts as served
    return 0


def cmd_project(args, ctx):
    import memrove_v3_project as project
    name = args.name or project.resolve(Path.cwd(), ctx.state, ctx.vault)[0]
    if not name:
        print("no project for this directory; pass a name", file=sys.stderr)
        return 2
    with ctx.store()._connect() as db:
        print(project.entry(db, ctx.vault, name, args.max_bytes, state=ctx.state))
    return 0


def cmd_graph(args, ctx):
    import memrove_v3_graph as graph
    return graph.main(args.rest, ctx.vault, ctx.state, lambda read_only: ctx.store(read_only), ctx.engine)


def cmd_wiki(args, ctx):
    if args.action == "source":  # wiki source fetch <repo|paper|model>:<owner/name | arxiv id> [--slug S]
        import memrove_v3_sources as sources
        if args.page != "fetch" or len(args.rest) != 1 or ":" not in args.rest[0]:
            raise ValueError("usage: wiki source fetch <repo|paper|model>:<owner/name | arxiv id> [--slug S]")
        kind, ident = args.rest[0].split(":", 1)
        slug = args.slug or re.sub(r"[^a-z0-9]+", "-", ident.lower().rsplit("/", 1)[-1]).strip("-")
        print(json.dumps(sources.fetch(ctx.vault, kind, ident, slug), indent=1))
        return 0
    if args.action == "research":
        import memrove_v3_research as research
        if args.page != "catalog":
            raise ValueError("usage: wiki research catalog")
        return emit(research.catalog(ctx.vault, ctx.state), ensure_ascii=False)
    import memrove_v3_wiki as wiki
    store = ctx.store()
    if args.action in ("check", "publish"):
        if not args.page:
            raise ValueError(f"wiki {args.action} needs the page file")
        run = wiki.check if args.action == "check" else wiki.publish
        errors = run(args.page, store, ctx.state, ctx.vault)
        print(("OK" if args.action == "check" else "PUBLISHED") if not errors else "FAIL\n" + "\n".join(errors))
        return 1 if errors else 0
    if not args.topic:
        raise ValueError('wiki evidence needs --topic "Title::terms=a,b::roots=proj=/abs::msg=id,id"')
    print(wiki.evidence_pack(store, ctx.state, ctx.vault, wiki.parse_topic(args.topic[0])))
    return 0


def cmd_backup(args, ctx):
    import memrove_v3_backup as backups
    return emit(backups.backup(ctx.vault, ctx.state, args.dest.expanduser()))


def cmd_restore(args, ctx):
    import memrove_v3_backup as backups
    return emit(backups.restore(args.source.expanduser(), ctx.vault, ctx.state))


def cmd_preferences(args, ctx):
    import memrove_v3_preferences as preferences
    import memrove_v3_push as push
    changes = {"interval_minutes": args.interval_minutes} if args.interval_minutes is not None else {}
    for flag in ("auto_sync", "secret_filter"):
        if getattr(args, flag) is not None:
            changes[flag] = getattr(args, flag) == "on"
    saved = preferences.save(ctx.vault, changes, args.profile) if changes or args.profile else preferences.read(ctx.vault)
    pushed = {"recall_cards": args.recall_cards == "on"} if args.recall_cards else {}
    return emit({"status": "saved" if changes or args.profile or pushed else "current", "preferences": saved,
                 "push": push.save(ctx.state, pushed) if pushed else push.read(ctx.state),
                 "model_calls": False, "timer_installed": False})


def cmd_recall_stats(args, ctx):
    from datetime import datetime, timedelta
    if args.real_use:
        import memrove_v3_realuse as realuse
        since = (datetime.now() - timedelta(days=args.days - 1)).strftime("%Y-%m-%d")
        result = realuse.stats(Path.home() / ".claude" / "projects", since=since)
        if not args.json:
            print(realuse.render(result))
            return 0
        return emit(result)
    import memrove_v3_outcomes as outcomes
    lookup = outcomes.make_lookup(ctx.state, ctx.store()._connect)
    note = None
    if args.backfill or args.backfill_live:
        home, resolved, made = outcomes.backfill(ctx.state, lookup, days=args.days, live=args.backfill_live)
        note = {"decide_home": home, "sessions_resolved": resolved, "injections_synthesised": made}
        if not args.backfill_live:
            os.environ["DECIDE_HOME"] = home
    result = dict(outcomes.stats(lookup, days=args.days), backfill=note)
    if not args.json:
        print(outcomes.render(result) + (f"\nbackfill: {note}" if note else ""))
        return 0
    return emit(result)


def _guarded(report, name, call):
    """Doctor sections are advisory: one that fails reports its error and never hides the others."""
    try:
        report[name] = call()
    except Exception as error:
        report[name] = {"status": "unavailable", "error": type(error).__name__}


def cmd_doctor(args, ctx):
    state = ctx.state
    queue, done = (len(list((state / d).glob("*.json"))) for d in ("hook-queue", "hook-done"))
    report = {"pending_events": queue, "acknowledged_events": done}
    for name in ("hook-health.json", "hook-error.json"):
        report[name] = json.loads((state / name).read_text(encoding="utf-8")) if (state / name).exists() else None
    seen = {"codex": set(), "claude": set()}
    for path in (state / "hook-done").glob("*.json"):
        event = json.loads(path.read_text(encoding="utf-8"))
        if event.get("harness") in seen:
            seen[event["harness"]].add(event.get("event", "unknown"))
    report["lifecycle"] = {name: {"status": "observed_metadata" if events else "never_seen", "events": sorted(events)}
                           for name, events in seen.items()}
    import memrove_v3_companion as companion
    import memrove_v3_docs
    import memrove_v3_health
    import memrove_v3_heartbeat
    import memrove_v3_llm
    import memrove_v3_preferences
    import memrove_v3_references
    import memrove_v3_gates
    from memrove_v3_secrets import health as secret_health
    store = ctx.store(read_only=False)  # a fresh runtime is created, not an error
    report["preferences"] = memrove_v3_preferences.read(ctx.vault)
    report["secret_filter"] = secret_health(state)
    report["secrets_redacted"] = report["secret_filter"]["total"]
    _guarded(report, "writers", lambda: memrove_v3_heartbeat.check(state))
    def stale():
        import memrove_v3_checks
        return [{"id": "rec:" + k, "check": v["check"], "why": v["why"]} for k, v in memrove_v3_checks.failing(state).items()]
    _guarded(report, "may_be_stale", stale)
    _guarded(report, "docs", lambda: memrove_v3_docs.doctor(store))
    def topic_heads():
        import memrove_v3_heads
        total, bare = memrove_v3_heads.topicless_recent()
        return {"writeups_7d": total, "without_topic": bare, "front_matter_share": round((total - bare) / total, 2) if total else None,
                "heads": "off (MEMROVE_HEADS=0)" if not memrove_v3_heads.enabled() else "on",
                "line": f"{bare} write-ups in the last 7 days without a topic" + (f"; front matter on {total - bare}/{total} ({round(100 * (total - bare) / total)}%)" if total else "")}
    _guarded(report, "topic_heads", topic_heads)
    def row3():
        import memrove_v3_row3
        return memrove_v3_row3.report(state)
    _guarded(report, "row3_gate", row3)
    _guarded(report, "llm", lambda: memrove_v3_llm.doctor(store))
    def conflicts():
        import memrove_v3_capture
        from types import SimpleNamespace
        c = memrove_v3_capture.conflict_status(SimpleNamespace(state=state, store=store))
        return {**c, **({"warning": "over the cap with unresolved rows: each holds the only copy of a blocked capture text; read capture-conflicts.jsonl and re-save or forget them"} if c["rows"] > c["cap"] and c["unresolved"] else {})}
    _guarded(report, "capture_conflicts", conflicts)
    _guarded(report, "context_health", lambda: memrove_v3_health.report(state))
    _guarded(report, "hook_wiring", lambda: memrove_v3_health.wiring(ctx.vault))
    def blank_cards():
        import memrove_v3_card
        n = memrove_v3_card.blank_count(state)
        return {"without_valid_from": n, **({"fix": "memrove card --repair-dates"} if n > 0 else {})}
    _guarded(report, "handoff_cards", blank_cards)
    _guarded(report, "companion_hygiene", lambda: companion.hygiene(ctx.vault, state))
    _guarded(report, "instruction_references", lambda: memrove_v3_references.check(ctx.vault))
    _guarded(report, "use_gates", lambda: memrove_v3_gates.doctor(state))   # one line per gate, last 7 days
    import memrove_v3_connect
    _guarded(report, "connections", lambda: memrove_v3_connect.doctor(state))
    import memrove_v3_delete
    _guarded(report, "deletes", lambda: memrove_v3_delete.counts(state))   # audit rows of `memrove delete`, by mode and actor
    sync_status = (report["hook-health.json"] or {}).get("sync", {}).get("status")
    report["status"] = ("needs_attention" if sync_status in ("conflict", "degraded") or report["hook-error.json"]
                        else "pending" if queue else "observed_metadata" if done else "never_seen")
    return emit(report)


def cmd_delete(args, ctx):
    quote = None
    if args.user:   # same check as remember --user: the owner's words must be in a user message of the chat log
        import memrove_v3_evidence as evidence
        quote = evidence.owner_quote(ctx.state, args.quote, args.why, current_session(Path.cwd()))
        if not quote:
            raise ValueError("the owner's words were not found in a user message of the chat log; copy 16+ characters of the owner's own message into --quote \"<exact words>\" and run again")
    if args.chat_message:
        if args.id or args.undo or args.project or args.session:
            raise ValueError("--chat-message takes message refs only: no record id, --undo or scope")
        if args.hard and not args.dry and not quote:
            raise ValueError("--hard erases memrove's copy of the messages and cannot be undone: it needs --user --quote \"<the owner's exact words>\"")
        if not (args.dry or args.why):
            raise ValueError("delete needs --why \"<reason>\"")
        import memrove_v3_dashboard as dashboard
        return emit(dashboard.erase_messages(ctx.core(), ctx.state, args.chat_message, "erase" if args.hard else "hide", agent_of(args), args.why, dry=args.dry), ensure_ascii=False)
    import memrove_v3_delete as delete
    return emit(delete.run(ctx.core(), ctx.state, args, agent_of(args), bool(quote)), ensure_ascii=False)


def cmd_compact(args, ctx):
    import memrove_v3_compact
    result = memrove_v3_compact.compact(ctx.vault, ctx.state, dry_run=args.dry_run)
    if any(entry["status"] == "compacted" for entry in result["files"].values()):
        result["sync"] = {"status": ctx.engine().sync().get("status")}  # index the shorter files and the archive
    return emit(result)


def cmd_backfill(args, ctx):
    transcripts = args.transcripts.expanduser()
    if args.max_calls < 1 or (args.since and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.since)):
        raise ValueError("--max-calls must be >= 1 and --since YYYY-MM-DD")
    if not transcripts.is_dir():
        raise ValueError("--transcripts must be an existing directory")
    import memrove_v3_llm
    return emit(memrove_v3_llm.backfill(ctx.engine(), ctx.vault, ctx.state, transcripts, args.max_calls, args.since,
                                        args.dry_run, rescan=args.rescan, rebuild_threads=args.rebuild_threads))


def cmd_import_sessions(args, ctx):
    import memrove_v3_sessions as sessions
    return emit(sessions.run(args.harness, ctx.vault, ctx.state, args.dry_run, args.home, args.sample))


def cmd_import_chats(args, ctx):
    import memrove_v3_imports as imports
    new = set()
    out = imports.run(ctx.state, args.home, args.source, args.full, args.dry_run, new)
    if args.extract and not args.dry_run:
        out["extract"] = imports.extract(ctx.engine(), ctx.vault, ctx.state, args.max_cost)
    if not args.dry_run:   # an import brings its sessions into the subject graph: Haiku cards for the windows that have none
        import memrove_v3_subcard as subcard
        out["cards"] = subcard.build(ctx.state, ctx.vault, {"left": 200, "calls": 0, "cost": 0.0}, 2, keys=new)   # only the sessions this import touched
    return emit(out)


def cmd_search(args, ctx):
    ok = getattr(args, "visible", None)
    if args.source and (args.json or args.records):
        raise ValueError("--source works on the text output, not with --json or --records")
    if args.json:
        if args.since or args.until or args.history:
            raise ValueError("--json does not take --since, --until or --history; use --as-of DAY")
        if not args.query.strip():
            raise ValueError("search needs a query")
        hits = ctx.core().recall(args.query, scope={"agent": agent_of(args)}, k=args.limit or 8, as_of=args.as_of)
        return emit([h for h in hits if not ok or h["arm"] != "record" or ok(str(h["id"]))], ensure_ascii=False)
    if args.records:
        from memrove_v3_recall import search
        n = args.limit or 10
        hits = [h for h in search(ctx.store(), args.query, n * 5 if ok else n) if not ok or ok(str(h.get("id", "")))][:n]   # filtered after a wider pull, so a restricted reader still gets up to n
        _expose(ctx.state, "search", [str(h.get("id")) for h in hits], qhash_of(args.query))
        if not args.compact:
            return emit(hits)
        for hit in hits:
            print(f"#{hit['id']} {hit['line'].replace('[other project: ', '[', 1)}" + (f" [msg {hit['source_msg_id']}]" if hit.get("source_msg_id") is not None else ""))
        return 0
    if not args.query.strip() and not (args.since or args.until):
        raise ValueError("search needs a query or --since / --until")
    import memrove_v3_chatsearch as chat_search
    import memrove_v3_exposure as ex
    edges = {}
    out = chat_search.search(ctx.state, args.query, *([args.limit] if args.limit else []), since=args.since, until=args.until, history=args.history, source=args.source, edges=edges)
    out = _review_tags(ctx.state, _inference_lines(ctx.state, _reader_lines(out, ok) if ok else out), ok)
    print(out)
    if not ok:  # a reader below local never gets the trace lane (tool output is unfiltered by egress labels)
        import memrove_v3_trace as trace
        if line := trace.pointer(ctx.state, args.query):
            print(line)
    _expose(ctx.state, "search", [m.group(1) for ln in out.splitlines() if (m := re.match(r"^(\d+|x-[0-9a-f]+|rec:[^|]+)\|", ln))] + ex.shown(out), qhash_of(args.query))   # + doc paths and heads the output names
    if edges:   # log, never rank: each edge line shown, with the query and the record at its other end
        try:
            ex.log_edges(ctx.state, edges.values(), qhash_of(args.query), ex.env_session())
        except Exception:
            pass
    return 0


def cmd_subject(args, ctx):
    import memrove_v3_chatsearch as chat_search
    import memrove_v3_subject as subject
    if args.keys or args.build or args.cards or args.nodes or args.merges:
        import memrove_v3_subcard as subcard
        budget = lambda: {"left": args.max_calls, "calls": 0, "cost": 0.0}
        return emit({**({"keys": subject.keys(ctx.state)} if args.keys else {}), **({"build": subject.build(ctx.state)} if args.build else {}),
                     **({"cards": subcard.build(ctx.state, ctx.vault, budget(), 2)} if args.cards else {}),
                     **({"merges": subcard.propose_merges(ctx.state, ctx.vault, budget())} if args.merges else {}),
                     **({"nodes": subcard.node_stats(ctx.state)} if args.nodes else {})}, ensure_ascii=False)
    if not args.query.strip():
        raise ValueError("subject needs a query, --keys or --build")
    import memrove_v3_subcard as subcard
    lines, _ = (subcard.full if subcard.available(ctx.state) else subject.full)(ctx.state, args.query)
    print("\n".join(lines) if lines else "no session carries the query words (or no keys: memrove subject --keys)")
    return 0


def cmd_reflect(args, ctx):
    if args.apply and args.dry:
        raise SystemExit("reflect: --apply and --dry exclude each other")
    if not args.apply:
        return _reflect(args, ctx)
    import memrove_v3_night as night
    with night.lock(ctx.state) as got:   # one night at a time: a manual run and the launchd catch-up (memrove_v3_night) never overlap
        if not got:
            raise SystemExit("reflect: another night is running (state/night.lock)")
        return _reflect(args, ctx)


def _reflect(args, ctx):
    scope = {"agent": agent_of(args), **({"project": args.project} if args.project else {})}
    core, revised = ctx.core(), None
    if args.apply:   # the nightly job: revision runs with no session open, before the model pass can fail (once a day, idempotent; a failed step is reported, not hidden)
        import memrove_v3_revise as revise
        try:
            revised = revise.scan(core.sync, ctx.state)
        except Exception as exc:
            revised = {"error": f"{type(exc).__name__}: {exc}"}
    res = core.reflect(scope=scope, kind="dream", day=args.day, until=args.until, dry=not args.apply)
    t3 = None
    if args.apply:   # T3, the nightly proposer: after the revise scan and the audit, inside the same daily cap; a failure is reported, never hides the audit
        import memrove_v3_propose as propose
        try:
            t3 = propose.night(core, ok=getattr(args, "visible", None))
        except Exception as exc:
            t3 = {"error": f"{type(exc).__name__}: {exc}"}
    if args.apply:   # doctor and SessionStart read this: every model call failing is a failed night, whatever the exit code
        blocked = res.get("stop") in ("token-cap", "disabled", "budget", "usage-unreadable") and not res["answers"]   # the model never ran: a stopped night is not a healthy one
        failed = res["errors"][0] if res["errors"] and not res["answers"] else f"stopped: {res['stop']}" if blocked else None
        _reflect_beat(ctx.state, failed)
        if not args.project:   # the night stamp (memrove_v3_night): a stricter test than the heartbeat's (any error or stop, T3 and revise included), under the lock cmd_reflect holds
            import memrove_v3_night as night
            if failed is None and night.completed(ctx.state, res, revised, t3):
                night.write_stamp(ctx.state, res["until"], res["day"])
    if getattr(args, "visible", None):   # a restricted reader may run the pass (it only writes to the local store) but gets counts, never record text or ids
        res = {**{k: res[k] for k in ("day", "until", "calls", "answers", "tokens", "errors", "stop", "dry")}, **{k: len(res[k]) for k in ("marked", "merged", "closed", "proposals")}}
    if revised is not None:
        res["revise"] = revised
    if t3 is not None:   # counts only: no proposal text and no ids
        res["t3"] = {k: v for k, v in t3.items() if k in ("day", "stop", "tokens", "calls", "answers", "clusters", "proposed", "dropped", "gate", "error", "reaped")}
    return emit(res, ensure_ascii=False)


def _reflect_beat(state, error=None):
    from memrove_v3_heartbeat import stamp
    stamp(state, "reflect", error)


MESSAGE_LINE = re.compile(r"^(\d+|x-[0-9a-f]+)\|")


def _review_tags(state, text, ok):
    """Each `rec:<id>|...` hit whose record is under review gets its review line under it."""
    import memrove_v3_revise as revise
    flag = revise.flags(state, [m.group(1) for ln in text.splitlines() if (m := re.match(r"^rec:([^|]+)\|", ln))], ok)
    return "\n".join(ln + (f"\n  {flag[m.group(1)]}" if (m := re.match(r"^rec:([^|]+)\|", ln)) and m.group(1) in flag else "") for ln in text.splitlines()) if flag else text


def _inference_lines(state, text):
    """The page holds at most 2 inferences, a premise above its inference, and each inference hit says what it is under its line (inference (from A, B; by X)).
    A hit moves as a block: its REPLACED boundary line above it and its indented lines (neighbours, review tags) below it go with it."""
    import memrove_v3_infer as infer
    lines, hit = text.splitlines(), re.compile(r"^rec:([^|]+)\|")
    blocks, out, i = [], [], 0   # out: page lines, with an int where the k-th hit block stood
    while i < len(lines):
        lead = [lines[i]] if lines[i].startswith("REPLACED ") and i + 1 < len(lines) and hit.match(lines[i + 1]) else []
        if lead or hit.match(lines[i]):
            j = i + len(lead) + 1
            while j < len(lines) and lines[j][:1] in (" ", "\t"):
                j += 1
            blocks.append((hit.match(lines[i + len(lead)]).group(1), len(lead), lines[i:j]))
            out.append(len(blocks) - 1)
            i = j
        else:
            out.append(lines[i])
            i += 1
    kept = infer.arrange(state, blocks, lambda b: b[0])
    tags = infer.labels(state, [b[0] for b in kept])
    if kept == blocks and not tags:
        return text
    page = []
    for x in out:
        if isinstance(x, str):
            page.append(x)
        elif x < len(kept):   # the slots past the kept blocks (capped inferences) go
            rid, n, body = kept[x]
            page += body[:n + 1] + ([f"  {tags[rid]}"] if rid in tags else []) + body[n + 1:]
    return "\n".join(page)


def _reader_lines(text, ok):
    """Search output for a reader that may not see every record: message lines stay, a rec: line stays when ok(id); heads, docs and graph
    neighbour lines (agent write-ups and records it cannot check) go. Allow-list, so a new line type stays hidden until it is added here."""
    keep, boundary = [], None
    for ln in text.splitlines():
        if ln.startswith("REPLACED "):   # the boundary line goes with the row after it, only when that row stays, and without a replacer id the reader may not see
            boundary = _boundary(ln, ok)
        elif MESSAGE_LINE.match(ln) or ln.startswith(("sessions ", "subject ")) or re.match(r"^\d+ sessions matched: ", ln) or ((m := re.match(r"^rec:([^|]+)\|", ln)) and ok(m.group(1))):
            ln = re.sub(r"\[replaced by (\S+?)\]", lambda t: t[0] if ok(t[1]) else "[replaced]", ln)   # the row's own tag names the replacer too
            keep += [boundary, ln] if boundary else [ln]
            boundary = None
        else:
            boundary = None
    return "\n".join(keep) if keep else "no message matches"


def _boundary(line, ok):
    """`REPLACED by <ids> on <day>: ...` for a reader: only the replacer ids ok(id) allows stay; none left -> `REPLACED on <day>: ...`."""
    m = re.fullmatch(r"REPLACED by (.+?) on (.*)", line)
    if not m or not ok:
        return line
    ids = [i for i in m[1].split(", ") if ok(i)]
    return f"REPLACED by {', '.join(ids)} on {m[2]}" if ids else f"REPLACED on {m[2]}"


def _record_check(state, tier):
    """-> ok(record id): may a reader of this tier see the record (egress label, derived_from sources included)? Unknown id -> False."""
    import sqlite3
    from memrove_v3_trust import egress_of, visible_to
    path = Path(state) / "memory.sqlite3"
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True) if path.exists() else None

    def ok(rid):
        row = db.execute("SELECT payload FROM records WHERE id=?", (rid.removeprefix("rec:"),)).fetchone() if db else None
        return bool(row) and visible_to(egress_of(json.loads(row[0]), db), tier)
    return ok


def cmd_bridge(args, ctx):
    if args.apply and args.dry:
        raise SystemExit("bridge: --apply and --dry exclude each other")
    import memrove_v3_msgbridge as bridge
    if args.provenance:
        return emit(bridge.run_provenance(ctx, apply=args.apply, max_calls=args.max_calls, out=args.out, chat_state=args.chat_state, cache_file=args.cache), ensure_ascii=False)
    return emit(bridge.run(ctx, apply=args.apply, llm=not args.no_llm, max_calls=40 if args.max_calls is None else args.max_calls, cache_file=args.cache, out=args.out), ensure_ascii=False)


def cmd_show(args, ctx):
    from memrove_v3_recall import show
    ok = getattr(args, "visible", None)
    if ok and not ok(args.id):
        raise PermissionError(f"record {args.id} is not shown to this reader (egress label); the owner can set MEMROVE_READER=local for a harness that may see every record")
    if args.id.isdigit():   # a chat message number from a search line: agents open it with show (72-81 show calls per arm returned nothing in the 2026-11-28 replay)
        import memrove_v3_chattree as tree
        print(tree.zoom(ctx.state, msg_id(args.id), 1))
        _expose(ctx.state, "zoom", [args.id], "n=1 via show")
        return 0
    out = show(ctx.store(), args.id.removeprefix("rec:"))
    _expose(ctx.state, "show", [str(out.get("id") if isinstance(out, dict) else args.id)], None)
    if ok and isinstance(out, dict):   # the replacer's id is that record's too: drop it, keep that it was replaced (the REPLACED line below)
        for key in ("superseded_by", "supersedes"):
            if isinstance(out.get(key), list):
                out[key] = [i for i in out[key] if ok(str(i))]
    if isinstance(out, dict) and out.get("kind") != "thread":
        import memrove_v3_revise as revise
        if flag := revise.flags(ctx.state, [out.get("id", "")], ok).get(out.get("id", "")):
            out["review"] = flag   # a record whose basis changed says so wherever it is read
        import memrove_v3_infer as infer
        if tag := infer.labels(ctx.state, [out.get("id", "")]).get(out.get("id", "")):
            out["inference"] = tag   # a conclusion says what it was drawn from wherever it is read
        import memrove_v3_connect as connect
        if lines := connect.serve(ctx.state, [out.get("id", "")], ok, ex_session()):
            out["connections"] = lines   # built now from both ends: hidden when an end is retired or the reader may not see both
        import memrove_v3_neighbours as neighbours
        edges = [e for e in neighbours.edges_of(ctx.state, out.get("id", "")) if not ok or ok(str(e.get("id", "")))]   # a neighbour's summary is record text too
        if ok:   # a replaced neighbour's summary is its REPLACED line: the same replacer-id check as the boundary line
            edges = [{**e, "summary": _boundary(e["summary"], ok)} if str(e.get("summary", "")).startswith("REPLACED by ") else e for e in edges]
        if edges:
            out["edges"] = edges
        if boundary := neighbours.replaced(ctx.state, out.get("id", "")):
            print(_boundary(boundary, ok))   # before the record, so a reader meets it first
        if out.get("status") == "deleted_by_user":
            print(f"DELETED: {out.get('id')} was deleted and is not in use; do not rely on it (memrove delete --undo {out.get('id')} restores one this command deleted)")
    if isinstance(out, dict) and out.get("kind") == "connection":   # the same read-time rule as the line under an end: an end retired or hidden hides it, a changed end marks it
        import memrove_v3_connect as connect
        seen = connect.read_state(ctx.state, out.get("id", ""), ok)
        if seen == "hidden":
            out = {"id": out.get("id"), "kind": "connection", "hidden": "an end of this connection is retired, private or not visible to this reader; open the ends with show"}
        elif seen == "changed":
            out["connection_note"] = connect.CHANGED.strip(" ()")
    return emit(out, ensure_ascii=False)


def cmd_trace(args, ctx):
    import memrove_v3_trace as trace
    if args.open is not None:
        print(trace.open_block(ctx.state, args.open))
    elif args.sync:
        res = trace.sync(ctx.state, budget=args.budget)
        print(f"trace sync: {res['files']} files, {res['blocks']} blocks, {res['behind']} files behind" + (f", error: {res['error']}" if res["error"] else "") + (", another sync holds the lock" if res["locked"] else ""))
    elif args.query.strip():
        print(trace.search(ctx.state, args.query, args.limit))
    else:
        raise ValueError("trace needs a query, --open ID or --sync")
    return 0


def cmd_remember(args, ctx):
    cwd = Path(args.cwd).expanduser().resolve()
    project = args.project or project_name(cwd, ctx.state)
    trigger = None
    if args.trigger or args.trigger_tool:  # validate before anything is saved
        import memrove_v3_triggers
        trigger = memrove_v3_triggers.spec(args.trigger_tool, args.trigger, args.trigger_cwd, args.trigger_deny)
    quote = None
    if args.user:  # an agent's --user claim is trusted only when the owner's words are in the chat log
        import memrove_v3_evidence as evidence
        quote = evidence.owner_quote(ctx.state, args.quote, args.why, args.session or current_session(cwd))
        if not quote:
            raise ValueError("the owner's words were not found in a user message of the chat log; copy 16+ characters of the owner's own message, in their language, into --quote \"<exact words>\" and run again; do not drop --user for the owner's correction, because a record without it never becomes a standing rule")
    import memrove_v3_suspense as suspense
    engine = ctx.engine()
    none = [r.strip().lower() == "none" for r in args.rests_on]
    if any(none) and (len(args.rests_on) != 1 or args.why_link):
        raise ValueError("--rests-on none stands alone: no other --rests-on and no --why-link")
    rests_on = [] if any(none) else args.rests_on
    if len(rests_on) != len(args.why_link) or not all(w.strip() for w in args.why_link):
        raise ValueError("each --rests-on needs its own non-empty --why-link, in the same order")
    sess = args.session or current_session(cwd)
    import memrove_v3_revise as revise
    cands = revise.candidates(ctx.state, sess) if args.kind in ("decision", "rejected") else []
    if cands and not (rests_on or args.supersedes or any(none)):   # nothing is saved: the refusal carries the text and the command to run again
        print(revise.refusal(args, cands), file=sys.stderr)
        return 2
    item = {"kind": args.kind, "text": args.text, "why": args.why, "project": project, "user": args.user, "quote": quote, "source": "memrove-cli",
            "topic": args.topic, "check": args.check, "measured": args.scope, "rests_on_none": any(none)}
    import memrove_v3_prov as prov
    item["provenance"] = prov.remember_fields(ctx.state, sess, args.from_msg, args.span)  # raises on a fake --from/--span: nothing is saved
    result = ctx.core().ingest(item, scope={"agent": agent_of(args), "session": sess, "skip": [*args.supersedes, *rests_on]})[0]   # evidence mark, access check and relate run inside; relate skips the ids this save links
    if result["status"] == "denied":
        raise PermissionError("access.json does not let this agent write; pass --agent or set MEMROVE_AGENT")
    if result["status"] == "forgotten":
        raise ValueError("this text was forgotten by the owner; not saved")
    if result["status"] == "exists":
        print(result["id"] + " (exists)", file=sys.stderr)
    print(result["id"])
    replaced = []
    seen = [c[0] for c in cands] if result["status"] != "exists" else []   # an old record is never given the edges of a later session
    if args.supersedes or rests_on or seen:   # also for a record that already exists; the record is saved; a bad target or a failed link is reported, never a lost save
        try:
            replaced, errors = suspense.answer(engine, result["id"], args.supersedes, list(zip(rests_on, (" ".join(w.split()) for w in args.why_link))), sess, getattr(args, "visible", None), seen)
            for e in errors:
                print(e, file=sys.stderr)
        except Exception as exc:
            print(f"link not written ({type(exc).__name__}): answer with memrove settle {result['id']} <id> --replaces | --rests-on --why-link \"<why>\"", file=sys.stderr)
    if trigger:
        memrove_v3_triggers.set_trigger(ctx.vault, ctx.state, result["id"], trigger)
    if result["status"] != "exists":
        try:  # write-time linking (the `relates` linker, off unless llm-config.json says graph_relates: true): queue the record, a detached worker makes the model call
            import memrove_v3_graph as graph
            import memrove_v3_queue as queue
            if queue.flag(ctx.state, "graph_relates"):
                graph.enqueue(ctx.state, result["id"])
                graph.kick(ctx.vault, ctx.state, Path(__file__).resolve())
        except Exception:
            pass
    if result["status"] != "exists" and args.kind != "note":   # connection candidates: other projects' lessons and rejected records, filtered by egress for a restricted reader
        import memrove_v3_connect as connect
        found = connect.candidates(ctx.state, result["id"], project, args.why, getattr(args, "visible", None))
        if found:
            print(f"connection candidates (other project; judge it yourself; memrove connect {result['id']} <id> --how \"<structure both share>\" --why \"<what it changes>\"):", file=sys.stderr)
            for cid, proj, kind, text in found:
                print(f"- {cid} [{proj}] {kind}: {text}", file=sys.stderr)
            _expose(ctx.state, "candidate", [result["id"], *[c[0] for c in found]], result["id"])   # served: the new record is the author's own, the candidates were shown
    if getattr(args, "visible", None):   # the nudge lines quote other records and write-ups unfiltered: only a local reader gets them
        return 0
    if result["status"] != "exists" and args.kind != "note":   # offer() never raises: the record is already saved
        for line in suspense.offer(engine, ctx.state, project, args.text, result["id"], sess, set(replaced)):
            print(line, file=sys.stderr)
    for p in result.get("proposals") or []:  # relate_new (MEMROVE_RELATE=1): older records this one may replace
        print(f"relate proposal: {p['src']} may replace {p['dst']}: {p['why']}", file=sys.stderr)
    return 0


def cmd_reason(args, ctx):
    import memrove_v3_infer as infer
    cwd = Path(args.cwd).expanduser().resolve()
    print(infer.reason(ctx.state, args.query, args.session or current_session(cwd), getattr(args, "visible", None), project=getattr(args, "project", None) or project_name(cwd, ctx.state)))
    return 0


def cmd_infer(args, ctx):
    import memrove_v3_access as access
    import memrove_v3_infer as infer
    agent = agent_of(args)
    if not access.can_write(access.load(ctx.state), agent):
        raise PermissionError("access.json does not let this agent write; pass --agent or set MEMROVE_AGENT")
    froms = [p for chunk in args.premises for p in chunk.split(",") if p.strip()]
    rid, status = infer.infer(ctx.engine(), args.text, froms, args.why, args.session or current_session(Path(args.cwd).expanduser().resolve()), agent, getattr(args, "visible", None))
    if status.startswith("exists"):
        held = [p for p in status.partition(":")[2].split(",") if p]
        print(rid + " (exists)" + (f"; a review is open on {', '.join(held)}: its premise changed since the save, so the bundle keeps the old sha - "
                                   f"read it again, then `memrove settle {rid} {held[0]} --keep --why-link \"<why it still holds>\"` or --retire" if held else ""), file=sys.stderr)
    print(rid)
    return 0


def cmd_connect(args, ctx):
    import memrove_v3_access as access
    import memrove_v3_connect as connect
    agent = agent_of(args)
    if not access.can_write(access.load(ctx.state), agent):
        raise PermissionError("access.json does not let this agent write; pass --agent or set MEMROVE_AGENT")
    rid, status = connect.connect(ctx.engine(), args.id_a, args.id_b, args.how, args.why, args.session or current_session(Path(args.cwd).expanduser().resolve()), agent, getattr(args, "visible", None))
    if status != "created":   # exists = a true no-op (not a save); refreshed = the stored pair was changed or closed and is written again
        print(f"{rid} ({status})", file=sys.stderr)
    print(rid)
    return 0


def cmd_proposals(args, ctx):
    import memrove_v3_access as access
    import memrove_v3_evidence as evidence
    import memrove_v3_propose as propose
    from datetime import date, timedelta
    cwd, ok = Path(args.cwd).expanduser().resolve(), getattr(args, "visible", None)
    verb, rest, agent = (args.rest or ["list"])[0], (args.rest or [])[1:], agent_of(args)
    session = args.session or current_session(cwd)
    if verb in ("accept", "reject", "on", "off") and not access.can_write(access.load(ctx.state), agent):
        raise PermissionError("access.json does not let this agent write; pass --agent or set MEMROVE_AGENT")
    if verb in ("accept", "reject", "show") and len(rest) != 1:
        raise ValueError(f"usage: proposals {verb} <id>")
    if verb == "accept":
        print(propose.accept(ctx.engine(), rest[0], args.why, agent, session, ok))
    elif verb == "reject":
        print(propose.reject(ctx.engine(), rest[0], args.why, agent, ok))
    elif verb in ("on", "off"):
        if verb == "on" and not (args.user and evidence.owner_quote(ctx.state, args.quote, "", session)):
            raise ValueError("only the owner turns T3 on again: --user --quote \"<the owner's exact words>\" (checked against the user messages of the chat log)")
        propose.set_flag(ctx.state, verb == "on", "owner" if verb == "on" else agent, " ".join((args.quote or args.why or "").split())[:200])
        print(f"T3 {verb}")
    else:
        with ctx.store()._connect() as db:
            if verb == "show":
                print(propose.show(db, rest[0], ok))
            elif verb == "candidates":   # the dry run: what the pass would send, no model call, nothing written
                import memrove_v3_reflect as reflect
                since = (date.today() - timedelta(days=1)).isoformat()
                clusters = propose.candidates(db, since, ok)
                print(json.dumps({"since": since, "clusters": len(clusters), "tokens_estimate": sum(reflect._est(propose.SYSTEM, propose._payload(c)) for c in clusters),
                                  "list": [{"project": c["project"], "records": len(c["ids"]), "chars": len(propose._payload(c)), "premises": c["ids"]} for c in clusters]}, indent=2))
            elif verb == "status":
                print(json.dumps({"flag": propose.flag(ctx.state), "gate": propose.gate(db, ctx.state) if db.execute("SELECT 1 FROM sqlite_master WHERE name='t3_night'").fetchone() else None,
                                  "nights": db.execute("SELECT day, completed, stop, tokens, clusters, proposed FROM t3_night ORDER BY day DESC LIMIT 7").fetchall()
                                  if db.execute("SELECT 1 FROM sqlite_master WHERE name='t3_night'").fetchone() else []}, indent=2))
            elif verb == "list":
                project = args.project or project_name(cwd, ctx.state)
                found = propose.rows(db, project, ok)
                for r in found:
                    print(f"{r['id']} | {r['claim']} | from {', '.join(json.loads(r['premises']))} | by {r['producer']}, {r['made_at'][:10]}")
                print(f"{len(found)} open proposal(s) in {project}" + ("; `memrove proposals show <id>` before you answer" if found else ""))
            else:
                raise ValueError("usage: proposals [list] | show ID | accept ID --why W | reject ID --why W | candidates | status | on --user --quote Q | off")
    return 0


def cmd_topic(args, ctx):
    import memrove_v3_topics as T
    rest = args.rest
    if rest[:1] == ["backfill"]:
        if args.dry_run:  # read-only: nothing is created, nothing is asked
            from types import SimpleNamespace
            return emit(T.backfill(SimpleNamespace(store=ctx.store()), ctx.vault, ctx.state, dry_run=True, limit=args.limit, project=args.project), ensure_ascii=False)
        return emit(T.backfill(ctx.engine(), ctx.vault, ctx.state, limit=args.limit, project=args.project, max_calls=args.max_calls, reseed=args.reseed), ensure_ascii=False)
    if rest[:1] == ["undo-model"]:
        if args.dry_run:  # counts only: the store opens read-only
            with ctx.store()._connect() as db:
                return emit(T.undo_model(db, args.via, dry_run=True, origin=args.origin))
        with ctx.engine().store._connect() as db:
            return emit(T.undo_model(db, args.via, origin=args.origin))
    if rest[:1] in (["merge"], ["revert"]):
        if len(rest) != (3 if rest[0] == "merge" else 2):
            raise ValueError("usage: topic merge FROM INTO | topic revert MERGE_ID (topic ids, as in t12 or 12)")
        with ctx.engine().store._connect() as db:
            ids = [int(x.lstrip("t")) for x in rest[1:]]
            return emit({"merge": T.merge(db, *ids)} if rest[0] == "merge" else {"reverted": T.revert(db, ids[0]) or ids[0]})
    if args.list:
        print(T.listing(ctx.store(), args.project, args.budget))
        return 0
    if not rest:
        raise ValueError("topic needs a query, --list, backfill, merge or revert")
    print(T.walk(ctx.store(), ctx.state, " ".join(rest), args.project or project_name(Path(args.cwd).expanduser().resolve(), ctx.state), args.budget))
    return 0


def cmd_why(args, ctx):
    import memrove_v3_topics as T
    print(T.why(ctx.store(), ctx.state, args.id, args.budget, raw=args.raw_chars if args.raw else 0, ok=getattr(args, "visible", None)))
    return 0


def cmd_census(args, ctx):
    import sqlite3
    import memrove_v3_census as census
    with sqlite3.connect(f"file:{Path(ctx.state) / 'memory.sqlite3'}?mode=ro", uri=True, timeout=30) as db:
        res = census.census(ctx.state, db, reach=not args.no_reach)
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for name, (n, total) in res["counts"].items():
        bad = res["failing"][name]
        print(f"{name}: {n} of {total}" + (f" ({100 * n / total:.1f}%)" if total else "") + (f"; failing {len(bad)}: {' '.join(bad[:args.limit])}" + (" ..." if len(bad) > args.limit else "") if bad else ""))
    print(json.dumps(res["notes"], ensure_ascii=False))
    return 0


def cmd_provenance(args, ctx):
    import sqlite3
    import time
    import memrove_v3_census as census
    path = Path(ctx.state) / "memory.sqlite3"
    if args.undo:
        with sqlite3.connect(path, timeout=30) as db:
            rep = {}
            return emit({"undone": census.undo(db, args.undo, rep), "torn_lines_skipped": rep["torn"]})
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30) as db:
        plan = census.plan(ctx.state, db)
    out = census.summary(plan, args.sample)
    if args.out:
        Path(args.out).write_text(json.dumps(plan, ensure_ascii=False, indent=1, default=list))
    if args.apply:
        journal = args.journal or str(Path(ctx.state) / f"provenance-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
        rep = {}
        with sqlite3.connect(path, timeout=30) as db:
            out.update(written=census.apply(db, plan, journal, rep), journal=journal)
        out["stale_text_refused"] = len(rep["stale"])
    else:   # dry: the sample is shown with both texts, so the owner can judge the matches before --apply
        import memrove_v3_topics as T
        sample, recs = out.pop("sample"), {}
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30) as db:
            for rid in sample:
                recs[rid] = json.loads(db.execute("SELECT payload FROM records WHERE id=?", (rid,)).fetchone()[0])
        msgs = T.resolve_msgs(ctx.state, [plan["set"][r]["content_msg"] for r in sample])
        out["sample"] = [{"id": r, "how": plan["proposals"][r][1], "record": recs[r].get("text"), "message": (msgs.get(plan["set"][r]["content_msg"]) or {}).get("text")} for r in sample]
    return emit(out, ensure_ascii=False)


def cmd_rules(args, ctx):
    import memrove_v3_rules as R
    cwd = Path(args.cwd).expanduser().resolve()
    project = args.project or project_name(cwd, ctx.state)
    items = R.left_out(ctx.state, project, cwd) if args.left_out else [(i, t, r) for _, t, r, i in R.rules(ctx.state, project, cwd=cwd)]
    ok = getattr(args, "visible", None)
    for i, tag, rule in items:
        if ok and not ok(i):
            continue
        print(f"{i}|{tag or 'global'}|{rule}")
    return 0


def cmd_rule_scope(args, ctx):
    from memrove_v3_projections import update_record
    scope = args.scope.strip()
    import sqlite3
    with sqlite3.connect(f"file:{ctx.state / 'memory.sqlite3'}?mode=ro", uri=True) as db:
        ids = [i for (i,) in db.execute("SELECT id FROM records WHERE id=? OR id LIKE ?", (args.id, args.id + "%"))]
    ids = [args.id] if args.id in ids else ids
    if len(ids) != 1 or not scope:
        print(f"{'no record' if not ids else 'ambiguous prefix'} for {args.id!r}" if scope else "scope is empty", file=sys.stderr)
        return 2
    update_record(ctx.engine(), ids[0], {"rule_scope": scope, **({"rule_audience": args.audience} if args.audience else {})})
    print(f"{ids[0]} -> {scope}" + (f" (audience {args.audience})" if args.audience else ""))
    return 0


def cmd_trigger(args, ctx):
    import memrove_v3_triggers as trig
    if args.list:
        trig.compile(ctx.vault, ctx.state)
        for e in trig.entries(ctx.vault, ctx.state):
            print(f"{e['id']}|{'deny' if e['deny'] else 'warn'}|{','.join(e['tools'])}|{e['match']}|{e['cwd']}|{e['text'][:80]}")
        return 0
    import sqlite3
    if not args.id or not (args.clear or (args.tool and args.match)):
        print("usage: trigger <id> --tool T --match RX [--cwd RX] [--deny] | <id> --clear | --list", file=sys.stderr)
        return 2
    with sqlite3.connect(f"file:{ctx.state / 'memory.sqlite3'}?mode=ro", uri=True) as db:
        ids = [i for (i,) in db.execute("SELECT id FROM records WHERE id=? OR id LIKE ?", (args.id.removeprefix("rec:"), args.id.removeprefix("rec:") + "%"))]
    ids = [args.id.removeprefix("rec:")] if args.id.removeprefix("rec:") in ids else ids
    if len(ids) != 1:
        print(f"{'no record' if not ids else 'ambiguous prefix'} for {args.id!r}", file=sys.stderr)
        return 2
    value = None if args.clear else trig.spec(args.tool, args.match, args.cwd, args.deny)
    trig.set_trigger(ctx.vault, ctx.state, ids[0], value)
    print(f"{ids[0]} -> {'cleared' if args.clear else value}")
    return 0


def cmd_card(args, ctx):
    import memrove_v3_card as card
    from datetime import date
    if args.repair_dates:
        return emit(card.repair_dates(ctx.engine()))
    cwd = Path(args.cwd).expanduser().resolve()
    sid = args.session or current_session(cwd)
    if not sid:
        raise ValueError("no session id: pass --session")
    engine, cid = ctx.engine(), "c-" + sid[:12]
    meta = {"project": args.project or project_name(cwd, ctx.state), "session": sid, "origin": "agent", "origin_type": "agent_inference",
            "valid_from": date.today().isoformat(), "did": args.did, "why": args.why, "open": args.open, "next": args.next}
    card.upsert(engine, cid, meta, card._sources(engine, sid))
    print(cid)
    import memrove_v3_suspense as suspense
    if line := suspense.card_line(engine, meta["project"], sid, getattr(args, "visible", None)):   # counts and ids only; a restricted reader gets the count and the visible pairs
        print(line)
    return 0


def cmd_settle(args, ctx):
    import memrove_v3_suspense as suspense
    modes = [m for m, on in (("replaces", args.replaces), ("rests_on", args.rests_on), ("refines", args.refines), ("contradicts", args.contradicts),
                             ("unrelated", args.unrelated), ("unlink", args.unlink), ("undo", args.undo), ("keep", args.keep), ("retire", args.retire)) if on]
    if len(modes) != 1:
        raise ValueError("pass exactly one of --replaces, --rests-on, --refines, --contradicts, --unrelated, --unlink, --undo, --keep, --retire")
    if (modes[0] in suspense.TYPED or modes[0] == "keep") and not (args.why_link or "").strip():
        raise ValueError(f"--{modes[0].replace('_', '-')} needs --why-link")
    print(suspense.settle(ctx.engine(), args.new, args.neighbour, modes[0], " ".join((args.why_link or "").split()), current_session(Path.cwd())))
    return 0


def cmd_pack(args, ctx):
    import memrove_v3_pack as pack
    try:
        sys.stdout.write(pack.pack(ctx.state, args.arm, args.project, args.prompt, args.as_of, args.exclude_session, args.cap,
                                   args.cache, args.transcripts, ctx.vault))
    except RuntimeError as exc:   # a missing graph module or a spent draft budget: say so for this arm only
        print(str(exc), file=sys.stderr)
        return 2
    return 0


HANDLERS = {"init": cmd_init, "sync": cmd_sync, "wake": cmd_chat, "zoom": cmd_chat, "date": cmd_chat, "chatlog": cmd_chat,
            "rebrief": cmd_rebrief, "incidents-backfill": cmd_incidents_backfill, "doc": cmd_doc, "brief": cmd_brief, "grab": cmd_grab, "project": cmd_project, "graph": cmd_graph,
            "wiki": cmd_wiki, "backup": cmd_backup, "restore": cmd_restore, "preferences": cmd_preferences,
            "recall-stats": cmd_recall_stats, "doctor": cmd_doctor, "companion-compact": cmd_compact,
            "backfill": cmd_backfill, "import-sessions": cmd_import_sessions, "import-chats": cmd_import_chats, "search": cmd_search, "subject": cmd_subject, "reflect": cmd_reflect, "proposals": cmd_proposals, "show": cmd_show, "trace": cmd_trace, "bridge": cmd_bridge,
            "remember": cmd_remember, "reason": cmd_reason, "infer": cmd_infer, "connect": cmd_connect, "topic": cmd_topic, "why": cmd_why, "census": cmd_census, "provenance": cmd_provenance, "settle": cmd_settle, "link": cmd_settle, "rules": cmd_rules, "rule-scope": cmd_rule_scope, "trigger": cmd_trigger, "card": cmd_card, "pack": cmd_pack}




def cmd_dashboard(args, ctx):
    import memrove_v3_dashboard as dashboard
    return dashboard.serve(ctx.state, ctx.core, args.port, not args.no_open)


HANDLERS["dashboard"] = cmd_dashboard
HANDLERS["delete"] = cmd_delete


def resolve_paths(args):
    """-> (vault, state), both absolute; the state must live outside the vault."""
    vault = args.vault.expanduser().resolve()
    if not vault.is_dir():
        raise ValueError("--vault must be an existing directory")
    state = (args.state.expanduser() if args.state else default_state(vault)).resolve()
    if vault == state or vault in state.parents:
        raise ValueError("--state must be outside the vault")
    return vault, state


# Commands a reader below local (opencode, Gemini, a script) may run: chat memory (Claude Code transcripts, external_ok), writes, and the
# record commands that filter by egress. Every other command prints records or write-ups unfiltered, so it is refused (allow-list).
# `reflect` is in the list: the pass sends the model only what the paid tier may see (evaluator.visible), writes only to the local store, and prints counts to a restricted reader.
READER_SAFE = {"init", "sync", "wake", "zoom", "date", "chatlog", "remember", "infer", "connect", "reason", "card", "search", "show", "rules", "reflect", "proposals"}


def _prints_stored(args):
    """Does this command print stored text (chat messages, record bodies, doc sections) to its reader? Not `rules` (standing rules bind), not
    `search --json` (bare JSON), `pack` (replays the push blocks, rules included), not `chatlog prepare|apply` (JSON a transport parses), not the status/JSON-of-ids commands."""
    c = args.command
    if c == "search" and args.json:   # structural JSON (design: "--json output is not framed"): consumers parse it
        return False
    if c == "graph":   # neighbors, hub and related print record text; link, concept, run, backfill and undo print status
        return args.rest[:1] in (["neighbors"], ["hub"], ["related"])
    if c == "topic":   # a query or --list print dated positions and evidence text; backfill, merge, revert and undo-model print JSON
        return args.rest[:1] not in (["backfill"], ["undo-model"], ["merge"], ["revert"])
    if c == "subject":   # a query prints session lines; the --keys/--build/--cards/--merges/--nodes forms print JSON
        return not (args.keys or args.build or args.cards or args.nodes or args.merges)
    return (c in ("wake", "zoom", "search", "show", "doc", "brief", "project", "why", "reason") or (c == "trace" and not args.sync)
            or (c == "chatlog" and args.action == "search") or (c == "trigger" and args.list) or (c == "wiki" and args.action == "evidence"))


def main(argv=None):
    for stream in (sys.stdin,):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parser().parse_args(argv)
    paths = None
    try:
        from memrove_v3_trust import reader_tier
        paths, tier = resolve_paths(args), reader_tier()
        if tier != "local":
            if args.command not in READER_SAFE:
                raise PermissionError(f"`memrove {args.command}` prints records unfiltered; this reader is tier {tier} (not Claude Code, Codex or a terminal). "
                                      "The owner can set MEMROVE_READER=local for a harness that may see every record.")
            args.visible = _record_check(paths[1], tier)
        if sys.stdout.isatty() or not _prints_stored(args):   # a terminal stays plain; a pipe (Claude Code runs commands through one) gets the frame
            return HANDLERS[args.command](args, Context(*paths))
        from memrove_v3_frame import frame   # imported before the command runs: a broken import must not hide the command's own error
        buffered = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffered):
                code = HANDLERS[args.command](args, Context(*paths))
        except BaseException:   # stdout printed before the error can hold stored text: framed too; the error itself goes to stderr unchanged
            text = buffered.getvalue()
            sys.stdout.write(frame(text.rstrip("\n")) + "\n" if text.strip() else text)
            raise
        text = buffered.getvalue()
        sys.stdout.write(frame(text.rstrip("\n")) + "\n" if text.strip() else text)   # whatever the exit code: errors go to stderr, stdout is stored text
        return code
    except Exception as exc:  # no traceback and no input echo: the caller still has its source files
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        if args.command == "reflect" and args.apply and paths:   # the nightly job died before or inside the pass: doctor must hear it
            _reflect_beat(paths[1], exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
