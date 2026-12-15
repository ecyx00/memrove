# memrove

**Local long-term memory for AI coding agents. Plain Markdown, SQLite, standard-library Python, no server.**

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab) ![macOS tested](https://img.shields.io/badge/platform-macOS-lightgrey) ![MIT](https://img.shields.io/badge/license-MIT-green)

Coding agents start every session from scratch. **memrove** captures your sessions, stores decisions with their reasons and dependencies, and surfaces them in future sessions—all locally on your machine.

Works with **Claude Code** and **Codex**, with one-time history imports from **ChatGPT, Cursor, Copilot, OpenCode, NotebookLM, and Antigravity**.

![Memory graph: records, topic hubs, and typed links (labels hidden)](docs/graph.png)

## Why memrove

- **Append-only capture.** Hooks record every session message without rewriting original transcripts.
- **Decisions keep their reasons.** Agents save `decision`, `rejected`, `lesson`, and `preference` records with a required `--why`, source citations, and explicit `--replaces` chains so stale knowledge is marked `REPLACED`.
- **Pull, not prompt bloat.** New sessions receive only a short usage note and the last handoff card. Agents pull context on demand via unified BM25 search across messages, records, and project docs.
- **Local-first & auditable.** Every record is a Markdown file in your vault paired with local SQLite indexes. No cloud sync, no telemetry, no background server.

## Quick start

Requires Python 3.11+ (tested on macOS).

```sh
git clone https://github.com/ecyx00/memrove && cd memrove
python3 scripts/install_v3.py --vault ~/memory --plan   # preview changes
python3 scripts/install_v3.py --vault ~/memory --global # install hooks + ~/.local/bin/memrove
memrove doctor                                          # verify hooks and status
```

Open any project in a new Claude Code or Codex session (in Codex, run `/hooks` to trust the new hooks).

- Set `MEMROVE_NO_LLM=1` to run completely offline with zero model calls (search, records, graph, and dashboard all work without an LLM).
- Add `--launch-agent` on macOS to schedule the nightly catch-up audit.

## Core workflow

```sh
# Search messages, saved records, and project docs in one query
memrove search "websockets sync"
memrove zoom 4 1

# Save a decision with its reason and dependency
memrove remember "Sync over REST every 30s" --kind decision \
  --why "hosting has no sticky sessions" --rests-on none

# Replace an outdated decision (keeps history, marks old record REPLACED)
memrove remember "Sync over websockets with REST fallback" --kind decision \
  --why "moved to sticky-session hosting" --replaces obs-ffc304

# Inspect full provenance or leave a session handoff card
memrove why obs-ffc304
memrove card --did "migrated sync to websockets" --next "add reconnect backoff"
```

Run `memrove --help` for all commands (`brief`, `connect`, `reason`, `infer`, `grab`, `import-sessions`, `import-chats`, `backup`, `restore`, `delete`).

## Local dashboard

```sh
memrove dashboard
```

Starts a token-protected page on `127.0.0.1` with six tabs:

- **Records** — browse, filter, inspect links, and delete records.
- **Chats** — inspect captured and imported sessions by source, hide or erase messages/sessions.
- **Grab** — search, filter by group, and manage captured notes/links/screenshots (`⌃⌥B` on macOS).
- **Personal data** — scan for emails, phone numbers, card numbers (Luhn), and 11-digit IDs, and bulk-erase matches.
- **Audit** — full log of every hide and erase operation.
- **Graph** — interactive record and topic-hub graph with project/kind filters and a `hide labels` toggle.

## Privacy & data control

- All data stays in your vault (Markdown) and local state directory (SQLite).
- Optional Haiku summarization uses your existing Claude Code login; `MEMROVE_NO_LLM=1` disables all network calls.
- `memrove delete <id>` hides a record reversibly (`--undo` restores); `--hard` erases it permanently along with derived copies. Original Claude Code / Codex transcripts and export files are never modified.

## Development

```sh
python3 scripts/test_parallel.py   # offline test suite (no network, no model calls)
```

## License

MIT. See [LICENSE](LICENSE).
