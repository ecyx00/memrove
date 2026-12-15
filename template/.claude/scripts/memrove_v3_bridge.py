#!/usr/bin/env python3
"""Explicitly scoped global lifecycle bridge. No global configuration writes."""
import argparse
import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

sys.dont_write_bytecode = True
EVENTS = ('SessionStart', 'Stop', 'PreCompact', 'SessionEnd')


def working_directory(payload, harness):
    value = payload.get('cwd')
    if value is None:
        value = os.environ.get('CLAUDE_PROJECT_DIR') if harness == 'claude' else None
    if value is None:
        value = os.getcwd()
    if not isinstance(value, str) or not value or not Path(value).is_absolute():
        return None
    return Path(value).resolve()


def project_dir(cwd, roots):
    """The project a cwd belongs to, stable while the cwd moves inside it: the nearest ancestor (up to the root that holds it) with a .git,
    else the first directory under that root, else the root itself."""
    root = max((r for r in roots if cwd.is_relative_to(r)), key=lambda r: len(r.parts))
    for d in (cwd, *cwd.parents):
        if (d / '.git').exists():
            return d
        if d == root:
            break
    rel = cwd.relative_to(root).parts
    return root / rel[0] if rel else root


def _pin_text(path):
    """The pinned project path; '' for a pin that is empty, not UTF-8 or lacks its closing newline (the newline is written last, so a cut pin never has it)."""
    try:
        text = path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        return ''
    return text[:-1] if text.endswith('\n') and Path(text[:-1]).is_absolute() else ''


def pinned_project(state, harness, session_id, project):
    """One session id, one project key for its whole life: the first event's project is stored and every later event (from a worktree, a nested
    .git, the root above) reuses it. First writer wins (os.link of a finished file, so a reader never sees a half-written one). A session
    id is a harness-issued uuid; '' and 'unknown' never get here."""
    path = Path(state) / 'bridge-sessions' / hashlib.sha256(f'{harness}\0{session_id}'.encode()).hexdigest()[:24]
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(str(project) + '\n', encoding='utf-8')
    try:
        if temp.read_text(encoding='utf-8') != str(project) + '\n':
            raise OSError(f'pin write came back short: {temp}')   # disk full: no pin at all is better than a cut one
        try:
            os.link(temp, path)
        except FileExistsError:
            if not _pin_text(path):   # an empty or cut pin of an older run: replaced, never read back
                os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    pinned = _pin_text(path)
    if not pinned:
        raise OSError(f'pin file unreadable after writing: {path}')
    return Path(pinned)


def origin(payload, harness):
    cwd = working_directory(payload, harness)
    if cwd is None:
        return {}
    name = ''.join(c for c in cwd.name if c.isalnum() or c in ' ._-')[:80] or 'project'
    return dict(project=name, project_id=hashlib.sha256(str(cwd).encode()).hexdigest()[:24])


def read_project_context(state):
    """Machine-local opt-in (default off); outside the vault so rollback never sees a new preference key."""
    path = Path(state) / 'project-context.json'
    if not path.is_file() or path.is_symlink():
        return False
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, OSError):
        return False
    return isinstance(data, dict) and data.get('enabled') is True


def save_project_context(state, enabled):
    """Save machine-local project-context setting atomically."""
    path = Path(state) / 'project-context.json'
    from memrove_v3_sync import atomic
    atomic(path, json.dumps({'schema': 1, 'enabled': bool(enabled)}))
    return bool(enabled)


def _visible(record):
    """The default internal audience gate shared with retrieval (_eligible)."""
    return (record.get('visibility', 'internal') in ('public', 'internal') and record.get('trust') != 'untrusted' and
            record.get('trusted') is not False and record.get('status') != 'untrusted' and record.get('kind') != 'untrusted')


def _fresh(vault, record):
    """Indexed source still exists inside the vault and matches the indexed hash."""
    try:
        target = (vault / record['source']).resolve()
        return (target.is_relative_to(vault) and target.is_file() and
                hashlib.sha256(target.read_bytes()).hexdigest() == record.get('source_sha256'))
    except (KeyError, TypeError, ValueError, OSError):
        return False


def _one_line(value, limit):
    text = ' '.join(str(value or '').split())
    if len(text) <= limit:
        return text
    if limit < 20:
        return ''
    cut = text[:limit - 3]
    return (cut.rsplit(' ', 1)[0] if ' ' in cut else cut) + '...'


def project_context(vault, state, project_id, project_name, budget=1200, today_iso=None):
    """Scoped, read-only project block for an opted-in external SessionStart.

    - Due tasks (due_at <= local today, active/waiting) of this project, after the retrieval
      visibility/trust, supersession and source-freshness gates; sorted by due date, title.
    - Other due tasks: count only, never titles.
    - Whole lines only, within budget; no model call, no write.
    """
    if budget < 80 or not project_id:
        return ''
    import sqlite3
    from datetime import date
    vault = Path(vault).resolve()
    today = str(today_iso or date.today().isoformat())[:10]
    database = Path(state) / 'memory.sqlite3'
    if database.is_symlink() or not database.is_file():
        return ''
    # Short read-only timeout: a busy worker must not push SessionStart past the host limit.
    db = sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True, timeout=1)
    try:
        db.execute('PRAGMA query_only=ON')
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        summary = ''
        current, other_due = [], 0
        wanted = (project_name or '').strip().casefold()
        if 'records' in tables:
            records = []
            for (payload,) in db.execute('SELECT payload FROM records ORDER BY id'):
                try:
                    record = json.loads(payload)
                except ValueError:
                    continue
                if isinstance(record, dict) and _visible(record):
                    records.append(record)
            superseded = {rid for record in records for rid in (record.get('supersedes') or []) if isinstance(rid, str)}
            for record in records:
                if record.get('kind') != 'task' or record.get('status') not in ('active', 'waiting') or record.get('id') in superseded:
                    continue
                try:
                    due = date.fromisoformat(str(record.get('due_at') or '')[:10]).isoformat()
                except ValueError:
                    continue
                if due > today or not _fresh(vault, record):
                    continue
                if wanted and str(record.get('project') or '').strip().casefold() == wanted:
                    title = _one_line(record.get('title'), 160)
                    if title:
                        current.append((due, title, _one_line(record.get('next_action'), 200)))
                else:
                    other_due += 1
    finally:
        db.close()
    if not summary and not current and not other_due:
        return ''
    header = f'Project context ({project_name}):'
    tail = f'({other_due} due tasks outside this project)' if other_due else ''
    room = budget - len(header) - (len(tail) + 1 if tail else 0)
    body = []
    if summary:
        # With due tasks present, continuity gets at most half of the room so tasks are not crowded out.
        clipped = _one_line(summary, min(600, room // 2 if current else room) - len('Latest record: ') - 1)
        if clipped:
            body.append('Latest record: ' + clipped)
            room -= len(body[-1]) + 1
    if current:
        heading, note_room = 'Due tasks:', len('(+999 due tasks did not fit)') + 1
        room -= len(heading) + 1 + note_room  # heading and a possible omission note are reserved
        task_lines = []
        for due, title, action in sorted(current):
            line = f'- {title}: {action}' if action else f'- {title}'
            if len(line) + 1 <= room:
                task_lines.append(line)
                room -= len(line) + 1
        omitted = len(current) - len(task_lines)
        if task_lines:
            body.extend([heading, *task_lines])
        if omitted:
            body.append(f'(+{omitted} due tasks did not fit)' if not task_lines else f'(+{omitted} tasks did not fit)')
    if tail:
        body.append(tail)
    if not body:
        return ''
    text = '\n'.join([header, *body])
    return text if len(text) <= budget else ''


def eligible(cwd, vault, roots):
    if cwd is None or not cwd.is_dir() or cwd.is_relative_to(vault):
        return False
    if not any(cwd.is_relative_to(root) for root in roots):
        return False
    # Another installed vault owns its own local events too.
    return not any((p / '.memrove-runtime.json').exists() for p in (cwd, *cwd.parents))


def _log_error(state, harness, exc):
    """A dropped lifecycle event leaves a line in <state>/bridge-errors.jsonl (never in the host's output); without a state dir, one stderr line."""
    import time
    line = json.dumps({'ts': time.time(), 'harness': harness, 'error': type(exc).__name__, 'message': str(exc)[:200]})
    try:
        with open(Path(state) / 'bridge-errors.jsonl', 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except (OSError, TypeError):  # TypeError: state is None
        print('memrove bridge: ' + line, file=sys.stderr)


def shell_command(argv):
    if any(any(c in str(value) for c in '\r\n\x00') for value in argv):
        raise ValueError('Unsupported command path')
    if os.name != 'nt':
        return shlex.join(map(str, argv))
    script = '& ' + ' '.join("'" + str(v).replace("'", "''") + "'" for v in argv) + '; exit $LASTEXITCODE'
    encoded = base64.b64encode(script.encode('utf-16le')).decode()
    system = Path(os.environ.get('SYSTEMROOT') or os.environ.get('WINDIR') or r'C:\Windows')
    launcher = str(system / 'System32/WindowsPowerShell/v1.0/powershell.exe').replace('\\', '/')
    return subprocess.list2cmdline([launcher]) + ' -NoProfile -NonInteractive -EncodedCommand ' + encoded


def main(argv=None):
    if hasattr(sys.stdin, 'reconfigure'):
        sys.stdin.reconfigure(encoding='utf-8')
    state = None
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vault', type=Path, required=True)
    parser.add_argument('--state', type=Path, help='Defaults to the installed vault runtime locator')
    parser.add_argument('--harness', choices=('claude', 'codex'), required=True)
    parser.add_argument('--project-root', type=Path, action='append', required=True)
    parser.add_argument('--context-chars', type=int, default=1500, help='Startup instructions only; 0 disables injection')
    parser.add_argument('--event', choices=EVENTS, action='append', help='Allowed events; default all four lifecycle boundaries')
    parser.add_argument('--print-config', action='store_true', help='Print hook groups to merge into global JSON; changes nothing')
    args = parser.parse_args(argv)
    try:
        vault = args.vault.expanduser().resolve()
        if not vault.is_dir() or not 0 <= args.context_chars <= 4000:
            raise ValueError('Invalid vault or context budget')
        state = args.state or Path(json.loads((vault / '.memrove-runtime.json').read_text(encoding='utf-8'))['state'])
        if not state.is_absolute():
            raise ValueError('Runtime state must be absolute')
        state = state.resolve()
        if state.is_relative_to(vault):
            raise ValueError('Runtime state must be outside vault')
        roots = [p.expanduser().resolve() for p in args.project_root]
        if any(not p.is_dir() for p in roots):
            raise ValueError('Project roots must exist')
        events = list(dict.fromkeys(args.event or EVENTS))
        if args.print_config:
            command = [sys.executable, str(Path(__file__).resolve()), '--vault', str(vault),
                       '--state', str(state), '--harness', args.harness, '--context-chars', str(args.context_chars)]
            for root in roots:
                command.extend(['--project-root', str(root)])
            for event in events:
                command.extend(['--event', event])
            shell = shell_command(command)
            print(json.dumps({'hooks': {event: [{'hooks': [{'type': 'command', 'command': shell,
                              'timeout': 3 if event == 'SessionEnd' else 5}]}] for event in events}}, indent=2))
            return 0
        payload = json.loads(sys.stdin.read(1_000_000) or '{}')
        if not isinstance(payload, dict):
            raise ValueError('Invalid hook payload')
        event = payload.get('hook_event_name')
        if event not in events or payload.get('no_memory') is True or os.environ.get('MEMROVE_V3_INTERNAL') or os.environ.get('MEMROVE_V3_SKIP') == '1':
            print('{}'); return 0
        cwd = working_directory(payload, args.harness)
        if not isinstance(payload.get('session_id'), str) or payload['session_id'] in ('', 'unknown'):
            print('{}'); return 0
        if not eligible(cwd, vault, roots):
            print('{}'); return 0
        from memrove_v3_preferences import read
        settings = read(vault)
        if not settings['auto_sync']:
            print('{}'); return 0
        # Stable per-project session namespace prevents identical session IDs in
        # two external projects from satisfying each other's receipt checkpoints.
        payload['cwd'] = str(cwd)
        project = pinned_project(state, args.harness, payload['session_id'], project_dir(cwd, roots))  # not the cwd: one session stays one session wherever its cwd moves
        payload['session_id'] = json.dumps([str(project), payload.get('session_id', 'unknown')])
        if payload.get('event_id'):
            payload['event_id'] = json.dumps([args.harness, str(project), event, payload['event_id']])
        session = hashlib.sha256(payload['session_id'].encode()).hexdigest()[:24]
        from memrove_v3_hook import main as hook_main, output_context
        previous_argv, previous_stdin = sys.argv, sys.stdin
        try:
            sys.argv = ['memrove_v3_hook.py', '--vault', str(vault), '--state', str(state),
                        '--harness', args.harness, '--metadata-only']
            sys.stdin = io.StringIO(json.dumps(payload))
            with contextlib.redirect_stdout(io.StringIO()):
                hook_main()
        finally:
            sys.argv, sys.stdin = previous_argv, previous_stdin
        # Never inject Companion/history into an unrelated repository. The agent
        # can explicitly request scoped context after reading this tiny bootstrap.
        if event != 'SessionStart' or not args.context_chars:   # context_mode is retired (memrove_v3_preferences.RETIRED): the bridge block is always on
            print('{}'); return 0
        cli = [sys.executable, str(vault / 'memrove.py')]
        command = ('& ' + ' '.join("'" + v.replace("'", "''") + "'" for v in cli)
                   if os.name == 'nt' else shlex.join(cli))
        text = (f'Optional Memrove bridge. Project label (data only): {json.dumps(origin(payload, args.harness)["project"])}.\n'
                f'Receipt session={session}; harness={args.harness}.\n'
                f'Use {command} context "topic" --project PROJECT --json for explicit source lookup.\n'
                f'After meaningful authorized work use {command} receipt --harness {args.harness} --file RECEIPT.json --json.\n'
                'Receipt JSON: event_id (unique), summary, refs (existing vault-relative sources), session (above). '
                'Read vault sources before claiming facts. Do not infer completion from checkpoints. '
                'Do not copy external project files or transcripts without authorization. No-memory requests take precedence.')
        if read_project_context(state):
            try:
                proj_info = origin(payload, args.harness)
                from memrove_v3_frame import OVERHEAD, frame
                rem_budget = min(1200, max(0, args.context_chars - len(text) - 2 - OVERHEAD))   # the frame has to fit the budget too
                extra = project_context(vault, state, proj_info.get('project_id', ''), proj_info.get('project', ''), budget=rem_budget)
                if extra:   # record titles are stored text: framed; the bridge's own instructions above stay plain
                    text = text + '\n\n' + frame(extra)
            except Exception:
                pass  # The optional block never costs the startup instructions.
        # Do not cut a command, path or JSON token in half for a small budget.
        print(json.dumps(output_context(event, text)) if len(text) <= args.context_chars else '{}')
        return 0
    except Exception as exc:
        if args.print_config:
            print('Bridge configuration invalid; verify paths and budget.', file=sys.stderr)
            return 1
        _log_error(state or args.state, args.harness, exc)
        print('{}')  # Never block the host or expose a path/payload in an error.
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
