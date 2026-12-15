#!/usr/bin/env python3
"""Subject layer: `keys` writes only missing session keys and leaves every other byte alone; a query's cut reaches a session that shares no word with it."""
import array
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'template/.claude/scripts'))
sys.dont_write_bytecode = True
import memrove_v3_chatlog as chatlog
import memrove_v3_chatsearch as cs
import memrove_v3_imports as imports
import memrove_v3_subject as subject

UUID = '0a1b2c3d-0000-4000-8000-000000000001'


class FakeEmbedder:
    name = 'fake'

    def embed(self, texts):   # the vector knows what the words do not: gamma sits next to alpha, a zeta note is alpha-ish but farther out, beta and delta are another topic
        out = []
        for t in texts:
            v = [0.8, 0.6, 0, 0] if 'zeta' in t else [0.99, 0.1, 0, 0] if 'gamma' in t else [1.0, 0, 0, 0] if 'alpha' in t else [0, 1.0, 0, 0]
            v[2 + len(t) % 2] = 0.01
            n = math.sqrt(sum(x * x for x in v))
            out.append(array.array('f', (x / n for x in v)))
        return out

    embed_query = embed   # the query is one more text; its vector is gamma's, so zeta (far out) stays under the threshold


class SubjectTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='v3-subject-')
        self.addCleanup(self.tmp.cleanup)
        self.state, self.home = Path(self.tmp.name) / 'state', Path(self.tmp.name) / 'home'

    def test_keys_only_missing_lines(self):
        main = self.state / 'chatlog' / 'main'
        main.mkdir(parents=True)
        (self.home / '.claude/projects/p').mkdir(parents=True)
        (self.home / '.claude/projects/p' / (UUID + '.jsonl')).write_text(json.dumps({'uuid': 'u-1'}) + '\n')
        rows = [{'i': 0, 'kind': 'user', 'text': 'a', 'size': 7, 'date': 'd', 'src': 'claude', 'k': 'c:u-1#1'},
                {'i': 1, 'kind': 'user', 'text': 'b', 'size': 7, 'date': 'd', 'src': 'codex', 'k': 'x:sess-9:44'},
                {'i': 2, 'kind': 'user', 'text': 'c', 'size': 7, 'date': 'd', 'src': 'antigravity', 'k': 'a:brain-3:7'},
                {'i': 3, 'kind': 'user', 'text': 'd', 'size': 7, 'date': 'd', 'src': 'claude', 'k': 'c:gone'},
                {'i': 4, 'kind': 'user', 'text': 'e', 'size': 7, 'date': 'd', 'src': 'claude', 'k': 'c:u-2', 'sid': 'kept'}]
        path = main / '2026-11-01.jsonl'
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        out = subject.keys(self.state, self.home)
        self.assertEqual(out['keyed'], {'claude': 1, 'codex': 1, 'antigravity': 1})
        self.assertEqual(sum(out['keyless'].values()), 1)
        got = [json.loads(l) for l in path.read_text().splitlines()]
        self.assertEqual([r.get('sid') for r in got], [UUID, 'sess-9', 'brain-3', None, 'kept'])
        self.assertEqual({k: v for k, v in got[0].items() if k != 'sid'}, rows[0])
        self.assertEqual(subject.keys(self.state, self.home)['keyed'], {})

    def test_resumed_uuid_goes_to_the_session_where_it_first_appears(self):
        main = self.state / 'chatlog' / 'main'
        main.mkdir(parents=True)
        proj = self.home / '.claude/projects/p'
        proj.mkdir(parents=True)
        early, late = '0a1b2c3d-0000-4000-8000-0000000000ff', '0a1b2c3d-0000-4000-8000-000000000001'   # `late` sorts first by name but resumed `early`
        for sid, stamp in ((early, '2026-10-08T18:00:00Z'), (late, '2026-10-08T18:00:00Z')):
            (proj / (sid + '.jsonl')).write_text(json.dumps({'uuid': 'u-1', 'timestamp': stamp}) + '\n')
        os.utime(proj / (early + '.jsonl'), (1, 1))   # the session the other resumed from stopped writing first
        rows = [{'i': 0, 'kind': 'user', 'text': 'a', 'size': 7, 'date': 'd', 'src': 'claude', 'k': 'c:u-1#1'},
                {'i': 1, 'kind': 'user', 'text': 'b', 'size': 7, 'date': 'd', 'src': 'claude', 'k': 'c:u-1#2', 'sid': late}]   # an old backfill took the wrong one
        path = main / '2026-11-01.jsonl'
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        self.assertEqual(subject.keys(self.state, self.home, dry_run=True)['rekeyed'], 1)
        self.assertEqual(path.read_text(), ''.join(json.dumps(r) + '\n' for r in rows))   # a dry run writes nothing
        out = subject.keys(self.state, self.home)
        self.assertEqual((out['keyed'], out['rekeyed'], out['ambiguous']), ({'claude': 1}, 1, 1))
        self.assertEqual([json.loads(l)['sid'] for l in path.read_text().splitlines()], [early, early])
        self.assertEqual(subject.keys(self.state, self.home)['rekeyed'], 0)

    def _imports(self, rows):
        db = imports._db(self.state)
        for s, w in rows:
            for j in range(2):
                text = f'{w} notes number {j} about the same long plan of mine'
                db.execute('INSERT INTO x(id, src, session, project, date, kind, text) VALUES (?,?,?,?,?,?,?)', (f'x-{s}{j}', 'chatgpt', s, '', f'2026-01-0{j + 1}T10:00:00', 'user', text))
                db.execute('INSERT INTO xfts(rowid, folded) VALUES (last_insert_rowid(), ?)', (cs.index_text(text),))
        db.commit()
        db.close()

    def test_strong_sessions_listed_weak_counted(self):
        self._imports([('a1', 'alpha'), ('a2', 'alpha zeta'), ('a3', 'gamma')] + [(f'b{i}', 'beta') for i in range(9)])
        subject.build(self.state, FakeEmbedder(), tree=False)
        lines, named = subject.full(self.state, 'alpha', FakeEmbedder())
        self.assertEqual(named, {'chatgpt:a1', 'chatgpt:a2'})   # a1, a2 hold a rare word with mass; a3 has one window near the query and no word
        self.assertTrue(lines[0].startswith('subject: 2 sessions') and len(lines) == 4)
        self.assertIn('alpha notes number', lines[1])   # the best window phrase, not the first line
        self.assertTrue(lines[3].startswith('+ 1 weaker sessions'))
        self.assertEqual(len(subject.full(self.state, 'alpha', FakeEmbedder(), top=1)[0]), 3)   # header, one line, the weak count
        words, _ = subject.arm(subject.evidence(self.state, 'alpha', FakeEmbedder()), 'words')
        dense, _ = subject.arm(subject.evidence(self.state, 'alpha', FakeEmbedder()), 'dense')
        self.assertEqual(sorted(words), ['chatgpt:a1', 'chatgpt:a2'])
        self.assertEqual(sorted(dense[:3]), ['chatgpt:a1', 'chatgpt:a2', 'chatgpt:a3'])   # meaning reaches the session without the word

    def test_subject_syncs_the_word_index(self):
        main = self.state / 'chatlog' / 'main'
        main.mkdir(parents=True)
        rows = [{'i': 3 * s + j, 'kind': 'user', 'text': f'{"alpha" if s < 2 else "beta"} notes number {j} about the same long plan of mine', 'size': 9, 'date': '2026-11-01T10:00:00',
                 'src': 'claude', 'k': f'c:u{s}{j}', 'sid': f's{s}'} for s in range(10) for j in range(3)]
        (main / '2026-11-01.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        subject.build(self.state, FakeEmbedder(), tree=False)
        self.assertFalse((self.state / 'chatlog' / 'search.db').exists())   # no `search` ran: the word index is empty or missing
        self.assertEqual(subject.full(self.state, 'alpha', FakeEmbedder())[1], {'claude:s0', 'claude:s1'})

if __name__ == '__main__':
    unittest.main()
