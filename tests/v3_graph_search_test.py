#!/usr/bin/env python3
"""`memrove search` follows graph_edges: neighbour lines under a hit, edge order, the newer record first, a size cap; `show` lists edges."""
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'template/.claude/scripts'))
sys.dont_write_bytecode = True
import memrove_v3_chatlog as chatlog  # noqa: E402
import memrove_v3_chatsearch as cs  # noqa: E402
import memrove_v3_docsearch as docsearch  # noqa: E402


class GraphSearchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='v3-graph-search-')
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)
        self.db = sqlite3.connect(self.state / 'memory.sqlite3')
        self.db.execute('CREATE TABLE records(id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
        self.db.execute('CREATE TABLE graph_nodes(id TEXT PRIMARY KEY, kind TEXT, name TEXT, why TEXT, prov TEXT, at TEXT)')
        self.db.execute('CREATE TABLE graph_edges(src TEXT, dst TEXT, type TEXT, why TEXT, prov TEXT, at TEXT, PRIMARY KEY(src,dst,type))')
        patch = mock.patch.object(docsearch, 'repos', return_value=[])   # search walks every docs/*.md of the repos on this machine: none here
        patch.start()
        self.addCleanup(patch.stop)
        old = cs.GRAPH_SHARE   # the share is of the plain output, which is one short line here (no docs tail): give the order tests room
        cs.GRAPH_SHARE = 5.0
        self.addCleanup(setattr, cs, 'GRAPH_SHARE', old)
        chatlog.append(self.state, [{'kind': 'user', 'text': 'unrelated chatter', 'date': '2026-10-07T10:00:00+00:00'}])

    def rec(self, rid, text, **kw):
        body = {'kind': 'decision', 'status': 'active', 'source': 'notes/observed/decision/x.md', 'valid_from': '2026-10-05', 'text': text, **kw}
        self.db.execute('INSERT INTO records VALUES (?,?)', (rid, json.dumps(body)))

    def edge(self, src, dst, typ, why='because of the shared topic'):
        self.db.execute('INSERT INTO graph_edges VALUES (?,?,?,?,?,?)', (src, dst, typ, why, '{}', '2026-10-06'))

    def search(self, q='zebra', **kw):
        self.db.commit()
        kw.setdefault('expand', True)   # the extras are off by default; these tests run them on unless a test says expand=False
        return cs.search(self.state, q, **kw)

    def test_neighbour_lines_follow_the_hit(self):
        self.rec('a', 'zebra cache decision')
        self.rec('b', 'redis is the store', title='Redis store')
        self.edge('a', 'b', 'relates', 'both pick the cache store')
        lines = self.search(expand=False).splitlines()   # with the extras on, the next-command line may take this relates line's room
        self.assertTrue(lines[0].startswith('rec:a|'))
        self.assertEqual(lines[1], '  > relates rec:b Redis store - both pick the cache store')

    def test_order_and_cap_of_two_neighbours(self):
        self.rec('a', 'zebra cache decision')
        for n, t in (('r', 'relates'), ('p', 'contradicts'), ('s', 'answers')):
            self.rec(n, f'other {n}')
            self.edge('a', n, t)
        self.db.execute("INSERT INTO graph_nodes VALUES ('concept:cache','concept','Cache','w','{}','x')")
        self.edge('a', 'concept:cache', 'part_of')
        lines = [x for x in self.search().splitlines() if x.startswith('  >')]
        self.assertEqual([l.split()[1] for l in lines], ['contradicts', 'answers'])   # supersedes/contradicts/answers before part_of before relates, two at most

    def test_part_of_before_relates(self):
        self.rec('a', 'zebra cache decision')
        self.rec('r', 'other r')
        self.db.execute("INSERT INTO graph_nodes VALUES ('concept:cache','concept','Cache','w','{}','x')")
        self.edge('a', 'r', 'relates')
        self.edge('a', 'concept:cache', 'part_of')
        self.assertEqual([l.split()[1] for l in [x for x in self.search(expand=False).splitlines() if x.startswith('  >')]], ['part_of', 'relates'])

    def test_newer_record_first_and_old_marked_replaced(self):
        self.rec('old', 'zebra cache uses memcached')
        self.rec('new', 'we moved the store to redis')
        self.edge('new', 'old', 'supersedes', 'redis replaced memcached')
        lines = [l for l in self.search().splitlines() if not l.startswith('  >')]
        self.assertTrue(lines[0].startswith('rec:new|'))
        self.assertTrue(lines[1].startswith('rec:old|') and '[replaced by rec:new]' in lines[1])

    def test_hidden_neighbour_is_not_shown(self):
        self.rec('a', 'zebra cache decision')
        self.rec('x', 'private one', visibility='private')
        self.rec('y', 'dropped one', status='dropped_llm')
        self.edge('a', 'x', 'relates')
        self.edge('a', 'y', 'relates')
        self.assertNotIn('  >', self.search())

    def test_added_text_is_capped_at_40_percent(self):
        cs.GRAPH_SHARE = 0.4
        for i in range(4):
            self.rec(f'h{i}', 'zebra cache decision ' + 'word ' * 30 + str(i))
            for j in range(2):
                self.rec(f'n{i}{j}', 'neighbour ' + 'long text ' * 20, title='T' * 70)
                self.edge(f'h{i}', f'n{i}{j}', 'relates', 'w' * 80)
        out = self.search(expand=False)
        added = sum(len(l) + 1 for l in out.splitlines() if l.startswith('  >'))
        base = len(out) - added
        self.assertGreater(added, 0)
        self.assertLessEqual(added, 0.4 * base)

    def test_graph_never_drops_a_plain_hit(self):
        self.rec('old', 'zebra cache uses memcached')
        self.rec('new', 'we moved the store to redis')
        self.rec('c', 'zebra cache other')
        self.rec('n', 'neighbour', title='N')
        self.edge('new', 'old', 'supersedes')
        self.edge('c', 'n', 'relates')
        ids = lambda out: {l.split('|')[0] for l in out.splitlines() if l and not l[0].isspace() and '|' in l}
        with_graph = ids(self.search())
        cs_graph = cs.graph
        cs.graph = lambda state, rows, room, history=False, *a: (rows, {})
        try:
            plain = ids(self.search())
        finally:
            cs.graph = cs_graph
        self.assertTrue(plain <= with_graph and with_graph - plain == {'rec:new'})

    def topic(self, tid, name, rids, status='verified'):
        self.db.execute("CREATE TABLE IF NOT EXISTS topics (id INTEGER PRIMARY KEY, project TEXT NOT NULL, name TEXT NOT NULL, title TEXT NOT NULL DEFAULT '', aliases TEXT NOT NULL DEFAULT '[]', "
                        "parent INTEGER, status TEXT NOT NULL DEFAULT 'active', merged_into INTEGER, rev INTEGER NOT NULL DEFAULT 0, origin TEXT NOT NULL DEFAULT '', ts TEXT NOT NULL DEFAULT '')")
        self.db.execute('CREATE TABLE IF NOT EXISTS topic_attach (record_id TEXT PRIMARY KEY, topic_id INTEGER NOT NULL, via TEXT NOT NULL, status TEXT NOT NULL, q_ok INTEGER NOT NULL DEFAULT 0, '
                        'rev_seen INTEGER NOT NULL DEFAULT 0, merge_id INTEGER, ts TEXT NOT NULL DEFAULT "")')
        self.db.execute('INSERT OR IGNORE INTO topics (id, project, name) VALUES (?,?,?)', (tid, '', name))
        for rid in rids:
            self.db.execute('INSERT INTO topic_attach (record_id, topic_id, via, status) VALUES (?,?,?,?)', (rid, tid, 'backfill', status))

    def topic_search(self, status, width=70, **kw):
        """Hit `a` has a contradicts neighbour and a relates one (title `width` characters) and sits on topic 7 with 4 positions."""
        self.rec('a', 'zebra cache decision')
        self.rec('c', 'other view', title='Other view')
        self.rec('r1', 'related', title='R' * width)
        self.edge('a', 'c', 'contradicts', 'they disagree')
        self.edge('a', 'r1', 'relates', 'w' * 50)
        for n, day in (('p1', '2026-10-01'), ('p2', '2026-10-02'), ('p3', '2026-10-03'), ('p4', '2026-10-04')):
            self.rec(n, f'position {n}', valid_from=day)
        self.topic(7, 'cache', ['a'], status)
        self.topic(7, 'cache', ['p1', 'p2', 'p3', 'p4'], 'verified')
        return self.search(**kw)

    def test_verified_topic_shows_its_newest_three_positions(self):
        out = self.topic_search('verified')
        pos = [l for l in out.splitlines() if l.startswith('  ~')]
        self.assertEqual([l.split()[4] for l in pos], ['rec:p4', 'rec:p3', 'rec:p2'])   # newest first, at most 3, the hit itself not repeated
        self.assertIn('  > contradicts rec:c', out)   # a contradicts line is never cut

    def test_unverified_attach_gets_no_expansion(self):
        self.assertIn('  ~', self.topic_search('verified'))   # the same store with a verified hit attach does expand
        self.db.execute("UPDATE topic_attach SET status='candidate' WHERE record_id='a'")
        out = self.search()
        self.assertNotIn('  ~', out)
        self.assertIn('  > relates rec:r1', self.search(expand=False))   # nothing was displaced for the positions: only the next-command line took the room
        self.assertTrue(out.endswith('next: memrove why rec:a'))

    def test_a_candidate_position_is_not_shown(self):
        self.topic_search('verified')
        self.db.execute("UPDATE topic_attach SET status='candidate' WHERE record_id='p4'")
        out = self.search()
        self.assertIn('rec:p3', out)
        self.assertNotIn('rec:p4', out)

    def test_no_growth_relates_lines_make_room_and_no_direct_line_is_cut(self):
        on = self.topic_search('verified')
        off = self.search(expand=False)
        self.assertLessEqual(len(on), len(off))
        self.assertNotIn('  > relates', on)   # the relates line made room for the positions
        keep = lambda t: [l for l in t.splitlines() if not l.startswith(('  ~', '  > relates'))]
        self.assertEqual(keep(on), keep(off))   # direct hits and the contradicts line, in place
        miss = self.search('zebra qqqqq')   # the unmatched line is an extra too: it takes room from the relates line, so it stays inside the off text
        self.assertIn('unmatched: qqqqq', miss)
        self.assertLessEqual(len(miss), len(self.search('zebra qqqqq', expand=False)))
        self.db.execute('DELETE FROM graph_edges WHERE type=?', ('relates',))
        self.assertNotIn('  ~', self.search())   # no relates line, no room: the same text as with the switch off
        self.assertEqual(self.search(), self.search(expand=False))
        self.assertEqual(self.search('zebra qqqqq'), self.search('zebra qqqqq', expand=False))   # and the unmatched line is dropped, not squeezed in

    def test_positions_are_cut_when_the_relates_line_is_short(self):
        short = self.topic_search('verified', width=10)
        off = self.search(expand=False)
        self.assertLessEqual(len(short), len(off))
        n = len([l for l in short.splitlines() if l.startswith('  ~')])
        self.assertTrue(0 < n < 3)   # the short relates line frees room for fewer than three lines

    def test_switch_off_is_the_text_without_the_extras(self):
        on = self.topic_search('verified', q='zebra qqqqq')
        off = self.search('zebra qqqqq', expand=False)
        self.assertTrue('  ~' in on and 'unmatched:' in on)
        self.assertFalse(any(l.startswith(('  ~', 'unmatched:')) for l in off.splitlines()))
        self.assertIn('  > relates rec:r1', off)
        self.db.commit()
        for val, want in ((None, off), ('0', off), ('1', on)):   # unset means off; 1 turns the extras on
            with mock.patch.dict('os.environ'):
                os.environ.pop('MEMROVE_SEARCH_EXPAND', None)
                if val:
                    os.environ['MEMROVE_SEARCH_EXPAND'] = val
                self.assertEqual(cs.search(self.state, 'zebra qqqqq'), want, val)

    def test_unmatched_words_are_listed_and_matched_ones_are_not(self):
        self.rec('a', 'zebra cache decision')
        self.rec('r1', 'related', title='R' * 70)
        self.edge('a', 'r1', 'relates', 'w' * 50)   # the room the unmatched line needs
        self.assertIn('unmatched: qqqqq (', self.search('zebra qqqqq'))
        self.assertNotIn('unmatched', self.search('zebra cache'))
        self.assertNotIn('unmatched', self.search('zebra cacheing'))   # a long word is cut to its stem and matched as a prefix
        self.assertEqual(self.search('qqqqq'), 'no message matches\nunmatched: qqqqq (in no message or record; rephrase)')   # no hit: the one answer that may grow
        self.assertEqual(self.search('qqqqq', expand=False), 'no message matches')
        many = self.search('zebra ' + ' '.join(f'qq{c}x' for c in 'abcdefgh'))   # 8 unmatched words: 6 named, the rest counted
        self.assertIn('qqfx', many)
        self.assertNotIn('qqgx', many)
        self.assertIn('+2 more (', many)

    def test_no_hit_answer_names_at_most_six_unmatched_words(self):
        words = ' '.join(f'qq{c}x' for c in 'abcdefgh')
        out = self.search(words).splitlines()
        self.assertEqual(out[0], 'no message matches')
        self.assertEqual(len(out), 2)
        self.assertIn('qqfx', out[1])
        self.assertNotIn('qqgx', out[1])
        self.assertIn('+2 more', out[1])

    def test_next_command_line_ends_the_answer_only_where_it_applies_and_fits(self):
        out = self.topic_search('verified', width=10)   # a decision hit, a relates line to make room, positions already name the topic
        off = self.search(expand=False)
        self.assertEqual(out.splitlines()[-1], 'next: memrove why rec:a')
        self.assertLessEqual(len(out), len(off))
        self.assertEqual(len([l for l in out.splitlines() if l.startswith('next:')]), 1)
        self.db.execute("UPDATE topic_attach SET status='candidate' WHERE record_id IN ('p1','p2','p3','p4')")   # no position can show: the topic is named instead
        self.assertEqual(self.search().splitlines()[-1], 'next: memrove topic t7')
        self.assertNotIn('next:', self.search('zebra qqqqq'))   # the unmatched line already says rephrase
        self.rec('n', 'note about zebra', kind='note')   # not a decision, and no relates line to make room
        self.db.execute("DELETE FROM graph_edges")
        self.assertNotIn('next:', self.search('note'))
        self.assertEqual(self.search(), self.search(expand=False))   # no room: the same text as with the switch off
        self.assertNotIn('next:', self.search(expand=False))

    def test_positions_and_neighbours_pass_the_same_checks_as_a_hit(self):
        self.topic_search('verified')
        self.rec('odd', 'position odd', valid_from='2026-10-09', kind='incident')   # a kind search never lists
        self.rec('out', 'position out', valid_from='2026-10-08', source='docs/other.md')   # a source search never lists
        self.topic(7, 'cache', ['odd', 'out'], 'verified')
        self.edge('a', 'odd', 'contradicts', 'odd one')
        out = self.search()
        self.assertNotIn('rec:odd', out)
        self.assertNotIn('rec:out', out)
        self.assertIn('rec:p4', out)
        self.assertNotIn('rec:odd', self.search(expand=False))   # the existing neighbour lines too

    def test_edges_of_lists_every_edge_with_why(self):
        import memrove_v3_neighbours as nb
        self.rec('a', 'zebra')
        self.rec('b', 'other', title='B title')
        self.edge('a', 'b', 'contradicts', 'they disagree')
        self.db.commit()
        for rid, d in (('a', 'out'), ('b', 'in')):
            e = nb.edges_of(self.state, rid)
            self.assertEqual((len(e), e[0]['type'], e[0]['dir'], e[0]['why']), (1, 'contradicts', d, 'they disagree'))


if __name__ == '__main__':
    unittest.main()
