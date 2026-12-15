"""Sequence check (real code, temp stores) of the two items the maintain report left open. Run: PYTHONDONTWRITEBYTECODE=1 python3 check_open_items.py <endmerge|ownerclose>   (REPO=<path> for another tree)
Goal (three invariants, each tested after every step and, where it differs, before and after the next stale scan):
  G1 a derived row (merge) whose inputs changed or closed is never served as current;  G2 a live input is always served by something;  G3 no two servable merges cover one set.
 endmerge   : M over {A,B}; B's text changes (M stale, A and B given back); run 1 regenerate gets no answer and the duplicate pass merges {A,C} into M3 (A ends under M3);
              run 2 regenerate asks again about {A,B} over A (superseded by M3) and B.
 ownerclose : M over {A,B}; the owner edits A (core.update: A closed, superseded by A2); M is stale (closed input); reflect regenerates over the closed A.
Exit 1 when an invariant breaks at any observed point."""
import json, os, sys, unittest
from pathlib import Path
ROOT = Path(os.environ.get('REPO') or Path(__file__).resolve().parents[2])
sys.path[:0] = [str(ROOT / 'template/.claude/scripts'), str(ROOT / 'tests')]
sys.dont_write_bytecode = True
os.environ['MEMROVE_MODELD_SOCK'] = '/nonexistent/modeld.sock'
import tempfile
import memrove_v3_llm as llm, memrove_v3_stale as stale
from v3_stale_test import Merges
from v3_forget_provenance_test import DAY
MODE = sys.argv[1] if len(sys.argv) > 1 else 'endmerge'

class Open(Merges):
    def recs(self):
        with self.c.store._connect() as db:
            return {i: json.loads(p) for i, p in db.execute('SELECT id, payload FROM records')}
    def name(self, i): return self.names.get(i, i[-4:])
    def state_of(self, tag):
        recs, bad = self.recs(), []
        merges = {i: r for i, r in recs.items() if (r.get('reflect') or {}).get('verdict') == 'merged'}
        servable = {i: r for i, r in merges.items() if r.get('status') == 'active' and not r.get('valid_to')}
        hits = json.dumps(self.c.recall('secretproject deploys fridays tuesdays mondays', k=10))
        for i in servable:
            if self.recs()[i]['text'][:30] in hits: print(f'   (recall serves {self.name(i)})')
        for i, r in sorted(recs.items()):
            if i in merges or i in self.names:
                print(f'   {self.name(i):3s} {r.get("status"):10s} valid_to={r.get("valid_to")} by={[self.name(x) for x in (r.get("superseded_by") or [])] if isinstance(r.get("superseded_by"), list) else r.get("superseded_by")}' + (f' from={[self.name(x) for x in r["reflect"]["from"]]}' if i in merges else ''))
        for i, r in servable.items():   # G1: a servable merge with an input that is closed (not by this merge) or changed
            rep = stale.find(self.state, self.vault)
            if i in rep['merges']['stale']: bad.append(f'G1 {tag}: servable merge {self.name(i)} has stale inputs {rep["merges"]["why"][i]}')
        seen = {}
        for i, r in servable.items(): seen.setdefault(frozenset(r['reflect']['from']), []).append(i)
        for s, ids in seen.items():
            if len(ids) > 1: bad.append(f'G3 {tag}: {len(ids)} servable merges over {sorted(self.name(x) for x in s)}')
        for x in [k for k in self.names if k not in merges]:   # G2: a live (open, or closed only by a servable record) input is served
            r = recs[x]
            by = r.get('superseded_by'); by = [by] if isinstance(by, str) else (by or [])
            if r.get('status') == 'active' and not r.get('valid_to'): continue
            if any(b in servable or (recs.get(b, {}).get('status') == 'active' and not recs[b].get('valid_to') and b not in merges) for b in by): continue
            if r.get('status') == 'superseded' and not by: continue
            bad.append(f'G2 {tag}: {self.name(x)} ({r.get("status")}, valid_to={r.get("valid_to")}) is served by nothing')
        return bad

    def runTest(self):
        a, b = self.a, self.b
        self.names = {a: 'A', b: 'B', self.m: 'M'}
        bad = []
        text = 'secretproject deploys on fridays and tuesdays'
        if MODE == 'endmerge':
            c = self.rec('deploy secretproject on fridays, tuesdays too'); self.names[c] = 'C'
            self.c._patch(b, 'test', text=text)
            self.scan(); bad += self.state_of('after scan 1')
            calls = []
            def run(system, payload, vault=None, model=None):
                calls.append('regen' if '"MESSAGES": []' in payload else 'pass')
                if calls[-1] == 'regen': ans = {'duplicates': []}
                else: ans = {'duplicates': [{'ids': [a, c], 'text': 'secretproject deploys on fridays, tuesdays too'}]}
                return json.dumps(ans), 0.0, None
            llm.RUNNER = run
            r1 = self.c.reflect(kind='dream', day=DAY); print('run 1', r1['regenerated'], 'merged', [m['id'][-4:] for m in r1.get('merged', [])], calls)
            for m in r1.get('merged', []): self.names.setdefault(m['id'], 'M3')
            bad += self.state_of('after run 1 (before scan)'); self.scan(); bad += self.state_of('after run 1 + scan')
            def run2(system, payload, vault=None, model=None):
                calls.append('regen2' if '"MESSAGES": []' in payload else 'pass2')
                return json.dumps({'duplicates': [{'ids': [a, b], 'text': 'secretproject deploys on fridays and tuesdays, rebuilt' + (f' {len(calls)}' if os.environ.get('VARY') else '')}]} if '"MESSAGES": []' in payload else {'duplicates': []}), 0.0, None
            llm.RUNNER = run2
            for n in (2, 3):
                r = self.c.reflect(kind='dream', day=DAY); print(f'run {n}', r['regenerated'], calls[-3:])
                for i in r['regenerated']['regenerated']: self.names.setdefault(i, f'M{n}')
                bad += self.state_of(f'after run {n} (before scan)'); self.scan(); bad += self.state_of(f'after run {n} + scan')
        else:
            self.c._patch(b, 'test', text='secretproject deploys on fridays and tuesdays')   # B's text changed: M stale, A and B given back by the scan
            self.scan(); bad += self.state_of('after B edit + scan 1')
            a2 = self.c.update(a, 'secretproject deploys happen on mondays only')['id']; self.names[a2] = 'A2'   # the owner closes A
            self.scan(); bad += self.state_of('after owner edit + scan 2')
            calls = []
            def run(system, payload, vault=None, model=None):
                calls.append('regen' if '"MESSAGES": []' in payload else 'pass')
                return json.dumps({'duplicates': [{'ids': [a, b], 'text': 'secretproject deploys on fridays and tuesdays, rebuilt' + (f' {len(calls)}' if os.environ.get('VARY') else '')}]} if calls[-1] == 'regen' else {'duplicates': []}), 0.0, None
            llm.RUNNER = run
            for n in (1, 2, 3):
                r = self.c.reflect(kind='dream', day=DAY); print(f'run {n}', r['regenerated'], 'model calls', calls)
                for i in r['regenerated']['regenerated']: self.names.setdefault(i, f'M{n+1}')
                bad += self.state_of(f'after run {n} (before scan)'); self.scan(); bad += self.state_of(f'after run {n} + scan')
        print('\n'.join(dict.fromkeys(bad)) or 'no invariant broken')
        self.assertFalse(bad)

if __name__ == '__main__':
    sys.argv = sys.argv[:1]
    r = unittest.TextTestRunner().run(Open()); sys.exit(0 if r.wasSuccessful() else 1)
