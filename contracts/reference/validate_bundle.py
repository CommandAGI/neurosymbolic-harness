"""Check dossier structure, examples and backlog references; no execution of knowledge."""
from pathlib import Path
import csv, json, sys
ROOT=Path(__file__).resolve().parent.parent

def load(p): return json.loads((ROOT/p).read_text())

def main():
    backlog=load('specs/backlog.json')['work_packages']
    ids={x['id'] for x in backlog}
    assert len(ids)==len(backlog), 'duplicate work package IDs'
    pending={x['id']:set(x['depends_on']) for x in backlog}
    assert all(v <= ids for v in pending.values()), 'unresolved dependencies'
    seen=set()
    while pending:
        ready={k for k,v in pending.items() if v<=seen}
        assert ready, 'backlog dependency cycle'
        seen |= ready
        for k in ready: del pending[k]
    with (ROOT/'experiments/matrix.csv').open() as f: rows=list(csv.DictReader(f))
    assert all(r['dependency'] in ids and r['status']=='planned' for r in rows)
    assert len({r['id'] for r in rows})==len(rows)
    fixtures={'pendulum_claim':'knowledge','hypothesis_claim':'knowledge','pendulum_operator':'operator','pendulum_bridge':'bridge','fixed_core_experiment':'experiment'}
    for name,schema in fixtures.items():
        obj=load(f'examples/{name}.json'); spec=load(f'specs/{schema}.schema.json')
        assert set(spec['required'])<=obj.keys(), f'missing fields: {name}'
    for p in (ROOT/'docs').glob('*.md'): assert p.stat().st_size>100
    print(f'PASS: {len(backlog)} work packages form a DAG; {len(rows)} planned experiments; {len(fixtures)} example records have required top-level fields.')
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        print('SKIP: jsonschema not installed; full JSON Schema validation not run.')
        return
    for name,schema in fixtures.items():
        spec=load(f'specs/{schema}.schema.json')
        Draft202012Validator.check_schema(spec)
        Draft202012Validator(spec).validate(load(f'examples/{name}.json'))
    print(f'PASS: all {len(fixtures)} examples validate against draft JSON schemas. This does not establish semantic truth or executable correctness.')

if __name__=='__main__': main()
