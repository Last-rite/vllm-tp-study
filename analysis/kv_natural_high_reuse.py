"""Price the high-acceptance tail on actually reachable single-resident tool requests."""
import argparse
from collections import Counter
from hashlib import sha256
from shutil import copyfile

import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_executor_calibration import (
    INITIAL, INDEPENDENT, NEW_DEVICE, OLD_DEVICE, SEAL as ORIGINAL, STREAM,
)
from analysis.kv_natural_hybrid_executor import ROOT as PREVIOUS, report
from analysis.kv_natural_output_quality import collect, submit
from analysis.kv_overnight_screen import OUT, PRIVATE, atomic_json, fingerprint, private_rows
from analysis.kv_selective_work import TAU

STAGE = 'natural-high-reuse'
ROOT = PRIVATE / STAGE
SEAL = OUT / (STAGE + '-design.json')
PROTOCOL = OUT / (STAGE + '-protocol.md')


def prepare():
    independent = read(INDEPENDENT)['segments']
    cohort = read(ORIGINAL)
    seen_repo = {r['repo'] for r in cohort['rows']}
    seen_unit = {r['unit'] for r in cohort['rows']}
    all_records, multiplicities, path_hashes = {}, Counter(), {}
    arrivals = 0
    for tag in read(INITIAL)['segments'] + independent:
        cases = read(PRIVATE / f'one-resident-service-{tag}.json')
        path = OUT / 'one-resident-dispatch' / f'{tag}-8-70-50-6241.json'
        assert digest(path) == cases['path'] == cohort['paths'][tag]
        path_hashes[tag] = digest(path)
        arrivals += read(path)['N']
        packet = private_rows(STREAM / (tag + '.json.gz'))
        stage = NEW_DEVICE if tag in independent else OLD_DEVICE
        with np.load(OUT / (stage + '-scores.npz')) as scores:
            for r in cases['rows']:
                unit, target, origin = r['unit'], r['target'], r['origin']
                case_id = fingerprint(tag, origin, target, unit)
                multiplicities[case_id] += 1
                if case_id in all_records:
                    continue
                ids = packet['units'][unit]
                mask = scores[tag + '/' + unit][ids.index(target), ids.index(origin)]
                bits = np.unpackbits(mask, bitorder='little', count=r['length'])
                n = len(packet['views'][target]['tokens'])
                flags = np.packbits(1 - bits, bitorder='little').tobytes()
                all_records[case_id] = dict(**r, id=case_id, tag=tag, N=n, accepted=int(bits.sum()),
                                            failed_sha=sha256(flags).hexdigest())
    ordered = sorted(all_records.values(), key=lambda r: (-r['accepted']/r['N'], r['id']))
    rows = []
    for r in ordered:
        if r['repo'] in seen_repo or r['unit'] in seen_unit:
            continue
        rows.append(r)
        seen_repo.add(r['repo'])
        seen_unit.add(r['unit'])
        if len(rows) == 8:
            break
    path_counts = {}
    for q in (10, 20, 30, 40):
        hits = [r for r in ordered if 100*r['accepted'] >= q*r['N']]
        path_counts[str(q)] = dict(unique=len(hits), appearances=sum(multiplicities[r['id']] for r in hits))
    pop_path = OUT / (STAGE + '-population.json')
    keep(pop_path, dict(paths=path_hashes, arrivals=arrivals, unique=len(ordered),
                        appearances=multiplicities.total(), above_percent=path_counts,
                        rows=[dict(**r, appearances=multiplicities[r['id']]) for r in ordered]))
    keep(SEAL, dict(protocol=digest(PROTOCOL), original=digest(ORIGINAL), population=digest(pop_path), rows=rows))
    assert rows
    cases = {}
    for tag in sorted({r['tag'] for r in rows}):
        views = private_rows(STREAM / (tag + '.json.gz'))['views']
        for r in rows:
            if r['tag'] == tag:
                cases[r['id']] = dict(id=r['id'], length=r['length'], origin=views[r['origin']], target=views[r['target']])
    ROOT.mkdir(exist_ok=True)
    atomic_json(ROOT/'probe.json.gz', dict(design=digest(SEAL), tau=TAU, cases=[cases[r['id']] for r in rows]))
    lines = []
    for line in (PREVIOUS/'checksums').read_text().splitlines():
        h, name = line.split('  ', 1)
        if name.startswith('model/'):
            lines.append(line)
            continue
        if name != 'probe.json.gz':
            assert digest(PREVIOUS/name) == h
            copyfile(PREVIOUS/name, ROOT/name)
        lines.append(f'{digest(ROOT/name)}  {name}')
    (ROOT/'checksums').write_text('\n'.join(lines) + '\n')
    copyfile(ROOT/'checksums', OUT/(STAGE+'-inputs.sha256'))
    print(arrivals, len(ordered), multiplicities.total(), path_counts, [round(r['accepted']/r['N'], 3) for r in rows])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'submit', 'collect', 'report'])
    mode = p.parse_args().mode
    {'prepare': prepare, 'submit': lambda: submit(ROOT,STAGE,6),
     'collect': lambda: collect(ROOT,STAGE,SEAL,'hybrid.json'), 'report': lambda: report(STAGE,SEAL)}[mode]()
