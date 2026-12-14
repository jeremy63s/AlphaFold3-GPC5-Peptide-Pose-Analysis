"""Prepare the 20-seed linker+GAG condition and the 13-seed no-linker backfill.

Reuses the already-prepared no-linker inputs byte-for-byte for chains A-D, so the
archived MSAs, templates and GAG chemistry are identical to the earlier run. Only
modelSeeds change, plus ligand chain E (the linker) in the new condition. No
sequence, MSA or template is re-derived and no existing file is overwritten.

Run:
    python prepare_linker_inputs.py --source-run <dir> --output-run <dir> \
        --linker-cif <linker-LPG.cif>
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

# Internal peptide group identifiers. Manuscript display names:
# 20mer = G5-2; NTrunc = -6+G5-2; CTrunc/Ctrunc = G5-2-6; Scrambled unchanged.
GROUPS = ['20mer', 'NTrunc', 'CTrunc', 'Scrambled']
ORIGINAL_SEEDS = [27852, 12220, 67824, 35203, 75243, 42262, 55486]
LINKER_CODE = 'LPG'
LINKER_BOND_ATOM = 'N1'
TOTAL_SEEDS = 20
CONTAINER_CHEMISTRY_PATH = '/study/chemistry/linker-and-saccharides.cif'


def new_seeds(count):
    """Deterministic extra seeds, disjoint from the original seven."""
    rng = np.random.default_rng(20261208)
    picked = []
    while len(picked) < count:
        value = int(rng.integers(10000, 100000))
        if value not in ORIGINAL_SEEDS and value not in picked:
            picked.append(value)
    return picked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True, type=Path,
                        help='prepared no-linker run directory (jobs.json, inputs/, chemistry/)')
    parser.add_argument('--output-run', required=True, type=Path,
                        help='directory to create for the linker+GAG run')
    parser.add_argument('--linker-cif', required=True, type=Path,
                        help='CCD component written by build_linker_component.py')
    args = parser.parse_args()
    src, out = args.source_run, args.output_run

    extra = new_seeds(TOTAL_SEEDS - len(ORIGINAL_SEEDS))
    seeds = ORIGINAL_SEEDS + extra
    assert len(set(seeds)) == TOTAL_SEEDS

    out.mkdir(exist_ok=True)
    for sub in ['inputs', 'chemistry', 'outputs', 'cache', 'evidence']:
        (out/sub).mkdir(exist_ok=True)

    # One combined user CCD: the unchanged ionized saccharides plus the linker.
    saccharides = (src/'chemistry/ionized-saccharides.cif').read_bytes()
    linker = args.linker_cif.read_bytes()
    combined = saccharides.rstrip() + b'\n#\n' + linker.lstrip()
    chem = out/'chemistry/linker-and-saccharides.cif'
    chem.write_bytes(combined)

    source_jobs = json.loads((src/'jobs.json').read_text())
    templates = {}
    for job in source_jobs:
        if job['seed'] != ORIGINAL_SEEDS[0]:
            continue
        templates[job['group']] = json.loads((src/'inputs'/job['input_filename']).read_text())
    assert sorted(templates) == sorted(GROUPS), sorted(templates)

    jobs = []
    for condition, with_linker, use_seeds in [
            ('linkergags-v1', True, seeds),
            ('shortgags-v1-backfill', False, extra)]:
        for group in GROUPS:
            base = templates[group]
            chains = {list(s)[0] + ':' + s[list(s)[0]]['id']: s for s in base['sequences']}
            peptide = next(v['protein'] for k, v in chains.items() if k == 'protein:B')
            peptide_length = len(peptide['sequence'])
            for seed in use_seeds:
                fold = json.loads(json.dumps(base))
                name = f'GPC5_{group}_seed{seed}_{condition.replace("-", "_")}'
                fold['name'] = name
                fold['modelSeeds'] = [seed]
                if with_linker:
                    # Bonded ligand, not a 21st residue: keeps every protein
                    # sequence, MSA and template byte-identical to the parent run.
                    fold['sequences'].append({'ligand': {'id': 'E', 'ccdCodes': [LINKER_CODE]}})
                    fold['bondedAtomPairs'] = fold['bondedAtomPairs'] + [
                        [['B', peptide_length, 'C'], ['E', 1, LINKER_BOND_ATOM]]]
                fold['userCCDPath'] = CONTAINER_CHEMISTRY_PATH
                path = out/'inputs'/(name + '.json')
                assert not path.exists(), path
                path.write_text(json.dumps(fold, indent=2) + '\n')
                jobs.append({
                    'job_name': name,
                    'condition': condition,
                    'group': group,
                    'seed': seed,
                    'seed_role': 'original' if seed in ORIGINAL_SEEDS else 'extended',
                    'peptide_length': peptide_length,
                    'chains': [s[list(s)[0]]['id'] for s in fold['sequences']],
                    'bond_count': len(fold['bondedAtomPairs']),
                    'input_filename': path.name,
                    'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'source_input': templates[group]['name'],
                })

    assert len(jobs) == 4*TOTAL_SEEDS + 4*len(extra) == 132, len(jobs)
    for condition, expected in [('linkergags-v1', TOTAL_SEEDS), ('shortgags-v1-backfill', len(extra))]:
        for group in GROUPS:
            rows = [j for j in jobs if j['condition'] == condition and j['group'] == group]
            assert len(rows) == expected
            assert len({r['seed'] for r in rows}) == expected
    # Matched seeds: every group runs exactly the same seed list.
    for condition in ['linkergags-v1', 'shortgags-v1-backfill']:
        per_group = {g: sorted(j['seed'] for j in jobs
                               if j['condition'] == condition and j['group'] == g) for g in GROUPS}
        assert len({tuple(v) for v in per_group.values()}) == 1, condition

    (out/'jobs.json').write_text(json.dumps(jobs, indent=2) + '\n')
    (out/'seeds.json').write_text(json.dumps({
        'original_seeds': ORIGINAL_SEEDS,
        'extended_seeds': extra,
        'all_seeds': seeds,
        'derivation': 'numpy default_rng(20261208).integers(10000,100000), skipping collisions',
    }, indent=2) + '\n')
    print(json.dumps({
        'jobs': len(jobs),
        'samples': len(jobs)*5,
        'linkergags_jobs': sum(j['condition'] == 'linkergags-v1' for j in jobs),
        'backfill_jobs': sum(j['condition'] == 'shortgags-v1-backfill' for j in jobs),
        'extended_seeds': extra,
        'chemistry_sha256': hashlib.sha256(combined).hexdigest(),
        'saccharides_unchanged': hashlib.sha256(saccharides).hexdigest(),
    }))


if __name__ == '__main__':
    main()
