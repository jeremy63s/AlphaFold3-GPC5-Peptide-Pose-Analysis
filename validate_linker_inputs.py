"""Structure-only validation of the linker+GAG and backfill inputs.

Runs AlphaFold 3's own parsing and feature construction on CPU, with no inference
and no model weights. Reports chain, bond and token bookkeeping only.

Run inside the AlphaFold 3 container image, with the run directory mounted:
    python validate_linker_inputs.py --study-dir /study
"""
import argparse
import collections
import hashlib
import json
import pathlib
import sys

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation
from alphafold3.data.tools import rdkit_utils

LINKER_CODE = 'LPG'
EXPECTED_HEAVY = 70
EXPECTED_BUCKET = 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-dir', default='/study', type=pathlib.Path,
                        help='run directory containing jobs.json, inputs/ and chemistry/')
    args = parser.parse_args()
    root = args.study_dir

    jobs = json.loads((root/'jobs.json').read_text())
    chem_path = root/'chemistry/linker-and-saccharides.cif'
    chem_sha = hashlib.sha256(chem_path.read_bytes()).hexdigest()

    summary = collections.defaultdict(list)
    checked = 0
    # One representative job per condition and group; featurisation is seed-independent.
    seen = set()
    selected = []
    for job in jobs:
        key = (job['condition'], job['group'])
        if key in seen:
            continue
        seen.add(key)
        selected.append(job)

    for job in selected:
        path = root/'inputs'/job['input_filename']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == job['input_sha256']
        fold = folding_input.Input.from_json(path.read_text())
        ccd = chemical_components.Ccd(user_ccd=fold.user_ccd)
        assert fold.user_ccd, 'user CCD not loaded from userCCDPath'

        if job['condition'] == 'linkergags-v1':
            component = rdkit_utils.mol_from_ccd_cif(ccd[LINKER_CODE])
            assert component.GetNumHeavyAtoms() == EXPECTED_HEAVY

        structure = fold.to_structure(ccd=ccd)
        present = set(zip(structure.chain_id, structure.res_id, structure.atom_name))
        # The declared peptide bond should consume the C-terminal leaving oxygen.
        has_oxt = any(c == 'B' and r == job['peptide_length'] and a == 'OXT'
                      for c, r, a in present)

        batch = featurisation.featurise_input(
            fold, ccd=ccd, buckets=(EXPECTED_BUCKET,), verbose=False)[0]
        n_tokens = int(len(batch['token_index']))
        real = int(batch['seq_mask'].sum()) if 'seq_mask' in batch else None

        chains = [c.id for c in fold.chains]
        bonds = len(fold.bonded_atom_pairs or [])

        summary['rows'].append({
            'condition': job['condition'],
            'group': job['group'],
            'chains': chains,
            'declared_bonds': bonds,
            'padded_tokens': n_tokens,
            'real_tokens': real,
            'peptide_length': job['peptide_length'],
            'structure_atoms': int(len(structure.atom_name)),
            'peptide_cterm_OXT_present': has_oxt,
        })
        assert n_tokens == EXPECTED_BUCKET, n_tokens
        checked += 1

    print(json.dumps({
        'status': 'PASS',
        'chemistry_sha256': chem_sha,
        'representatives_checked': checked,
        'total_jobs': len(jobs),
        'linker_heavy_atoms': EXPECTED_HEAVY,
        'rows': summary['rows'],
    }, indent=2))


if __name__ == '__main__':
    sys.exit(main())
