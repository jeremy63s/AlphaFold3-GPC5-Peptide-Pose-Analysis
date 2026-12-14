"""Superimpose every predicted complex onto a shared GPC5 reference frame.

Each model's GPC5 chain is fitted onto the reference GPC5 chain by Kabsch
least-squares rigid-body superposition, using the Calpha atoms of residues that
are confidently predicted (pLDDT >= 70) in both the reference and the model.
Calpha pairs still deviating by more than 4 A after the first fit are dropped and
the fit is repeated, for at most four cycles, so disordered termini and loops
cannot drag the frame. The resulting rotation and translation are applied to the
entire complex, including peptide, glycan and linker atoms.

Residues are matched between reference and model by global pairwise sequence
alignment, keeping only identical aligned positions, so truncated peptides and
their full-length counterparts share one frame without re-fitting the peptide.

Only the reference's GPC5 chain defines the frame, so a reference containing just
that chain is accepted.

Writes one aligned PDB per model plus an alignment-quality table. Chain and
residue identities are preserved; only coordinates change.

Run:
    python align_poses.py --input-dir <predictions> --reference <ref.cif> \\
        --out-dir <aligned output> [--job-filter linkergags_v1]
"""
import argparse
import csv
import json
import re
import warnings
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBIO, PDBParser
from Bio.SeqUtils import seq1
from Bio.Align import PairwiseAligner

warnings.filterwarnings('ignore', module='Bio')

STRUCT_EXT = {'.cif', '.mmcif', '.pdb', '.ent'}
ALIGN_PLDDT_MIN = 70.0
ALIGN_REJECT_ANG = 4.0
ALIGN_CYCLES = 4
MIN_CONFIDENT_CA = 20

_aligner = PairwiseAligner(mode='global', match_score=2, mismatch_score=-1,
                           open_gap_score=-6, extend_gap_score=-0.5)
_map_cache = {}


def find_structures(root, out_dir):
    """Model files under `root`, skipping outputs and duplicate best-sample copies."""
    out_dir = out_dir.resolve()
    files = []
    for p in sorted(Path(root).rglob('*')):
        if p.suffix.lower() not in STRUCT_EXT or not p.is_file():
            continue
        if out_dir == p.resolve().parent or out_dir in p.resolve().parents:
            continue
        # Local AlphaFold 3 writes a copy of the best sample beside the seed-*/ folders.
        if p.stem.endswith('_model') and any(p.parent.glob('seed-*_sample-*')):
            continue
        files.append(p)
    return files


def parse_ids(path):
    """Job name, seed and diffusion-sample index from the output layout."""
    m = re.search(r'seed-(\d+)_sample-(\d+)', str(path))
    if m:
        return path.parent.parent.name, m.group(1), int(m.group(2))
    m = re.match(r'^(?:fold_)?(.+?)_model_(\d+)$', path.stem)
    if m:
        return m.group(1), None, int(m.group(2))
    return path.stem, None, None


def ranking_score(path):
    for name in ['summary_confidences.json',
                 f'{path.stem}_summary_confidences.json']:
        candidate = path.with_name(name)
        if candidate.exists():
            value = json.loads(candidate.read_text()).get('ranking_score')
            if value is not None:
                return float(value)
    return None


def load_model(path):
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() in {'.cif', '.mmcif'} else PDBParser(QUIET=True)
    return parser.get_structure(path.stem, str(path))[0]


def ca_residues(chain):
    """Amino-acid residues only: a carbon CA excludes ions, glycans and ligands."""
    return [r for r in chain if 'CA' in r and r['CA'].element == 'C']


def chain_seq(residues):
    return ''.join(seq1(r.get_resname(), custom_map={'MSE': 'M'}) or 'X' for r in residues)


def ca_plddt(residues):
    b = np.array([r['CA'].get_bfactor() for r in residues], float)
    # Some converters store pLDDT on a 0-1 scale.
    return b * 100 if b.size and b.max() <= 1.0 else b


def pick_chains(model, path, gpc5_chain, peptide_chain, require_peptide=True):
    """Longest protein chain is GPC5, shortest is the peptide, unless given.

    The reference structure only has to supply GPC5, so a single-chain reference
    is accepted with require_peptide=False and returns None for the peptide.
    """
    prot = {c.id: ca_residues(c) for c in model}
    prot = {k: v for k, v in prot.items() if len(v) >= 2}
    if not prot:
        raise ValueError(f'{path.name}: no protein chain found')
    g = gpc5_chain or max(prot, key=lambda k: len(prot[k]))
    if g not in prot:
        raise ValueError(f'{path.name}: chain {g!r} not found among {sorted(prot)}')
    others = [k for k in prot if k != g]
    if not others:
        if require_peptide:
            raise ValueError(f'{path.name}: found one protein chain; need GPC5 + peptide')
        return g, None
    p = peptide_chain or min(others, key=lambda k: len(prot[k]))
    if p not in prot:
        raise ValueError(f'{path.name}: chain {p!r} not found among {sorted(prot)}')
    return g, p


def residue_map(seq_ref, seq_mob):
    """Index pairs of identical, aligned residues between two sequences."""
    key = (seq_ref, seq_mob)
    if key not in _map_cache:
        if seq_ref == seq_mob:
            ri = mi = np.arange(len(seq_ref))
        else:
            aln = _aligner.align(seq_ref, seq_mob)[0]
            ri, mi = [], []
            for (a0, a1), (b0, b1) in zip(*aln.aligned):
                for i, j in zip(range(a0, a1), range(b0, b1)):
                    if seq_ref[i] == seq_mob[j]:
                        ri.append(i)
                        mi.append(j)
            ri, mi = np.array(ri, int), np.array(mi, int)
        _map_cache[key] = (ri, mi)
    return _map_cache[key]


def kabsch(mobile, target):
    """R, t minimising ||mobile @ R.T + t - target||."""
    mc, tc = mobile.mean(0), target.mean(0)
    H = (mobile - mc).T @ (target - tc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, tc - R @ mc


def apply_rt(R, t, X):
    return X @ R.T + t


def rmsd(A, B):
    return float(np.sqrt(((A - B) ** 2).sum(1).mean()))


def superpose(mob_xyz, ref_xyz, use):
    """Fit on `use` pairs, then reject deviating pairs and refit."""
    keep = use.copy()
    for _ in range(ALIGN_CYCLES):
        R, t = kabsch(mob_xyz[keep], ref_xyz[keep])
        dev = np.linalg.norm(apply_rt(R, t, mob_xyz) - ref_xyz, axis=1)
        new_keep = use & (dev <= ALIGN_REJECT_ANG)
        if new_keep.sum() < max(10, 0.5 * use.sum()) or (new_keep == keep).all():
            break
        keep = new_keep
    R, t = kabsch(mob_xyz[keep], ref_xyz[keep])
    return R, t, keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True, type=Path,
                        help='directory searched recursively for predicted structures')
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--reference', default=None,
                        help='reference structure path, or a substring of its file name. '
                             'Omit to use the highest ranking_score among the loaded models.')
    parser.add_argument('--job-filter', default='',
                        help='only align models whose job name contains this string')
    parser.add_argument('--gpc5-chain', default=None)
    parser.add_argument('--peptide-chain', default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = find_structures(args.input_dir, args.out_dir)
    reference_path = None
    if args.reference and Path(args.reference).exists():
        reference_path = Path(args.reference)
        files = [reference_path] + [f for f in files if f != reference_path]

    models = []
    for path in files:
        job, seed, model_idx = parse_ids(path)
        is_reference_file = reference_path is not None and path == reference_path
        if args.job_filter and args.job_filter not in job and not is_reference_file:
            continue
        structure = load_model(path)
        g, p = pick_chains(structure, path, args.gpc5_chain, args.peptide_chain,
                           require_peptide=not is_reference_file)
        g_res = ca_residues(structure[g])
        p_res = ca_residues(structure[p]) if p is not None else []
        models.append(dict(
            path=path, job=job, seed=seed, model_idx=model_idx, structure=structure,
            label=f'{job} | seed {seed} | m{model_idx}',
            g_res=g_res, p_res=p_res,
            g_seq=chain_seq(g_res), p_seq=chain_seq(p_res),
            g_plddt=ca_plddt(g_res), ranking_score=ranking_score(path),
            is_reference_file=is_reference_file))
    assert models, 'no structures matched'

    if reference_path is not None:
        ref = next(m for m in models if m['is_reference_file'])
    elif args.reference:
        hits = [m for m in models if args.reference in m['label'] or args.reference in str(m['path'])]
        assert hits, f'reference {args.reference!r} matched no model'
        ref = hits[0]
    else:
        scored = [m for m in models if m['ranking_score'] is not None]
        ref = max(scored, key=lambda m: m['ranking_score']) if scored else models[0]
    ref_ca = np.array([r['CA'].coord for r in ref['g_res']], float)

    rows = []
    for m in models:
        if m['is_reference_file'] and m is not ref:
            continue
        ri, mi = residue_map(ref['g_seq'], m['g_seq'])
        mob = np.array([m['g_res'][j]['CA'].coord for j in mi], float)
        tgt = ref_ca[ri]
        use = (ref['g_plddt'][ri] >= ALIGN_PLDDT_MIN) & (m['g_plddt'][mi] >= ALIGN_PLDDT_MIN)
        fallback = bool(use.sum() < MIN_CONFIDENT_CA)
        if fallback:
            use = np.ones(len(mi), bool)
        R, t, keep = superpose(mob, tgt, use)
        fitted = apply_rt(R, t, mob)

        # Move the whole complex, not only the fitted protein.
        for atom in m['structure'].get_atoms():
            atom.set_coord(apply_rt(R, t, np.array([atom.coord], float))[0])

        safe = re.sub(r'[^A-Za-z0-9._-]+', '_', m['label']).strip('_')
        io = PDBIO()
        io.set_structure(m['structure'])
        io.save(str(args.out_dir/f'{safe}.pdb'))
        rows.append(dict(label=m['label'], job=m['job'], seed=m['seed'],
                         model_idx=m['model_idx'],
                         matched_ca=int(len(mi)), fitted_ca=int(keep.sum()),
                         confident_pairs_fallback=fallback,
                         core_rmsd_A=round(rmsd(fitted[keep], tgt[keep]), 4),
                         all_ca_rmsd_A=round(rmsd(fitted, tgt), 4),
                         is_reference=bool(m is ref),
                         output=f'{safe}.pdb'))

    with (args.out_dir/'alignment_quality.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(
        reference=ref['label'], reference_file=ref['path'].name,
        aligned_models=len(rows), plddt_min=ALIGN_PLDDT_MIN,
        reject_cutoff_A=ALIGN_REJECT_ANG, cycles=ALIGN_CYCLES,
        median_core_rmsd_A=round(float(np.median([r['core_rmsd_A'] for r in rows])), 4),
        max_core_rmsd_A=round(float(max(r['core_rmsd_A'] for r in rows)), 4)), indent=2))


if __name__ == '__main__':
    main()
