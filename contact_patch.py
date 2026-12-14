"""GPC5 contact patches for the four peptides, from the linker+GAG models.

For every model, computes the minimum heavy-atom distance from each of the 530
GPC5 construct residues to the peptide, separately for the five lowest-dispersion
peptide residues and for the whole peptide, at 4.0/4.5/5.0 A cutoffs. The five
residues are selected per peptide group by positional dispersion (see
peptide_dispersion.py), not by sequence position. Contact frequencies
are then summarised per cohort (all 100 models, the predominant HDBSCAN cluster,
and each individual cluster) and compared between peptides with a
frequency-weighted Jaccard index.

Hydrogen and deuterium are excluded. Chain A is GPC5 (construct residues 1-530,
canonical UniProt numbering = construct + 24) and chain B is the peptide.
Reads existing aligned PDB exports; performs no prediction and no refitting.

Writes a ZIP archive to stdout:
    python contact_patch.py --study-root <dir> --labels-run <dir> > contact-patch.zip
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import subset_cluster_labels as s
from peptide_dispersion import lowest_dispersion_indices

CUTOFFS = [4., 4.5, 5.]
CUTOFF_KEYS = ['4.0', '4.5', '5.0']
# Region 'last5' holds the dispersion-selected residues; the key name is retained
# so downstream tables and figures read unchanged. 'whole' is the entire peptide.
REGIONS = ['last5', 'whole']
SELECTED_RESIDUES = 5
GPC5_RESIDUES = 530
CANONICAL_OFFSET = 24
MODELS_PER_GROUP = 100
# Peptide lengths by internal group identifier.
TRUNCATED_GROUPS = ['NTrunc', 'Ctrunc']

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--study-root', required=True, type=Path,
                    help='study directory containing analysis/ and convergence-benchmark/')
parser.add_argument('--labels-run', required=True, type=Path,
                    help='clustering run directory holding cluster_labels_all_models.csv')
parser.add_argument('--condition', default='linkergags_v1', help='condition id in the registry')
parser.add_argument('--selected-residues', type=int, default=SELECTED_RESIDUES,
                    help='number of lowest-dispersion peptide residues to analyse')
args = parser.parse_args()

root = args.study_root
bench = root/'convergence-benchmark'
labels_csv = args.labels_run/'cluster_labels_all_models.csv'

reg = json.loads((bench/'conditions.json').read_text())
c = next(c for c in reg['conditions'] if c['id'] == args.condition)
df, *_ = s.load_condition(bench, c, reg)
labels = pd.read_csv(labels_csv)
labels = labels[labels.condition == args.condition].set_index('label')
assert len(labels) == 400

data = {}
keys = None
refcoords = None
selection = {}

# Per model: nearest-heavy-atom contact masks over all 530 GPC5 residues.
for group in s.GROUPS:
    sub = df[df.group == group].reset_index(drop=True)
    masks = {r: {str(cut): [] for cut in CUTOFFS} for r in REGIONS}
    centers = []

    # Select this group's analysed residues by positional dispersion, before any
    # contact is computed. Requires one pass over the group's peptide Calphas.
    ca_stack = []
    for row in sub.itertuples():
        safe = re.sub(r'[^A-Za-z0-9._-]+', '_', row.label).strip('_')
        ca_path = root/'analysis'/c['original_analysis_folder']/'aligned'/f'C{int(row.pose_cluster)}__{safe}.pdb'
        pep_numbers, pep_ca = s.read_ca(ca_path)
        ca_stack.append(pep_ca)
    sel_idx, dispersion = lowest_dispersion_indices(np.array(ca_stack), args.selected_residues)
    sel_numbers = [pep_numbers[i] for i in sel_idx]
    selection[group] = dict(
        residue_numbers=sel_numbers,
        residue_indices_N_to_C=[i + 1 for i in sel_idx],
        dispersion_A=[round(float(dispersion[i]), 4) for i in sel_idx],
        excluded_min_dispersion_A=round(float(min(
            [dispersion[i] for i in range(len(dispersion)) if i not in sel_idx],
            default=float('nan'))), 4),
        peptide_residues=len(dispersion))
    for row in sub.itertuples():
        safe = re.sub(r'[^A-Za-z0-9._-]+', '_', row.label).strip('_')
        path = root/'analysis'/c['original_analysis_folder']/'aligned'/f'C{int(row.pose_cluster)}__{safe}.pdb'
        ga = []       # (GPC5 residue number, heavy-atom coordinate)
        pa = []       # (peptide residue number, heavy-atom coordinate)
        ca = {}       # GPC5 residue number -> CA coordinate
        glabels = {}  # GPC5 residue number -> three-letter residue name
        for line in path.read_text().splitlines():
            if not line.startswith(('ATOM  ', 'HETATM')):
                continue
            elem = line[76:78].strip() or line[12:16].strip()[0]
            if elem in ['H', 'D']:
                continue
            chain = line[21]
            num = int(line[22:26])
            coord = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if chain == 'A':
                ga.append((num, coord))
                glabels[num] = line[17:20]
                if line[12:16].strip() == 'CA':
                    ca[num] = coord
            elif chain == 'B':
                pa.append((num, coord))
        nums = sorted(glabels)
        assert nums == list(range(1, GPC5_RESIDUES + 1)) and sorted(ca) == nums
        these = [f'{glabels[n]}{n}' for n in nums]
        if keys is None:
            # First model supplies the shared residue labels and the CA scaffold
            # used for footprint centroids; every later model must match it.
            keys = these
            refcoords = np.array([ca[n] for n in nums])
        assert these == keys
        gi = {n: i for i, n in enumerate(nums)}
        gxyz = np.array([v for _, v in ga])
        gidx = np.array([gi[n] for n, _ in ga])
        pn = sorted({n for n, _ in pa})
        assert len(pn) == (14 if group in TRUNCATED_GROUPS else 20)
        pnums, pca = s.read_ca(path)
        assert pnums == pep_numbers
        centers.append(pca[sel_idx].mean(0).tolist())
        for region in masks:
            pxyz = np.array([v for n, v in pa if region == 'whole' or n in sel_numbers])
            # Nearest peptide heavy atom per GPC5 atom, reduced to a per-residue minimum.
            distance = cKDTree(pxyz).query(gxyz)[0]
            minima = np.full(GPC5_RESIDUES, np.inf)
            np.minimum.at(minima, gidx, distance)
            for cut in CUTOFFS:
                masks[region][str(cut)].append(minima <= cut)
    data[group] = dict(
        seeds=sub.seed.astype(int).tolist(),
        labels=labels.loc[sub.label].hdbscan_label.astype(int).tolist(),
        names=sub.label.tolist(),
        centers=centers,
        masks={r: {k: np.array(v, dtype=int).tolist() for k, v in m.items()}
               for r, m in masks.items()})

# Consistency checks: cutoff monotonicity, last-five contained in whole-peptide,
# and recomputed whole-peptide contacts against the archived per-model summaries.
checks = []
for group, d in data.items():
    sub = df[df.group == group].reset_index(drop=True)
    W = np.array(d['masks']['whole']['4.5'], bool)
    for region in REGIONS:
        ms = [np.array(d['masks'][region][str(cut)], bool) for cut in CUTOFFS]
        assert not np.any(ms[0] & ~ms[1]) and not np.any(ms[1] & ~ms[2])
    assert not np.any(np.array(d['masks']['last5']['4.5'], bool) & ~W)
    mismatch = []
    for i, row in enumerate(sub.itertuples()):
        old = set(int(v) for v in re.findall(r'[A-Z](\d+)', str(row.gpc5_contacts)))
        new = set((np.where(W[i])[0] + 1).tolist())
        if old != new:
            mismatch.append(dict(label=row.label, only_archived=sorted(old - new),
                                 only_recomputed=sorted(new - old)))
    checks.append(dict(group=group, archived_whole_contact_disagreements=mismatch))

# Predominant cluster per peptide: the largest non-noise HDBSCAN cluster.
counts = {g: {int(k): int(v) for k, v in zip(*np.unique(d['labels'], return_counts=True)) if k >= 0}
          for g, d in data.items()}
top = {g: max(v, key=v.get) for g, v in counts.items()}

profiles = {}
prows = []
for g, d in data.items():
    labs = np.array(d['labels'])
    seeds = np.array(d['seeds'])
    profiles[g] = {}
    for region in REGIONS:
        profiles[g][region] = {}
        for cut in CUTOFF_KEYS:
            M = np.array(d['masks'][region][cut], bool)
            profiles[g][region][cut] = {}
            for cohort in ['all100', 'top'] + [f'cluster{k}' for k in sorted(counts[g])]:
                sel = (np.ones(MODELS_PER_GROUP, bool) if cohort == 'all100'
                       else labs == (top[g] if cohort == 'top' else int(cohort[7:])))
                F = M[sel].mean(0)
                # Seed-balanced frequency weights each represented seed equally,
                # since samples from one seed are correlated.
                seedfreq = np.mean([M[sel & (seeds == seed)].mean(0)
                                    for seed in sorted(set(seeds[sel]))], axis=0)
                prof = dict(n=int(sel.sum()),
                            seeds=int(len(set(seeds[sel]))),
                            frequency=F.tolist(),
                            seed_balanced_frequency=seedfreq.tolist(),
                            fraction_with_any_contact=float(M[sel].any(1).mean()),
                            cterm5_centroid=np.array(d['centers'])[sel].mean(0).tolist())
                profiles[g][region][cut][cohort] = prof
                for i, f in enumerate(F):
                    prows.append(dict(group=g, region=region, cutoff_A=cut, cohort=cohort,
                                      n=int(sel.sum()),
                                      gpc5_construct_residue=i + 1,
                                      gpc5_canonical_residue=i + 1 + CANONICAL_OFFSET,
                                      residue_name=keys[i],
                                      contact_fraction=float(f),
                                      seed_balanced_contact_fraction=float(seedfreq[i])))


def compare(a, b):
    """Overlap between two contact-frequency profiles.

    weighted_jaccard: sum of elementwise minima over sum of maxima, so it
    compares exact residues rather than treating adjacent residues as equivalent.
    consensus50: residues contacted in at least half the models of the cohort.
    """
    A = np.array(a['frequency'])
    B = np.array(b['frequency'])
    As = np.array(a['seed_balanced_frequency'])
    Bs = np.array(b['seed_balanced_frequency'])
    sa = A >= .5
    sb = B >= .5
    j = lambda x, y: (float(np.minimum(x, y).sum() / np.maximum(x, y).sum())
                      if np.maximum(x, y).sum() else None)
    # Frequency-weighted centroid of the footprint on the shared CA scaffold.
    cent = lambda w: (w[:, None]*refcoords).sum(0)/w.sum() if w.sum() else None
    ac, bc = cent(A), cent(B)
    return dict(
        weighted_jaccard=j(A, B),
        seed_balanced_weighted_jaccard=j(As, Bs),
        consensus50_A=int(sa.sum()),
        consensus50_B=int(sb.sum()),
        consensus50_shared=int((sa & sb).sum()),
        consensus50_jaccard=j(sa.astype(float), sb.astype(float)),
        footprint_centroid_distance_A=(float(np.linalg.norm(ac - bc))
                                       if ac is not None and bc is not None else None),
        consensus50_mean_nearest_CA_distance_A=(
            float((cKDTree(refcoords[sa]).query(refcoords[sb])[0].mean()
                   + cKDTree(refcoords[sb]).query(refcoords[sa])[0].mean())/2)
            if sa.any() and sb.any() else None),
        cterm5_centroid_distance_A=float(np.linalg.norm(
            np.array(a['cterm5_centroid']) - b['cterm5_centroid'])))


comparisons = []
for region in REGIONS:
    for cut in CUTOFF_KEYS:
        for cohort in ['all100', 'top']:
            for ga, gb in itertools.combinations(s.GROUPS, 2):
                comparisons.append(dict(
                    group_A=ga, group_B=gb, region=region, cutoff_A=cut, cohort=cohort,
                    **compare(profiles[ga][region][cut][cohort],
                              profiles[gb][region][cut][cohort])))

# Every cluster of each inactive peptide against the predominant active clusters.
secondary = []
for active in ['20mer', 'NTrunc']:
    for null in ['Ctrunc', 'Scrambled']:
        for k in sorted(counts[null]):
            secondary.append(dict(
                active=active, null=null, null_cluster=k, null_models=counts[null][k],
                **compare(profiles[active]['last5']['4.5']['top'],
                          profiles[null]['last5']['4.5'][f'cluster{k}'])))

payload = dict(keys=keys, reference_gpc5_ca=refcoords.tolist(), profiles=profiles,
               counts=counts, top=top, comparisons=comparisons, secondary=secondary,
               model_data=data)
buffers = {'data.json': json.dumps(payload, allow_nan=False).encode()}
for name, rows in [('contact_frequencies.csv', prows),
                   ('patch_comparisons.csv', comparisons),
                   ('secondary_null_clusters.csv', secondary)]:
    st = io.StringIO()
    w = csv.DictWriter(st, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    buffers[name] = st.getvalue().encode()
buffers['audit.json'] = json.dumps(dict(
    status='PASS',
    archived_contact_checks=checks,
    models=400,
    models_per_peptide=MODELS_PER_GROUP,
    residues=GPC5_RESIDUES,
    top=top,
    cluster_counts=counts,
    residue_selection=('The analysed peptide residues are the lowest-dispersion '
                       'residues of each group, chosen before contacts are computed'),
    selected_residues=selection,
    contact_definition=('Minimum heavy-atom distance chain A to chain B; separate '
                        'selected-peptide-residue and whole-peptide contacts; '
                        'cutoffs 4/4.5/5 A'),
    labels_sha256=hashlib.sha256(labels_csv.read_bytes()).hexdigest(),
    prediction=False,
    refit=False), indent=2).encode()

b = io.BytesIO()
with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
    for name, v in buffers.items():
        z.writestr(name, v)
sys.stdout.buffer.write(b.getvalue())
