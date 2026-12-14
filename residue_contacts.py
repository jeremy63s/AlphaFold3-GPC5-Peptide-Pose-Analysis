"""Position-specific peptide-residue contacts on GPC5, from the linker+GAG models.

Unlike contact_patch.py, which collapses the peptide into one footprint, this keeps
each peptide position separate: for every model and every peptide residue, the
minimum heavy-atom distance to each of the 530 GPC5 construct residues. Positions
are indexed by C-terminal offset (c_offset 0 = terminal residue), so peptides of
different length are compared at matching offsets rather than by amino-acid identity.

The five peptide positions carried into the similarity comparison are selected per
group by positional dispersion (see peptide_dispersion.py), not by sequence
position.

Similarity between two peptides is the frequency-weighted Jaccard index over the
position x target-residue contact-frequency maps. Uncertainty is a matched-seed
block bootstrap: 2,000 resamples of the 20 seeds, all five samples of a selected
seed retained, the same resampled seed weights applied to every peptide.

Hydrogen and deuterium are excluded. Chain A is GPC5 (construct residues 1-530,
canonical UniProt numbering = construct + 24) and chain B is the peptide.
Reads existing aligned PDB exports; performs no prediction and no refitting.

Writes a ZIP archive to stdout:
    python residue_contacts.py --study-root <dir> --labels-run <dir> \\
        --contact-patch-data <dir>/data.json > residue-contacts.zip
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
from Bio.SeqUtils import seq1

sys.path.insert(0, str(Path(__file__).resolve().parent))
import subset_cluster_labels as s
from peptide_dispersion import lowest_dispersion_indices

# Internal peptide group identifiers. Manuscript display names:
# 20mer = G5-2; NTrunc = -6+G5-2; Ctrunc = G5-2-6; Scrambled unchanged.
order = ['20mer', 'NTrunc', 'Ctrunc', 'Scrambled']
cuts = [4., 4.5, 5.]
GPC5_RESIDUES = 530
CANONICAL_OFFSET = 24
MODELS_PER_GROUP = 100
PRIMARY_CUTOFF = 4.5
TOP_N_CONTACTS = 10
SELECTED_RESIDUES = 5
N_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261210
SEEDS_PER_GROUP = 20
SAMPLES_PER_SEED = 5

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--study-root', required=True, type=Path,
                    help='study directory containing analysis/ and convergence-benchmark/')
parser.add_argument('--labels-run', required=True, type=Path,
                    help='clustering run directory holding cluster_labels_all_models.csv')
parser.add_argument('--contact-patch-data', required=True, type=Path,
                    help='data.json written by contact_patch.py, for the aggregation check')
parser.add_argument('--condition', default='linkergags_v1', help='condition id in the registry')
parser.add_argument('--selected-residues', type=int, default=SELECTED_RESIDUES,
                    help='number of lowest-dispersion peptide residues to compare')
args = parser.parse_args()

root = args.study_root
bench = root/'convergence-benchmark'
labels_csv = args.labels_run/'cluster_labels_all_models.csv'

reg = json.loads((bench/'conditions.json').read_text())
c = next(c for c in reg['conditions'] if c['id'] == args.condition)
df, seeds, *_ = s.load_condition(bench, c, reg)
labels = pd.read_csv(labels_csv)
labels = labels[labels.condition == args.condition].set_index('label')
assert len(labels) == 400

raw = {}
profiles = {}
mrows = []
keys = None
checks = []
selection = {}

for g in order:
    sub = df[df.group == g].reset_index(drop=True)
    distances = []
    aas = None

    # Select this group's compared residues by positional dispersion, before any
    # contact is computed. Requires one pass over the group's peptide Calphas.
    ca_stack = []
    for row in sub.itertuples():
        safe = re.sub(r'[^A-Za-z0-9._-]+', '_', row.label).strip('_')
        ca_path = root/'analysis'/c['original_analysis_folder']/'aligned'/f'C{int(row.pose_cluster)}__{safe}.pdb'
        pep_numbers, pep_ca = s.read_ca(ca_path)
        ca_stack.append(pep_ca)
    sel_idx, dispersion = lowest_dispersion_indices(np.array(ca_stack), args.selected_residues)
    # Contact arrays are ordered C -> N, so convert N->C indices to C offsets.
    sel_offsets = sorted(len(pep_numbers) - 1 - i for i in sel_idx)
    selection[g] = dict(
        residue_numbers=[pep_numbers[i] for i in sel_idx],
        c_offsets=sel_offsets,
        dispersion_A=[round(float(dispersion[i]), 4) for i in sel_idx],
        excluded_min_dispersion_A=round(float(min(
            [dispersion[i] for i in range(len(dispersion)) if i not in sel_idx],
            default=float('nan'))), 4),
        peptide_residues=len(dispersion))
    for row in sub.itertuples():
        safe = re.sub(r'[^A-Za-z0-9._-]+', '_', row.label).strip('_')
        path = root/'analysis'/c['original_analysis_folder']/'aligned'/f'C{int(row.pose_cluster)}__{safe}.pdb'
        ga = []       # (GPC5 residue number, heavy-atom coordinate)
        pa = {}       # peptide residue number -> list of heavy-atom coordinates
        names = {}    # peptide residue number -> one-letter amino acid
        glabels = {}  # GPC5 residue number -> three-letter residue name
        for line in path.read_text().splitlines():
            if not line.startswith(('ATOM  ', 'HETATM')):
                continue
            el = line[76:78].strip() or line[12:16].strip()[0]
            if el in ['H', 'D']:
                continue
            ch = line[21]
            n = int(line[22:26])
            v = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if ch == 'A':
                ga.append((n, v))
                glabels[n] = line[17:20]
            elif ch == 'B':
                pa.setdefault(n, []).append(v)
                names[n] = seq1(line[17:20])
        nums = sorted(glabels)
        assert nums == list(range(1, GPC5_RESIDUES + 1))
        these = [seq1(glabels[n]) + str(n) for n in nums]
        if keys is None:
            keys = these
        assert these == keys
        # Peptide residues ordered C -> N, so offset 0 is the terminal residue
        # for every peptide regardless of length.
        pn = sorted(pa, reverse=True)
        aa = [names[n] for n in pn]
        if aas is None:
            aas = aa
        assert aa == aas
        assert pn == list(range(len(pn), 0, -1))
        gidx = np.array([n - 1 for n, v in ga])
        gxyz = np.array([v for n, v in ga])
        mins = []
        for n in pn:
            # Nearest atom of this one peptide residue per GPC5 atom, reduced to
            # a per-GPC5-residue minimum.
            d = cKDTree(pa[n]).query(gxyz)[0]
            r = np.full(GPC5_RESIDUES, np.inf)
            np.minimum.at(r, gidx, d)
            mins.append(r)
        distances.append(mins)
    X = np.array(distances)  # (models, peptide positions C->N, GPC5 residues)
    lab = labels.loc[sub.label].hdbscan_label.to_numpy(int)
    ids, cts = np.unique(lab[lab >= 0], return_counts=True)
    top = int(ids[np.argmax(cts)])
    # The predominant cluster must be unique; a tie is not resolved silently.
    assert (cts == cts.max()).sum() == 1
    raw[g] = dict(X=X, seeds=sub.seed.to_numpy(int), labels=lab, aas=aas, top=top)
    profiles[g] = {}
    for cut in cuts:
        M = X <= cut
        profiles[g][str(cut)] = {}
        for scope in ['all100', 'top']:
            sel = np.ones(MODELS_PER_GROUP, bool) if scope == 'all100' else lab == top
            F = M[sel].mean(0)
            anycontact = M[sel].any(2).mean(0)
            profiles[g][str(cut)][scope] = dict(
                n=int(sel.sum()),
                seeds=int(len(set(sub.seed[sel]))),
                aas_C_to_N=aas,
                sequence_N_to_C=''.join(reversed(aas)),
                frequency=F.tolist(),
                fraction_any_contact=anycontact.tolist())
            for o, aa in enumerate(aas):
                for i, f in enumerate(F[o]):
                    mrows.append(dict(peptide=g, cohort=scope, n=int(sel.sum()), cutoff_A=cut,
                                      c_offset=o,
                                      peptide_position_N_to_C=len(aas) - o,
                                      peptide_amino_acid=aa,
                                      gpc5_construct_residue=i + 1,
                                      gpc5_canonical_residue=i + 1 + CANONICAL_OFFSET,
                                      gpc5_amino_acid=keys[i][0],
                                      contact_fraction=float(f)))

# Every group must contribute the same C offsets, otherwise the position-matched
# comparison below would align different peptide positions to each other.
SEL_OFFSETS = selection[order[0]]['c_offsets']
assert all(selection[g]['c_offsets'] == SEL_OFFSETS for g in order), selection

# Aggregation check: the union over per-residue contacts must equal the
# whole-peptide and selected-residue masks written by contact_patch.py.
old = json.loads(args.contact_patch_data.read_text())
for g, d in raw.items():
    for cut in cuts:
        M = d['X'] <= cut
        for region, mm in [('whole', M.any(1)), ('last5', M[:, SEL_OFFSETS].any(1))]:
            assert np.array_equal(mm, np.array(old['model_data'][g]['masks'][region][str(cut)], bool))
    checks.append(dict(group=g, aggregation_matches_previous_whole_and_last5=True))


def wj(a, b, axis=None):
    """Frequency-weighted Jaccard: sum of elementwise minima over sum of maxima."""
    den = np.maximum(a, b).sum(axis=axis)
    num = np.minimum(a, b).sum(axis=axis)
    return np.divide(num, den, out=np.full(np.shape(den), np.nan), where=den > 0)


def safe(v):
    """JSON/CSV-safe scalar; an undefined (all-zero denominator) score becomes None."""
    return float(v) if np.isfinite(v) else None


pairs = list(itertools.combinations(order, 2))
same = []
cross = {}
summary = []
for cut in cuts:
    for scope in ['all100', 'top']:
        for a, b in pairs:
            A = np.array(profiles[a][str(cut)][scope]['frequency'])
            B = np.array(profiles[b][str(cut)][scope]['frequency'])
            # Compare only the C-terminal offsets the two peptides share.
            L = min(len(A), len(B))
            scores = wj(A[:L], B[:L], axis=1)
            for o, v in enumerate(scores):
                same.append(dict(peptide_A=a, peptide_B=b, cutoff_A=cut, cohort=scope,
                                 c_offset=o,
                                 amino_acid_A=raw[a]['aas'][o],
                                 amino_acid_B=raw[b]['aas'][o],
                                 weighted_jaccard=safe(v)))
            summary.append(dict(
                peptide_A=a, peptide_B=b, cutoff_A=cut, cohort=scope,
                last5_position_specific_weighted_jaccard=safe(wj(A[SEL_OFFSETS], B[SEL_OFFSETS])),
                common_C_offsets=L,
                common_offsets_position_specific_weighted_jaccard=safe(wj(A[:L], B[:L]))))
            if cut == PRIMARY_CUTOFF:
                # All-to-all offset map, which exposes contacts shifted between positions.
                matrix = [[safe(wj(aa, bb)) for bb in B] for aa in A]
                cross[f'{scope}|{a}|{b}'] = matrix

# Matched-seed block bootstrap on the all-100 cohort: resample the 20 seeds,
# keep all five samples of a selected seed, apply identical weights to every
# peptide. Processed in chunks of 100 resamples to bound memory.
rng = np.random.default_rng(BOOTSTRAP_SEED)
W = rng.multinomial(SEEDS_PER_GROUP, np.full(SEEDS_PER_GROUP, 1/SEEDS_PER_GROUP),
                    size=N_RESAMPLES)/SEEDS_PER_GROUP
seedprofiles = {}
for g, d in raw.items():
    assert set(d['seeds']) == set(seeds)
    assert all((d['seeds'] == seed).sum() == SAMPLES_PER_SEED for seed in seeds)
    M = d['X'] <= PRIMARY_CUTOFF
    seedprofiles[g] = np.array([M[d['seeds'] == seed].mean(0) for seed in seeds])
boot = {f'{a}|{b}': [] for a, b in pairs}
boot_offsets = {f'{a}|{b}': [] for a, b in pairs}
for start in range(0, N_RESAMPLES, 100):
    FP = {g: np.einsum('bs,slr->blr', W[start:start+100], S, optimize=True)
          for g, S in seedprofiles.items()}
    for a, b in pairs:
        A = FP[a]
        C = FP[b]
        L = min(A.shape[1], C.shape[1])
        boot[f'{a}|{b}'].extend(wj(A[:, SEL_OFFSETS], C[:, SEL_OFFSETS], axis=(1, 2)).tolist())
        boot_offsets[f'{a}|{b}'].extend(wj(A[:, :L], C[:, :L], axis=2).tolist())

bootstrap = []
for a, b in pairs:
    k = f'{a}|{b}'
    vals = np.array(boot[k])
    base = next(r for r in summary
                if r['peptide_A'] == a and r['peptide_B'] == b
                and r['cutoff_A'] == PRIMARY_CUTOFF and r['cohort'] == 'all100')
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    bootstrap.append(dict(
        peptide_A=a, peptide_B=b,
        metric='Last5 position-specific frequency weighted Jaccard',
        estimate=base['last5_position_specific_weighted_jaccard'],
        seed_bootstrap_p025=float(lo), seed_bootstrap_p975=float(hi)))
    for r in same:
        if (r['peptide_A'] == a and r['peptide_B'] == b
                and r['cutoff_A'] == PRIMARY_CUTOFF and r['cohort'] == 'all100'):
            v = np.array(boot_offsets[k])[:, r['c_offset']]
            r['bootstrap_p025'] = safe(np.nanpercentile(v, 2.5))
            r['bootstrap_p975'] = safe(np.nanpercentile(v, 97.5))
        else:
            r.setdefault('bootstrap_p025', None)
            r.setdefault('bootstrap_p975', None)

# Paired differences use the same resample index for both pairs.
gaps = []
active = np.array(boot['20mer|NTrunc'])
for key in ['20mer|Ctrunc', '20mer|Scrambled', 'NTrunc|Ctrunc', 'NTrunc|Scrambled']:
    v = active - np.array(boot[key])
    gaps.append(dict(comparison='active_pair_similarity minus ' + key,
                     bootstrap_p025=float(np.nanpercentile(v, 2.5)),
                     bootstrap_p975=float(np.nanpercentile(v, 97.5))))

# Highest-frequency target residues per peptide position; all 530 are in the full CSV.
rankings = []
for g in order:
    P = profiles[g][str(PRIMARY_CUTOFF)]['all100']
    F = np.array(P['frequency'])
    for o, aa in enumerate(P['aas_C_to_N']):
        for rank, i in enumerate(np.argsort(-F[o], kind='stable')[:TOP_N_CONTACTS], 1):
            rankings.append(dict(peptide=g, c_offset=o,
                                 peptide_position_N_to_C=len(F) - o,
                                 peptide_amino_acid=aa, rank=rank,
                                 gpc5_construct_residue=int(i + 1),
                                 gpc5_canonical_residue=int(i + 1 + CANONICAL_OFFSET),
                                 gpc5_amino_acid=keys[i][0],
                                 models_contacting=int(round(F[o, i]*MODELS_PER_GROUP)),
                                 fraction_any_GPC5_contact=P['fraction_any_contact'][o]))

payload = dict(keys=keys, profiles=profiles, same_offset=same, cross=cross,
               summary=summary, bootstrap=bootstrap, gaps=gaps, rankings=rankings)
buffers = {'data.json': json.dumps(payload, allow_nan=False).encode()}
for name, rows in [('per_peptide_residue_contact_frequencies.csv', mrows),
                   ('same_C_offset_comparisons.csv', same),
                   ('pair_summary.csv', summary),
                   ('seed_bootstrap.csv', bootstrap),
                   ('top10_contacts_per_peptide_residue.csv', rankings)]:
    st = io.StringIO()
    fields = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(st, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    buffers[name] = st.getvalue().encode()
buffers['audit.json'] = json.dumps(dict(
    status='PASS',
    models=400,
    cohorts=['all100', 'top'],
    C_offset_zero='Terminal amino acid; increasing offset moves toward N terminus',
    residue_selection=('Compared peptide positions are the lowest-dispersion residues '
                       'of each group, chosen before contacts are computed'),
    selected_residues=selection,
    sequences={g: ''.join(reversed(d['aas'])) for g, d in raw.items()},
    aggregation_checks=checks,
    bootstrap=dict(resamples=N_RESAMPLES,
                   unit=('20 matched seeds; all 5 samples retained; same resampled '
                         'seed weights across peptides'),
                   cohort='all100',
                   cutoff_A=PRIMARY_CUTOFF),
    labels_sha256=hashlib.sha256(labels_csv.read_bytes()).hexdigest(),
    no_new_predictions=True,
    no_refit=True), indent=2).encode()

b = io.BytesIO()
with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
    for n, v in buffers.items():
        z.writestr(n, v)
sys.stdout.buffer.write(b.getvalue())
