"""Pose clustering restricted to a subset of peptide residues.

Protocol family `pose-subset-cluster-v1`. The distance is pairwise RMSD of
corresponding chain-B Calpha positions in the common GPC5 frame, with no
realignment, computed over a chosen residue subset. One independent fit per
registered condition x peptide group; groups and conditions are never pooled.

Options:

  --residue-subset  dispersion:N | last:N | first:N | index:i,j,k (1-based, N->C) | all
  --algorithm       hdbscan | kmeans (kmeans requires --k)

`dispersion:N` selects the N peptide residues with the lowest positional
dispersion within each peptide group (see peptide_dispersion.py), which is the
criterion used for the reported analysis: `--residue-subset dispersion:5
--algorithm hdbscan` on condition `linkergags_v1`.

Reads existing aligned PDB exports and the condition registry. Performs no
realignment, refitting of alignments, or prediction.

Run:
    python subset_cluster_labels.py --study-root <dir> \\
        --registry <dir>/convergence-benchmark/conditions.json \\
        --run-id <new-run-name> --conditions linkergags_v1
"""
import argparse
import hashlib
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import HDBSCAN, KMeans

from peptide_dispersion import lowest_dispersion_indices

# Internal peptide group identifiers. Manuscript display names:
# 20mer = G5-2; NTrunc = -6+G5-2; Ctrunc = G5-2-6; Scrambled unchanged.
GROUPS = ['20mer', 'NTrunc', 'Ctrunc', 'Scrambled']
HDBSCAN_PARAMS = dict(min_cluster_size=5, min_samples=None,
                      cluster_selection_method='eom', allow_single_cluster=False)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scope_rng(scope):
    return np.random.default_rng(int(hashlib.sha256(scope.encode()).hexdigest()[:8], 16))


def read_ca(path):
    """Ordered chain-B Calpha coordinates with their residue numbers."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.startswith('ATOM  ') and line[21:22] == 'B' and line[12:16].strip() == 'CA':
            rows.append((int(line[22:26]),
                         [float(line[30:38]), float(line[38:46]), float(line[46:54])]))
    assert rows, path
    numbers = [n for n, _ in rows]
    assert numbers == sorted(numbers), path
    assert numbers == list(range(numbers[0], numbers[0] + len(numbers))), path
    coords = np.array([c for _, c in rows], float)
    assert np.isfinite(coords).all(), path
    return numbers, coords


def parse_subset(spec, stack):
    """Resolve a subset spec to 0-based residue indices, N->C order preserved.

    Returns the indices and, for dispersion selection, the per-residue dispersion
    profile it was chosen from; otherwise None.
    """
    length = stack.shape[1]
    kind, _, arg = spec.partition(':')
    if kind == 'dispersion':
        idx, dispersion = lowest_dispersion_indices(stack, int(arg))
        return idx, dispersion
    if kind == 'all':
        idx = list(range(length))
    elif kind == 'last':
        n = int(arg)
        assert 0 < n <= length, (spec, length)
        idx = list(range(length - n, length))
    elif kind == 'first':
        n = int(arg)
        assert 0 < n <= length, (spec, length)
        idx = list(range(n))
    elif kind == 'index':
        idx = [int(v) - 1 for v in arg.split(',') if v.strip()]
        assert idx and all(0 <= i < length for i in idx), (spec, length)
        assert len(set(idx)) == len(idx), spec
        idx = sorted(idx)
    else:
        raise SystemExit(f'unknown --residue-subset {spec!r}')
    return idx, None


def subset_rmsd_matrix(stack):
    """Pairwise RMSD over the stacked (models x residues x 3) coordinates, no superposition."""
    diff = stack[:, None, :, :] - stack[None, :, :, :]
    dist = np.sqrt((diff ** 2).sum(-1).mean(-1))
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0.0)
    assert np.isfinite(dist).all()
    return dist


def load_condition(bench, condition, registry):
    """Canonical-order model table for one condition: registry seed order, then model_idx.

    Registry paths (`models_csv`, `settings_json`, `pose_rmsd_matrix`) are relative to the
    benchmark folder; `original_analysis_folder` is relative to the study root.
    """
    source = bench / condition['models_csv']
    assert sha256(source) == condition['models_sha256'], source
    assert sha256(bench / condition['settings_json']) == condition['settings_sha256']
    df = pd.read_csv(source)
    seeds = list(condition.get('seeds') or registry['seeds'])
    samples = int(condition.get('samples_per_seed', 5))
    per_group = int(condition.get('models_per_group', len(df) // len(GROUPS)))
    assert len(df) == per_group * len(GROUPS), (len(df), per_group)
    assert set(df.group) == set(GROUPS)
    assert not df.duplicated(['group', 'seed', 'model_idx']).any()
    assert not df.label.duplicated().any()
    assert per_group == len(seeds) * samples, (per_group, len(seeds), samples)
    rank = {s: i for i, s in enumerate(seeds)}
    df['_rank'] = df.seed.astype(int).map(rank)
    assert not df._rank.isna().any()
    df = df.sort_values(['group', '_rank', 'model_idx'], kind='stable').drop(columns='_rank')
    return df, seeds, samples, per_group


def group_stack(root, condition, sub):
    """Aligned chain-B Calpha coordinates for one group, in the row order of `sub`."""
    aligned = root / 'analysis' / condition['original_analysis_folder'] / 'aligned'
    stack, numbers = [], None
    for row in sub.itertuples():
        safe = re.sub(r'[^A-Za-z0-9._-]+', '_', row.label).strip('_')
        path = aligned / f'C{int(row.pose_cluster)}__{safe}.pdb'
        nums, coords = read_ca(path)
        if numbers is None:
            numbers = nums
        assert nums == numbers, row.label
        # The registered centroid must match these coordinates: same frame, same export.
        centroid = np.array([float(getattr(row, 'centroid_' + k)) for k in 'xyz'])
        assert np.abs(coords.mean(0) - centroid).max() < 1e-3, row.label
        stack.append(coords)
    return np.array(stack), numbers


def fit_hdbscan(dist):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        model = HDBSCAN(metric='precomputed', copy=True, **HDBSCAN_PARAMS).fit(dist)
    return model.labels_.astype(int), model.probabilities_.astype(float)


def fit_kmeans(points, k, scope):
    """Coordinate-space KMeans on the flattened subset positions.

    Unlike HDBSCAN this cannot consume the precomputed RMSD matrix; with no
    superposition the flattened subset coordinates give the same geometry, since
    squared Euclidean distance between flattened vectors is the subset RMSD
    times sqrt(number of residues). Every model gets a cluster; there is no noise.
    """
    flat = points.reshape(len(points), -1)
    seed = int(scope_rng(scope).integers(0, 2**31 - 1))
    model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(flat)
    return model.labels_.astype(int), np.ones(len(flat), float)


def partition(keys, labels):
    clusters = {}
    for key, lab in zip(keys, labels):
        clusters.setdefault(int(lab), set()).add(key)
    noise = frozenset(clusters.pop(-1, set()))
    return frozenset(frozenset(v) for v in clusters.values()), noise


def permutation_audit(dist, keys, labels, scope, n_perm):
    """Refit on shuffled row orders; tied mutual-reachability distances move boundary models."""
    rng = scope_rng(scope)
    canonical = partition(keys, labels)
    counts, sizes = {}, []
    for _ in range(n_perm):
        perm = rng.permutation(len(keys))
        lab_p, _ = fit_hdbscan(dist[np.ix_(perm, perm)])
        shuffled = np.empty_like(lab_p)
        shuffled[perm] = lab_p
        part = partition(keys, shuffled)
        counts[part] = counts.get(part, 0) + 1
        clusters = [int((shuffled == c).sum()) for c in set(shuffled.tolist()) - {-1}]
        sizes.append(max(clusters) if clusters else 0)
    modal = max(counts.values())
    return dict(perm_shuffles=n_perm, perm_distinct_partitions=len(counts),
                perm_canonical_partition_fraction=counts.get(canonical, 0) / n_perm,
                perm_canonical_is_modal=counts.get(canonical, 0) == modal,
                perm_largest_cluster_min=int(min(sizes)), perm_largest_cluster_max=int(max(sizes)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--study-root', required=True, type=Path)
    p.add_argument('--registry', required=True, type=Path)
    p.add_argument('--run-id', required=True)
    p.add_argument('--residue-subset', default='dispersion:5')
    p.add_argument('--algorithm', default='hdbscan', choices=['hdbscan', 'kmeans'])
    p.add_argument('--k', type=int, default=None, help='cluster count for --algorithm kmeans')
    p.add_argument('--permutations', type=int, default=300)
    p.add_argument('--conditions', default='', help='comma-separated subset of registry ids')
    p.add_argument('--analysis-image', default='')
    args = p.parse_args()
    assert (args.algorithm == 'kmeans') == (args.k is not None), 'kmeans requires --k'

    root = args.study_root.resolve()
    registry = json.loads(args.registry.read_text())
    wanted = [c.strip() for c in args.conditions.split(',') if c.strip()]
    conditions = [c for c in registry['conditions'] if not wanted or c['id'] in wanted]
    assert conditions, 'no conditions selected'

    bench = args.registry.resolve().parent
    out = bench / 'runs' / args.run_id
    assert not out.exists(), f'{out} exists; run ids are never reused'
    out.mkdir(parents=True)
    (out / 'subset-matrices').mkdir()

    label_rows, fits, checks = [], [], []
    for condition in conditions:
        df, seeds, samples, per_group = load_condition(bench, condition, registry)
        full_blocks = {}
        for group in GROUPS:
            sub = df[df.group == group].reset_index(drop=True)
            assert len(sub) == per_group, (condition['id'], group, len(sub))
            assert set(sub.seed.astype(int)) == set(seeds)
            assert sub.groupby('seed').model_idx.apply(
                lambda s: set(s.astype(int)) == set(range(samples))).all()

            stack, numbers = group_stack(root, condition, sub)
            idx, dispersion = parse_subset(args.residue_subset, stack)
            points = stack[:, idx, :]
            selection_dispersion, selection_margin = '', ''
            if dispersion is not None:
                selection_dispersion = ','.join(f'{dispersion[i]:.4f}' for i in idx)
                excluded = [dispersion[i] for i in range(len(dispersion)) if i not in idx]
                # Gap between the worst selected residue and the best excluded one;
                # a small value means the selection is close to a tie.
                selection_margin = (round(float(min(excluded) - max(dispersion[i] for i in idx)), 4)
                                    if excluded else '')
            dist = subset_rmsd_matrix(points)
            full_blocks[group] = (list(sub.label), subset_rmsd_matrix(stack))

            scope = f"{condition['id']}|{group}"
            if args.algorithm == 'hdbscan':
                labels, prob = fit_hdbscan(dist)
                audit = permutation_audit(dist, list(sub.label), labels, scope, args.permutations)
            else:
                labels, prob = fit_kmeans(points, args.k, scope)
                audit = dict(perm_shuffles=0, note='KMeans uses n_init=10, not the shuffle audit')

            pd.DataFrame(dist, index=sub.label, columns=sub.label).to_csv(
                out / 'subset-matrices' / f"{condition['id']}__{group}.csv")

            tagged = sub.copy()
            tagged.insert(0, 'condition', condition['id'])
            tagged['fit_scope'] = scope
            tagged['fit_n_models'] = len(sub)
            tagged['residue_subset'] = args.residue_subset
            tagged['subset_residue_numbers'] = ','.join(str(numbers[i]) for i in idx)
            if dispersion is not None:
                tagged['subset_residue_dispersion_A'] = ','.join(
                    f'{dispersion[i]:.4f}' for i in idx)
            tagged['cluster_algorithm'] = args.algorithm
            tagged['cluster_label'] = labels
            tagged['cluster_probability'] = prob
            # Duplicate columns under the earlier names used by downstream scripts.
            tagged['hdbscan_label'] = labels
            tagged['hdbscan_probability'] = prob
            label_rows.append(tagged)

            counts = {int(c): int((labels == c).sum()) for c in sorted(set(labels.tolist()))}
            clustered = {c: n for c, n in counts.items() if c >= 0}
            best = max(clustered, key=lambda c: (clustered[c], -c)) if clustered else None
            fits.append(dict(
                condition=condition['id'], group=group, models=len(sub),
                peptide_residues=stack.shape[1], subset_size=len(idx),
                subset_residue_numbers=','.join(str(numbers[i]) for i in idx),
                algorithm=args.algorithm, clusters=len(clustered),
                selection_dispersion_A=selection_dispersion,
                selection_margin_A=selection_margin,
                noise=counts.get(-1, 0),
                largest_cluster=clustered[best] if best is not None else 0,
                largest_cluster_label=best if best is not None else '',
                largest_cluster_seeds=(int(sub.seed[labels == best].nunique())
                                       if best is not None else 0),
                cluster_counts=json.dumps(clustered), **audit))

        # The registered matrix covers only residues matched to the truncated
        # reference peptide, so values differ from the all-residue block here by
        # residue selection; both are in the same coordinate frame.
        if condition.get('pose_rmsd_matrix'):
            path = bench / condition['pose_rmsd_matrix']
            assert sha256(path) == condition['pose_rmsd_matrix_sha256'], path
            registered = pd.read_csv(path, index_col=0)
            worst = 0.0
            for group, (keys, block) in full_blocks.items():
                ref = registered.loc[keys, keys].to_numpy(float)
                worst = max(worst, float(np.abs(ref - block).max()))
            checks.append(dict(condition=condition['id'],
                               full_matrix_max_abs_diff_A=worst,
                               agrees_within_tolerance=bool(worst < 1e-3),
                               tolerance_A=1e-3,
                               coordinate_source='analysis/<condition>/aligned/*.pdb',
                               note=('Informational. The registered matrix and the aligned '
                                     'exports are different residue selections in the same '
                                     'frame; this script uses the aligned exports.')))

    labels_df = pd.concat(label_rows, ignore_index=True)
    labels_df.to_csv(out / 'cluster_labels_all_models.csv', index=False)
    fits_df = pd.DataFrame(fits)
    fits_df.to_csv(out / 'fit_summary.csv', index=False)

    snapshot = dict(
        protocol_version='pose-subset-cluster-v1',
        parent_protocol='pose-hdbscan-v1',
        run_id=args.run_id,
        declared=('Residue-subset pose clustering. Distance restricted to the selected peptide '
                  'Calpha positions; fit scope, estimator and parameters otherwise unchanged.'),
        distance=('Pairwise RMSD of corresponding chain-B Calpha positions over the selected '
                  'residues, in the common GPC5 frame, no realignment'),
        residue_subset=args.residue_subset,
        residue_selection=('Lowest positional dispersion within each peptide group'
                           if args.residue_subset.startswith('dispersion:')
                           else 'Fixed sequence positions'),
        fit_scope='One independent fit per condition x peptide group; never pooled',
        row_order='Registry seed order, then model_idx',
        algorithm=args.algorithm,
        params=HDBSCAN_PARAMS if args.algorithm == 'hdbscan' else dict(n_clusters=args.k, n_init=10),
        permutation_audit=dict(permutations=args.permutations, used_for_selection=False),
        full_matrix_reproduction=checks,
        conditions=[c['id'] for c in conditions],
        versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__),
        analysis_image=args.analysis_image,
        script_sha256=sha256(Path(__file__)),
        registry_sha256=sha256(args.registry),
        labels_sha256=sha256(out / 'cluster_labels_all_models.csv'),
        inputs_readonly=True, realignment=False, reprediction=False)
    (out / 'protocol-snapshot.json').write_text(json.dumps(snapshot, indent=2))

    print(json.dumps(dict(run=str(out), checks=checks,
                          fits=fits_df.drop(columns=[c for c in fits_df.columns
                                                     if c.startswith('perm_')]).to_dict('records')),
                     indent=2))


if __name__ == '__main__':
    main()
