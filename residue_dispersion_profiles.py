"""Per-residue ensemble-mean pose and positional dispersion for one condition.

For each peptide group: average the Calpha coordinate of residue i across that
group's models in the shared GPC5 frame, then measure how far each model's own
residue i sits from that mean. Residue i is only ever compared with residue i.
The reported mean_distance_A is the dispersion used to select which peptide
residues enter the clustering and contact analyses (see peptide_dispersion.py).

Reads existing aligned PDB exports and the condition registry. Performs no
realignment, clustering or prediction.

Run:
    python residue_dispersion_profiles.py --study-root <dir> \\
        --condition linkergags_v1 --out <output dir>
"""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Internal peptide group identifiers. Manuscript display names:
# 20mer = G5-2; NTrunc = -6+G5-2; Ctrunc = G5-2-6; Scrambled unchanged.
GROUP_ORDER = ['20mer', 'NTrunc', 'Ctrunc', 'Scrambled']
DISPLAY = {'20mer': 'G5-2', 'NTrunc': '-6+G5-2', 'Ctrunc': 'G5-2-6', 'Scrambled': 'Scrambled'}
COLORS = {'20mer': '#2a78d6', 'NTrunc': '#eb6834', 'Ctrunc': '#1baf7a', 'Scrambled': '#eda100'}
IDEAL_CA = 3.8


def read_ca(path):
    """Ordered chain-B Calpha coordinates with their residue numbers."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.startswith('ATOM  ') and line[21:22] == 'B' and line[12:16].strip() == 'CA':
            rows.append((int(line[22:26]), [float(line[30:38]), float(line[38:46]), float(line[46:54])]))
    assert rows, path
    numbers = [n for n, _ in rows]
    assert numbers == sorted(numbers) and numbers == list(range(numbers[0], numbers[0]+len(numbers))), path
    coords = np.array([c for _, c in rows], float)
    assert np.isfinite(coords).all(), path
    return numbers, coords


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study-root', required=True, type=Path)
    parser.add_argument('--condition', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()

    benchmark = args.study_root/'convergence-benchmark'
    registry = json.loads((benchmark/'conditions.json').read_text())
    cond = next(c for c in registry['conditions'] if c['id'] == args.condition)
    summary = args.study_root/'analysis'/cond['original_analysis_folder']/'models_summary.csv'
    assert hashlib.sha256(summary.read_bytes()).hexdigest() == cond['models_sha256']
    rows = list(csv.DictReader(summary.open()))
    per_group = int(cond.get('models_per_group', 35))
    assert len(rows) == per_group*len(GROUP_ORDER)

    args.out.mkdir(parents=True, exist_ok=True)
    aligned = args.study_root/'analysis'/cond['original_analysis_folder']/'aligned'
    spread_rows, mean_rows, group_data, diagnostics = [], [], {}, []

    for group in GROUP_ORDER:
        selected = sorted([r for r in rows if r['group'] == group],
                          key=lambda r: (r['job'], int(r['model_idx'])))
        assert len(selected) == per_group, (group, len(selected))
        stack, labels, first = [], [], None
        for row in selected:
            safe = re.sub(r'[^A-Za-z0-9._-]+', '_', row['label']).strip('_')
            path = aligned/f"C{int(row['pose_cluster'])}__{safe}.pdb"
            numbers, coords = read_ca(path)
            if first is None:
                first = numbers
            assert numbers == first, (group, row['label'])
            # Centroid in the summary must match these coordinates: same frame.
            centroid = np.array([float(row['centroid_'+k]) for k in 'xyz'])
            assert np.abs(coords.mean(0)-centroid).max() < 1e-3, row['label']
            stack.append(coords)
            labels.append(row['label'])
        stack = np.array(stack)                      # models x residues x 3
        n_models, length = stack.shape[0], stack.shape[1]
        mean_pose = stack.mean(axis=0)               # residues x 3
        deltas = np.linalg.norm(stack - mean_pose[None, :, :], axis=2)   # models x residues

        spacing = np.linalg.norm(np.diff(mean_pose, axis=0), axis=1)
        group_data[group] = dict(mean_pose=mean_pose, deltas=deltas, spacing=spacing,
                                 n=n_models, length=length, labels=labels)
        diagnostics.append(dict(
            group=DISPLAY[group], models=n_models, residues=length,
            mean_pose_ca_spacing_min_A=round(float(spacing.min()), 3),
            mean_pose_ca_spacing_median_A=round(float(np.median(spacing)), 3),
            mean_pose_ca_spacing_max_A=round(float(spacing.max()), 3),
            mean_pose_span_A=round(float(np.linalg.norm(mean_pose[-1]-mean_pose[0])), 3),
            collapsed_residues_under_2A=int((spacing < 2.0).sum()),
            overall_mean_distance_A=round(float(deltas.mean()), 3)))

        for i in range(length):
            d = deltas[:, i]
            spread_rows.append(dict(
                condition=args.condition, group=DISPLAY[group], residue_index=i+1,
                residue_number=first[i], models=n_models,
                mean_distance_A=round(float(d.mean()), 4),
                rms_distance_A=round(float(np.sqrt((d**2).mean())), 4),
                sd_distance_A=round(float(d.std(ddof=1)), 4),
                median_distance_A=round(float(np.median(d)), 4),
                p90_distance_A=round(float(np.percentile(d, 90)), 4),
                max_distance_A=round(float(d.max()), 4)))
            mean_rows.append(dict(
                condition=args.condition, group=DISPLAY[group], residue_index=i+1,
                residue_number=first[i],
                mean_x=round(float(mean_pose[i, 0]), 4),
                mean_y=round(float(mean_pose[i, 1]), 4),
                mean_z=round(float(mean_pose[i, 2]), 4),
                ca_spacing_to_next_A=(round(float(spacing[i]), 4) if i < length-1 else None)))

    def write(name, data):
        path = args.out/name
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    spread_sha = write('per_residue_spread.csv', spread_rows)
    mean_sha = write('mean_pose_coordinates.csv', mean_rows)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.4))
    fig.subplots_adjust(left=.06, right=.985, top=.84, bottom=.115, hspace=.42, wspace=.22)
    ymax = max(float((g['deltas'].mean(0)+g['deltas'].std(0, ddof=1)).max()) for g in group_data.values())
    for ax, group in zip(axes.flat[:4], GROUP_ORDER):
        g = group_data[group]
        x = np.arange(1, g['length']+1)
        mean_d, sd = g['deltas'].mean(0), g['deltas'].std(0, ddof=1)
        ax.fill_between(x, np.maximum(mean_d-sd, 0), mean_d+sd, color=COLORS[group], alpha=.18, linewidth=0)
        ax.plot(x, mean_d, color=COLORS[group], marker='o', markersize=3.4, linewidth=1.6)
        ax.set_title(f"{DISPLAY[group]} — n={g['n']} models, {g['length']} residues", fontsize=10.5)
        ax.set_xlabel('residue (N → C)', fontsize=9)
        ax.set_ylabel('mean distance to mean pose (Å)', fontsize=9)
        ax.set_xticks(x[::1 if g['length'] <= 14 else 2])
        ax.set_ylim(0, ymax*1.08)
        ax.grid(alpha=.15); ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)

    ax = axes.flat[4]
    for group in GROUP_ORDER:
        g = group_data[group]
        ax.plot(np.arange(1, g['length']+1), g['deltas'].mean(0), color=COLORS[group],
                marker='o', markersize=3, linewidth=1.5, label=DISPLAY[group])
    ax.set_title('All four groups overlaid', fontsize=10.5)
    ax.set_xlabel('residue (N → C)', fontsize=9)
    ax.set_ylabel('mean distance to mean pose (Å)', fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=.15); ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)

    ax = axes.flat[5]
    for group in GROUP_ORDER:
        g = group_data[group]
        ax.plot(np.arange(1, g['length']), g['spacing'], color=COLORS[group],
                marker='s', markersize=3, linewidth=1.4, label=DISPLAY[group])
    ax.axhline(IDEAL_CA, color='#444', linestyle='--', linewidth=1)
    ax.text(0.98, IDEAL_CA, ' real Cα–Cα ≈ 3.8 Å', transform=ax.get_yaxis_transform(),
            ha='right', va='bottom', fontsize=8, color='#444')
    ax.set_title('Diagnostic: Cα–Cα spacing along each mean pose', fontsize=10.5)
    ax.set_xlabel('residue pair i → i+1', fontsize=9)
    ax.set_ylabel('spacing in mean pose (Å)', fontsize=9)
    ax.set_ylim(0, max(4.2, max(float(g['spacing'].max()) for g in group_data.values())*1.15))
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=.15); ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)

    fig.suptitle('Per-residue dispersion about the ensemble-mean pose', y=.975, fontsize=15)
    fig.text(.5, .905, 'Residue i of every model is compared only with residue i of its own group’s mean pose, '
             'in the shared GPC5 frame. Shaded band is ±1 SD across models.', ha='center', fontsize=10)
    fig.text(.06, .040, 'The mean pose is a per-residue coordinate average, not a physical structure. Where its Cα–Cα spacing (last panel) falls well below 3.8 Å,',
             fontsize=8.3, va='center', color='#333')
    fig.text(.06, .017, 'that group’s poses occupy different sites and the average lies between them; read those Y values as dispersion, not as deviation from a real conformation.',
             fontsize=8.3, va='center', color='#333')
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(args.out/f'per_residue_spread.{ext}', dpi=200)
    plt.close(fig)

    report = dict(status='PASS', condition=args.condition,
                  models_per_group=per_group, groups=diagnostics,
                  definition='mean_distance_A = mean over models of |model residue i - mean residue i|',
                  frame='shared GPC5 reference frame; no realignment',
                  per_residue_spread_sha256=spread_sha, mean_pose_sha256=mean_sha,
                  source_models_sha256=cond['models_sha256'])
    (args.out/'per-residue-report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
