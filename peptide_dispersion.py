"""Per-residue positional dispersion of peptide poses, and selection of the
lowest-dispersion positions.

Dispersion of peptide residue i within one peptide group is the mean, over that
group's models, of the Euclidean distance between the model's own Calpha position
for residue i and the group's ensemble-mean Calpha position for residue i, in the
shared GPC5 frame. Residue i is only ever compared with residue i, and no further
superposition is applied. This is the same definition reported by
residue_mean_pose.py as mean_distance_A.

Selecting by dispersion, rather than by sequence position, is the criterion used
for the contact-fingerprint and clustering analyses.
"""
import numpy as np


def per_residue_dispersion(stack):
    """Mean distance to the ensemble-mean position, per residue.

    stack: (models, residues, 3) chain-B Calpha coordinates in the shared frame.
    """
    stack = np.asarray(stack, float)
    assert stack.ndim == 3 and stack.shape[2] == 3, stack.shape
    assert np.isfinite(stack).all()
    mean_pose = stack.mean(axis=0)
    return np.linalg.norm(stack - mean_pose[None, :, :], axis=2).mean(axis=0)


def lowest_dispersion_indices(stack, count):
    """Indices of the `count` lowest-dispersion residues, returned in N->C order.

    Exact ties are broken toward the C terminus so the selection is deterministic.
    Returns the selected indices and the full per-residue dispersion profile.
    """
    dispersion = per_residue_dispersion(stack)
    assert 0 < count <= len(dispersion), (count, len(dispersion))
    order = sorted(range(len(dispersion)), key=lambda i: (float(dispersion[i]), -i))
    return sorted(order[:count]), dispersion
