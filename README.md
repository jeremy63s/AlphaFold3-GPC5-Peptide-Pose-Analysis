# AlphaFold 3 GPC5 peptide pose analysis

A pipeline for predicting peptide poses on glypican-5 with modelled
glycosaminoglycan chains and a C-terminal PEG linker, clustering the resulting
poses by their C-terminal geometry, and comparing where different peptides contact
the target.

Covers input construction for the linker chemistry, the prediction runs, HDBSCAN
pose clustering, per-residue contact analysis and the similarity figures.

## Peptide identifiers

Internal identifiers appear in the code, filenames and output tables. Manuscript
display names are:

| Internal | Display |
|---|---|
| `20mer` | G5-2 |
| `NTrunc` | -6+G5-2 |
| `CTrunc`, `Ctrunc` | G5-2-6 |
| `Scrambled` | Scrambled |

`Ctrunc` and `CTrunc` both occur: the prediction inputs use `CTrunc`, the analysis
registry uses `Ctrunc`. They are the same peptide.

## Model and condition

All reported models come from condition `linkergags_v1`: 4 peptides x 20 matched
random seeds x 5 diffusion samples = 400 models, 100 per peptide. Target is the
530-residue GPC5 construct (canonical UniProt numbering = construct residue + 24).
Each prediction includes the GAG chains and the PEG linker; every peptide runs the
identical seed list, and the archived MSAs and templates are unchanged from the
parent no-linker condition.

Settings: 10 recycles, 5 diffusion samples, bucket 1024, data pipeline disabled
(archived MSAs and templates reused), image `local/alphafold3:20261207-1540398`.

## Pipeline

Steps 1-4 run inside the AlphaFold 3 container image and use its bundled
`alphafold3` and RDKit packages. Steps 5-10 run in a plain Python environment
(`requirements.txt`).

`peptide_dispersion.py` is a shared module, not a step: it defines per-residue
positional dispersion and the selection of the lowest-dispersion residues, and is
imported by steps 7-9.

1. **`build_linker_component.py`** — builds CCD component `LPG`: C-terminal
   lysine, side-chain triazole from the DBCO cycloaddition, propanamide spacer and
   a 12-unit methoxy-PEG stub (70 heavy atoms).

   ```
   python build_linker_component.py linker-LPG.cif
   ```

2. **`prepare_linker_inputs.py`** — writes the fold-input JSON for every job. The
   linker is declared as bonded ligand chain E rather than an extra residue, which
   keeps all protein sequences, MSAs and templates byte-identical to the parent
   condition.

   ```
   python prepare_linker_inputs.py --source-run <no-linker-run> \
       --output-run <new-run> --linker-cif linker-LPG.cif
   ```

3. **`validate_linker_inputs.py`** — parses the inputs and builds features on CPU,
   without inference, to confirm chain IDs, declared bonds and token counts.

   ```
   python validate_linker_inputs.py --study-dir /study
   ```

4. **`run_predictions.py`** — runs the jobs serially and verifies each finished job
   for five complete samples, finite scores and the expected chain IDs.

   ```
   python run_predictions.py --run-dir <run> --model-dir <af3-model-params>
   ```

5. **`align_poses.py`** — places every complex in one GPC5 reference frame by
   Kabsch superposition on Calpha atoms with pLDDT >= 70 in both the reference and
   the model, dropping pairs that still deviate by more than 4 A and refitting (at
   most four cycles). The transformation is applied to the whole complex,
   including peptide, glycan and linker atoms. Reference and model residues are
   matched by global pairwise sequence alignment keeping identical positions, so
   truncated and full-length peptides share one frame without peptide refitting.

   ```
   python align_poses.py --input-dir <predictions> --out-dir <study>/analysis/<condition>/aligned \
       --reference gpc5_reference_frame.cif --job-filter linkergags_v1
   ```

   The reference structure that defines the published frame is included here as
   `gpc5_reference_frame.cif` (see Reference frame below). It must be passed
   explicitly: without `--reference` the script falls back to the highest-ranking
   model among its inputs, which yields a different frame and coordinates that
   will not match any published table.

   Every later step reads these aligned exports and never realigns. Alignment
   quality per model is written to `alignment_quality.csv`.

6. **`residue_dispersion_profiles.py`** — per-residue ensemble-mean pose and
   positional dispersion for each peptide group: the mean distance from each
   model's own Calpha for residue i to that group's mean Calpha for residue i.
   These profiles define which residues the later steps analyse.

   ```
   python residue_dispersion_profiles.py --study-root <study> \
       --condition linkergags_v1 --out dispersion/
   ```

7. **`subset_cluster_labels.py`** — HDBSCAN pose clustering. Distance is pairwise
   RMSD of corresponding chain-B Calpha positions in the common GPC5 frame, with no
   realignment, restricted to the five lowest-dispersion peptide residues of each
   group. One independent fit
   per condition x peptide group; groups and conditions are never pooled.
   Parameters are the scikit-learn defaults recorded in `pose-hdbscan-v1.json`
   (`min_cluster_size=5`, `min_samples=None`, `cluster_selection_method='eom'`),
   with a 300-shuffle row-order audit because tied mutual-reachability distances
   can move a boundary model.

   ```
   python subset_cluster_labels.py --study-root <study> \
       --registry <study>/convergence-benchmark/conditions.json \
       --run-id <new-run-name> --residue-subset dispersion:5 --algorithm hdbscan \
       --conditions linkergags_v1
   ```

   The selected residue numbers, their dispersion values and the margin to the
   first excluded residue are recorded in `fit_summary.csv`.

8. **`contact_patch.py`** — per-residue GPC5 contact footprints (minimum
   heavy-atom distance, cutoffs 4.0/4.5/5.0 A), for the five lowest-dispersion
   peptide residues and for the whole peptide, summarised per cohort and compared
   between peptides with a frequency-weighted Jaccard index.

   ```
   python contact_patch.py --study-root <study> \
       --labels-run <study>/convergence-benchmark/runs/<run> > contact-patch.zip
   ```

9. **`residue_contacts.py`** — the same contacts kept position-specific, indexed by
   C-terminal offset, with a matched-seed block bootstrap (2,000 resamples of the
   20 seeds; all five samples of a selected seed retained; identical resampled seed
   weights across peptides). Requires `data.json` from step 6 for its aggregation
   check. Both scripts re-derive the dispersion selection themselves rather than
   assuming fixed sequence positions.

   The script that produced the reported figures reads this step's output.

   ```
   python residue_contacts.py --study-root <study> \
       --labels-run <study>/convergence-benchmark/runs/<run> \
       --contact-patch-data contact-patch/data.json > residue-contacts.zip
   ```

10. **`plot_jaccard.py`** — draws the two similarity figures. The estimates and
   percentile endpoints are embedded in the script exactly as produced by step 7;
   it plots them and does not recompute them.

   ```
   python plot_jaccard.py --output-dir figures
   ```

## Reference frame

Every reported coordinate is expressed in the GPC5 frame of a single reference
prediction, included here so the alignment can be reproduced exactly:

- File: `gpc5_reference_frame.cif`
- SHA-256: `d7171fa525086c6859b58bc5fa4bc743247e15e8f988d766ced3914db0dd6dc4`
- Contents: the GPC5 construct chain only, 530 residues and 4,137 atoms, with
  per-atom pLDDT retained in the B-factor field

Only the GPC5 chain determines the frame, so this file contains that chain alone,
extracted from the reference prediction without altering any coordinate or pLDDT
value. Its coordinates derive from an AlphaFold Server prediction and are not
covered by the MIT license in `License`, which applies to the code in this
repository; see the AlphaFold Server output terms at
alphafoldserver.com/output-terms.

Passing the full two-chain reference instead reproduces identical results; the
peptide chain is ignored during superposition.

## Inputs not contained in this directory

Steps 6-9 read the condition registry (`convergence-benchmark/conditions.json`,
which carries SHA-256 hashes of the model tables and distance matrices) and the
aligned per-model PDB exports written by step 5. Steps 1-4 additionally require
the AlphaFold 3 model parameters, the archived MSAs and templates, and the
ionized-saccharide CCD definitions from the parent condition.

The archived aligned exports are named `C<n>__<label>.pdb`, where the prefix is a
pose-cluster index assigned by the original combined pipeline; steps 6-9 read that
pattern. `align_poses.py` writes `<label>.pdb` without the prefix, since the
clustering is now a separate, later step.

## Similarity measure

Similarity between two peptides is a frequency-weighted Jaccard index: the sum of
elementwise minima divided by the sum of elementwise maxima of their contact
frequency vectors (0 = disjoint, 1 = identical). It compares exact residues and
does not treat adjacent residues as equivalent. In step 6 the vectors are contact
frequencies per GPC5 residue; in step 9 they are per peptide position x GPC5
residue, so a contact that moves to a different peptide position lowers the score.
These two statistics are not interchangeable and are reported separately.

## Scope

Clustering, cohort selection and contact comparison are descriptive. The scripts
produce no p-values for binding, no affinity estimates and no equivalence tests;
cluster selection enriches convergence, and samples drawn from one seed are
correlated rather than independent replicates.

## License

MIT. See `License`.
