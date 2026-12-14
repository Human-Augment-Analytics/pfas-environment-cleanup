# Gated PySCF adsorption screening (v2) — implementation + full seed-set results

This folder contains an updated PySCF-based screening implementation for
TFA (trifluoroacetic acid) adsorption on the seed-set adsorbate molecules,
together with a complete run over the 969-molecule seed set.

It builds on the `pyscf_screening/` script in this repository. Three things
changed relative to that version:

## 1. Surface-to-surface probe placement

The TFA probe is positioned using bounding-box surfaces: the probe's minimum-z
is placed 3.0 Å above the adsorbent's maximum-z extent (x/y aligned by
centroid), instead of a fixed offset from the adsorbent's centroid.
Centroid-based placement puts the probe *inside* the molecular body for any
molecule larger than ~7 Å across, which produces sub-bond-length contacts and
unphysical, strongly repulsive energies. Bounding-box placement keeps the
fragments at a physical contact distance for molecules of any size.

## 2. Gates that gate

Every row that enters the results file must pass all of:

| Gate | Rule | Purpose |
|---|---|---|
| Convergence | the SCF must converge | unconverged calculations are rejected, not recorded |
| Placement | minimum inter-fragment atomic distance ≥ 2.5 Å | rejects overlapping/implausible placements before any SCF |
| Completeness | `E_complex` consistent with `E_adsorbent + E_pfas` (eps 0.05 Ha) | catches lost atoms / broken combined-molecule calculations |

Molecules that fail a gate are written to a separate **typed rejection file**
with a machine-readable reason (`rejections_typed.csv`) — nothing is dropped
silently, and rejected molecules stay visible as candidates for other tiers.

## 3. Resume support

The script detects an existing output CSV, builds the set of already-completed
(adsorbent, PFAS) pairs, and skips them *before* any geometry generation or
SCF work, then appends new rows one molecule at a time. An interrupted run
can simply be relaunched with the same command; wall-clock limits on a
cluster do not lose completed work.

## Files

| File | Description |
|---|---|
| `pyscf_pfas_screening.py` | the screening script (all changes above) |
| `input_seedset_969.csv` | input molecule list (`cluster`, `medoid_SMILES`) |
| `results_gated_seedset.csv` | 955 gate-passing results over the 969-molecule seed set |
| `rejections_typed.csv` | 14 typed rejections with machine-readable reasons |
| `run_slurm_template.sbatch` | example SLURM submission template for cluster runs |

## How to run

```bash
python pyscf_pfas_screening.py \
    --csv input_seedset_969.csv \
    --pfas TFA \
    --basis 3-21g \
    --xc pbe \
    --nthreads 8 \
    --output results_gated.csv
```

Environment used for the included results: Python 3.12, PySCF 2.15.0,
RDKit 2026.09.2, pandas 3.1.1, numpy 2.5.5. Runtime is roughly 3–8 minutes
per molecule on 8 CPU cores, depending on molecule size. For large sets,
split the input CSV into shards and run one job per shard (see the SLURM
template), then concatenate the output CSVs.

## Results summary (969-molecule seed set, TFA)

- **955 gate-passing results + 14 typed rejections = 969/969 accounted.**
  Every input molecule is either a banked result or a logged rejection.
- Rejection reasons: 10 `adsorbent_scf_unconverged`, 4 `complex_scf_unconverged`.
  All 14 are charge-separated species (zwitterions, internal salts,
  multi-sulfonate dyes) whose SCF does not converge at the 3-21g/PBE tier.
  These are tier limitations, not invalid molecules.
- All 955 rows: `converged = True`, completeness gate passed, minimum
  inter-fragment distance 2.8–8.0 Å.
- E_ads range [−74.7, +7.4] kJ/mol, median −0.8 kJ/mol.

Ten strongest binders:

| cluster | E_ads (kJ/mol) |
|---|---|
| s0007 | −74.7 |
| s0010 | −43.1 |
| s0137 | −37.9 |
| s0462 | −34.5 |
| s0548 | −24.8 |
| s0534 | −23.8 |
| s0032 | −20.5 |
| s0907 | −16.3 |
| s0898 | −15.3 |
| s0151 | −12.9 |

The strongest binders are amide/carbonyl-rich molecules with H-bond donors —
the binding that survives at this tier is electrostatic (H-bonding), which is
consistent with the method's lack of dispersion (below).

## Output schema

Each row of `results_gated_seedset.csv` is one (adsorbate × TFA) interaction:

| Column | Meaning |
|---|---|
| `cluster`, `adsorbent_smiles` | seed-set molecule ID and SMILES |
| `pfas_name` | the PFAS probe placed (TFA for this run) |
| `e_adsorbent_hartree` | DFT total energy of the adsorbate molecule alone |
| `e_pfas_hartree` | DFT total energy of the TFA probe alone (constant across rows) |
| `e_complex_hartree` | DFT total energy of the placed complex |
| `e_adsorption_hartree` / `_kcal_mol` / `_kj_mol` | `E_ads = E_complex − (E_adsorbent + E_pfas)` in three units; negative = binding |
| `basis_set`, `method`, `xc_functional` | theory level (3-21g / DFT / PBE) |
| `converged` | the complex SCF converged |
| `min_fragment_distance_a` | closest atom–atom distance between the two fragments after placement |
| `completeness_ok` | the completeness gate passed |
| `n_atoms_adsorbent`, `n_atoms_pfas`, `n_atoms_complex` | atom counts (must add up) |

Units: 1 Hartree = 627.5 kcal/mol = 2625.5 kJ/mol.

## Known limitations (read before using the numbers)

- **No dispersion.** PBE with a 3-21g basis has no van der Waals attraction,
  so dispersion-dominated binding reads as ≈ 0 kJ/mol. The values that do
  come through are electrostatic/specific interactions (H-bonds). Treat this
  tier as a *ranking/descriptor* tier.
- **Single-point energies on a force-field-relaxed geometry.** The placed
  complex is pre-relaxed with MMFF (best effort, skipped on failure) and then
  evaluated with one SCF; there is no DFT-level geometry optimization at this
  tier, so the values are placement-quality binding estimates, not relaxed
  binding energies.
- **Calibration.** Absolute values at this tier should be calibrated against
  higher-tier calculations (periodic DFT with dispersion) on a shared subset
  before any quantitative use; the schema is designed to make that join
  straightforward (join on SMILES).
