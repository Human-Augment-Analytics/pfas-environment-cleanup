# Molecular operations and adapted methodology

Scientific operations remain independently callable. SQLite remains the catalog;
there is no imported upstream workflow, CSV state, or additional execution layer.
Existing dirty-tree rules apply: use `--force` during development; dirty runs and
`--no-save` runs neither save nor reuse cached scientific results.

## Source and changes

Adapted from [nzh2534/tfa-eads](https://github.com/nzh2534/tfa-eads), commit
`385ab9f0a1c400e425b7e7956de1a84b10c0721a`:

- `src/tfa_eads/docking.py`: charge anchors, cation/polar-H/generic binding sites,
  farthest-point sampling, open approach directions, axial spins, outward clash
  resolution. Now in `pfas/core/docking.py` with frozen keyword-only parameters,
  validation, typed numerical inputs, and expanded orientation provenance.
- `src/tfa_eads/geometry.py`: rigid rotations, Fibonacci directions, Bondi vdW
  and Cordero covalent radii, connectivity inference, ETKDGv3 and force fields.
  Now in `pose_geometry.py`, `pose_rotations.py`, and `conformers.py`.
- `src/tfa_eads/workflow.py`: post-optimization noncovalent checks. Now independent
  of engines in `pose_geometry.validate_pose`, with catalog ancestry resolved by
  `pose_validation.py`. All failing checks are returned, rather than only the
  first rejection. Numerical convergence is recorded separately.
- `src/tfa_eads/ingest.py`: conservative acid/base SMARTS and charge changes.
  Now in `protonation.py`; no pandas, CSV ingestion, counterion stripping,
  molecule overwrites, or automatic state changes. Unlike the upstream rule's
  broad aliphatic-amine SMARTS, morpholine is explicitly excluded, matching the
  upstream stated conservative intent and reported as ambiguous.
- `src/tfa_eads/config.py`: docking distances, sampling counts, steric thresholds,
  random seeds, and proposed xTB/ORCA protocols. Gas-phase engine defaults remain
  unchanged here; the aqueous protocols must be selected explicitly.

The source checkout did not contain a LICENSE file. Attribution is preserved here;
no license grant is inferred. No upstream orchestration or engine runner is used.

## Species and conformers

```bash
pf_cli molecules validate 500 --ph 7
pf_cli molecules protonate 500 --ph 7
# The protonation result reports selector="molecule:ID" for the separate species.
pf_cli rdkit molecule:ID
pf_cli rdkit molecule:ID --conformers 20 --keep 10 --rmsd-prune 0.5 \
    --relaxation auto --seed 42 | pf_cli xtb --optimize
```

Bare numeric selectors retain the historical candidate-ID meaning. `molecule:ID`
selects a catalog molecular ID without assigning it a candidate identity. Derivation
records both molecular IDs, pH, method/version and changes in schema v5's
`molecular_lineage`. `catalog migrate` backs up schema v2/v3/v4 before upgrading.
Canonical SMILES comparisons reuse an existing derived species where available.
No historical geometry or molecule SMILES is replaced.

The rules are approximate **pH-7-only** predictions, not quantitative pKa estimates.
Validation distinguishes malformed SMILES/charge errors from approximate changes,
borderline groups, unsupported radicals/metals/dummy atoms and disconnected states.
Phosphates can have further ionization states the rules do not resolve. Ambiguous
states need scientific review. No counterions are silently dropped.

`--ph 7` with explicitly selected aqueous solvation stops before the engine probe
if a component needs changing or is unsupported. Without `--ph`, the caller selects
the species. Other pH values are rejected by this method. Specifying pH without
aqueous solvation is an error. Protonation always requires an explicit derivation.

The historical single-conformer command is unchanged. Multiple conformers use
single-thread ETKDGv3, deterministic seeds, RMSD pruning, optional MMFF/UFF relaxation
(`auto` selects MMFF when available), and energy sorting. Relaxation convergence and
force-field energy in kcal/mol are retained. Unavailable force fields cause a clear
error; `--relaxation none` is available. RMSD pruning after relaxation removes merged
conformers; equal energies alone never establish equivalence. These are isolated
conformers, not xTB-optimized structures. CREST remains a separate alternative.

## Placement, validation and ranking

```bash
pf_cli combine --host HOST_ID --guest GUEST_ID --method exterior
pf_cli combine --host HOST_ID --guest GUEST_ID --method docking --max-poses 24 --seed 7 \
    | pf_cli xtb --optimize --solvation alpb --solvent water --opt-level tight \
    | pf_cli geometries rank
pf_cli geometries validate GEOMETRY_ID
pf_cli geometries validate GEOMETRY_ID --dissociation-cutoff 4 \
    --close-contact-scale 0.78 --connectivity-scale 1.15
```

Exterior placement preserves its existing algorithm and single-object output.
Docking returns an array, possibly shorter than `--max-poses`; unsuccessful
clash-resolution attempts are discarded. No successful poses is an error. Each
saved pose has its own geometry ID, two parents, and a fragment boundary. Atom
indices in placement metadata are **zero-based**; host atoms precede guest atoms.
Host coordinates are unchanged, and guest transformations are rigid. Scientific
parameters, site type/atom/element, direction, axial rotation, and push distance
are retained in each geometry's `parameters`.

Docking currently supports single-fragment, net-anionic guests only. A SMILES graph
is mapped onto the coordinate-inferred XYZ adjacency by graph isomorphism; atom
counts alone are insufficient. The SMILES bond orders/formal charges are retained
on that mapped graph and specified stereocenters are checked against coordinates.
Equivalent symmetric mappings use RDKit's deterministic first match. Unverifiable
adjacency or conflicting specified stereochemistry is rejected rather than guessed.
Numerically degenerate charge-anchor axes have a deterministic fallback.

Initial docking rejects distances below 0.65 times summed vdW radii, with outward
pushes up to 2.5 Å in 0.25 Å steps. The optimization input boundary also rejects
initial intermolecular clashes. Post-optimization checks compare inferred bonds
against the original isolated components through geometry ancestry when available:

- Connectivity uses **1.15 times summed covalent radii**, including hydrogen and
  new cross-fragment bonds, to flag reactions and possible proton transfer.
- Dissociation uses minimum all-atom host/guest distance **greater than 4.0 Å**.
- Close contacts use intermolecular **heavy atoms** below **0.78 times summed vdW
  radii**. Results report atom pairs, measured distances and pair thresholds.

These are heuristics for noncovalent adsorption, not general chemical validity
criteria. Self-reference is the fallback for geometries without usable ancestry;
it cannot establish historical connectivity preservation. Catalog validation also
checks the component SMILES against coordinate adjacency and specified stereo, so
a self-reference cannot alone certify the original molecular identity. xTB integration applies
these checks to isolated and complex optimizations. Invalid results retain native
run files and immutable XYZ/stdout/stderr artifacts plus a failed scientific job
record with `converged=true` where appropriate. They are never registered as valid
geometries of the starting species. Development mode returns rejected XYZ inline
and removes its temporary run files according to the existing no-save policy.

`geometries rank` accepts stored IDs or a piped array of optimized catalog geometries.
It revalidates each geometry and excludes missing/unconverged energies and invalid
poses. Species, engine version, native scientific arguments, runtime and environment
must agree. It sorts **complex electronic energies**, with relative kcal/mol values;
it does not calculate adsorption energies or binding free energies. Array processing
in xTB is sequential and uses the existing optimizer for every item. A returned
per-pose calculation failure gives a nonzero CLI exit status while retaining the
array and other completed results. Catalog ranking requires saved geometries.

## Solvation and engine inputs

```bash
pf_cli geometries get 500 | pf_cli xtb --optimize --solvation alpb \
    --solvent water --opt-level tight --runtime apptainer --cpus 4
# Native ORCA input generation only; execution remains an explicit backend action.
pf_cli geometries get 500 | pf_cli orca-input --optimize \
    --method r2SCAN-3c --solvation cpcm --solvent water
pf_cli geometries get 500 --method xtb | pf_cli orca-input --single-point \
    --method wB97M-V --basis def2-TZVPD --solvation smd --solvent water
```

xTB uses its existing command builder, parser, execution and cache. `--solvation`
selects `gas` (default), `alpb` or `gbsa`; implicit solvent requires `--solvent`.
`--opt-level` accepts the native accuracy levels; omission preserves the native
historical default. Installed xTB must support the chosen model/solvent; engine
errors are retained rather than falling back to gas phase. See the
[xTB native command documentation](https://xtb-docs.readthedocs.io/en/latest/commandline.html).
Native argv including accuracy/solvation, version, electronic state, XYZ hash,
image/executable hashes and environment enter provenance and cache keys; pH and
validation parameters also enter the optimization key.

The existing dashboard scientific adapters accept `Calculation`/`ChemistryRequest`
solvation, solvent, xTB optimization accuracy, and ORCA method/basis parameters.
ORCA retains TightSCF, supports independent Opt/SP, CPCM and SMD native input blocks.
`orca-input` prepares JSON containing `input_text`, native argv and a scientific
input hash; it does not submit calculations. Native decks are inputs to the existing
`ORCACommandBuilder` and execution backends. No new ORCA subprocess wrapper or
mandatory two-stage workflow was added. The existing single-CPU dashboard ORCA
restriction and all MPI/runtime/container behavior are preserved.

`CRESTCommandBuilder` and its scientific adapter accept `solvation` and `solvent`;
explicit gas defaults remain unchanged. Historical `quick=True` retains its fixed
GBSA-water smoke settings and rejects conflicting overrides.

`containers/qe.def` builds QE 7.6 without configuring/linking Environ. No Environ
support is assumed or enabled. Integration is deferred: it needs a compatible
Environ source/version, explicit QE+Environ compilation, native `environ.in`, the
appropriate launch option, consistent SCCS settings for all energy legs and new
scientific verification. See the official [compilation instructions](https://github.com/environ-developers/Environ/blob/master/README.md).
No container build or MPI change was performed for this work.

## Comparisons and energy interpretation

`tests/fixtures/molecular/upstream-docking.json` freezes upstream pose coordinates
for an ammonium–TFA anion system using identical XYZ inputs and default parameters.
Tests compare every pose and site and verify deterministic rigid transformations.
`experiments/pf4/methodology-comparison.json` records input hashes and a direct
upstream comparison for the existing PF4–β-cyclodextrin coordinates: 24 poses,
maximum coordinate difference **0.0 Å**, and a passing historical-complex heuristic
validation. This used the same atom-mapped graphs in both implementations; it is
a geometric parity comparison, not an independent validation of chemical accuracy.
No new scientific energy calculation or dataset run was launched.

A frozen interaction energy subtracts component energies at complex coordinates.
A relaxed adsorption energy subtracts separately optimized isolated-component
energies, with matching charge/spin, method and solvent conventions. A thermodynamic
binding free energy additionally requires justified thermal, entropic, standard-state
and solvation treatment. Reproducing geometry sampling or either electronic energy
definition establishes neither the other definition nor a binding free energy.
