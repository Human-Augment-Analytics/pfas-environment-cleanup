# Scientific catalog integration: first working slice

This iteration establishes the candidate catalog, coordinate evidence, ordered
ensembles and their independent Python/CLI interfaces. It does **not** complete
the execution/result migration. Scientific preparation, catalog command generation,
attempt import and managed-job mappings remain explicit follow-up boundaries.
The operational database remains authoritative for existing managed-job results.
Empty catalog calculation/result inventories mean “not imported”, not “never run”.

## Run without a server

From the checkout, with Python 3.12:

```bash
python -m pfas --workspace /persistent/pfas catalog init
export PFAS_WORKSPACE=/persistent/pfas
python -m pfas candidates list
python -m pfas candidates show 500 501
printf '500\n501\n' | python -m pfas candidates show --ids-from -
python -m pfas candidates artifacts 500
python -m pfas catalog verify
python -m pfas catalog legacy-report .dashboard/tasks.sqlite
```

All ordinary output is JSON, errors go to stderr, failures return status 1 and
argparse usage errors return status 2. Global `--workspace` and optional `--json`
belong before command groups. Positional IDs and `--ids-from` are alternatives.
Multi-candidate output is always a list of `{candidate_id, data}` records, even
for one candidate. No aliases or new installed console entry point are required.

Default persistent storage is `~/.local/share/pfas`. An explicit `--workspace`
overrides `PFAS_WORKSPACE`. Without either, reads fall back to the shipped seed
only if the default database does not exist. Explicitly configured missing,
corrupt or unsupported workspaces fail; they never silently fall back. Writes
require explicit initialization. Parser construction reads neither environment
variables nor stdin.

`catalog init` copies the shipped full seed, including its immutable dataset
artifact. It refuses existing databases. For another source:

```bash
python -m pfas --workspace /persistent/other catalog init --empty
python -m pfas --workspace /persistent/other catalog import-candidates \
    shivani_ml_models/cluster_centers.csv --revision SOURCE_COMMIT
```

The seed contains all 1,000 original candidates, original IDs/order, cluster size,
CID, SMILES and every original feature string and source-row field. Its source
revision is `db84bb75c63ede7f95fbafe18c321051ad18bfce`; source SHA-256 is
`94808373ee5c285851157591f5f9700d9c68107557ab17676bdf0b9f2087f1b1`.
The import timestamp records the import, not an invented dataset creation date.
Copying a seed retains its original import timestamp.

Identical-byte imports are no-ops. A different source colliding with any candidate
ID rejects the entire transaction, even if its representative identity matches;
revising datasets needs an explicit future policy. Duplicate headers, malformed
rows, missing identities and negative cluster sizes fail. Failed transactions can
leave unreferenced blobs but no partial relational import. Numerical features,
including Charge, remain cluster descriptors; none becomes a representative
molecule's electronic state.

Actual demonstration: candidate 500 has PubChem CID 5361; candidate 501 has CID
3018074. Neither has scientific results in the seed. No fabricated calculations or
results were attached to them. The dashboard candidate index now uses these same
SQLite records; its existing frontend shape and TFA compatibility constant remain.
Offline seed-validation/campaign scripts still explicitly accept historical CSV
inputs; these are not dashboard/candidate-query runtime dependencies.

## Geometry evidence

```bash
python -m pfas geometries add --xyz validated.xyz --candidate 500 \
    --system 'explicit system context' --provenance provenance.json
python -m pfas geometries show GEOMETRY_ID
python -m pfas geometries export GEOMETRY_ID > exact-original.xyz
python -m pfas ensembles add GEOMETRY_ID_1 GEOMETRY_ID_2 \
    --provenance provenance.json
python -m pfas ensembles show ENSEMBLE_ID
```

These examples require real user-supplied inputs; there is no automatic geometry
selection/generation. Omit candidate context for reusable or reference geometries.
Optional `--molecule INTEGER` records an explicit identity assertion, not a chemical
validation. References are distinct from clustering candidates: `reference_molecules`
links `tfa` to CID 8442 and neutral TFA SMILES. Query this table with SQLite/Python;
a separate reference CLI has not been implemented.

XYZ syntax, finite coordinates, real element symbols and ordered atoms use the
existing validator, now owned by `pfas.core.coordinates`. The dashboard imports
its compatibility module rather than duplicating validation. Export preserves
original bytes. Ensembles require at least two distinct geometry records, common
identity context, ordered elements, cell and periodicity. Labels are not evidence
of chemical validity. Matching element sequences cannot prove identical atom
mapping between chemically equivalent atoms.

`--parent ID` requires matching identity context and ordered atoms. For periodic
records pass `--cell cell.json` (three finite, independent Cartesian lattice
vectors in angstrom) and `--periodicity '[true,true,true]'`. Electronic charge and
spin belong to calculations, not coordinates. Geometry registration does not
validate bonds, identity, molecular charge, spin or the quality of a conformer.
Provenance is explicit caller-supplied JSON; automated generator/version/seed
capture and producing-attempt lineage are not exposed yet.

## Package, schema and workspace

```text
pfas/app/cli.py                  argparse, JSON/stdin/stdout adapters
pfas/core/workspace.py           SQLite transactions, hashing, immutable blobs
pfas/core/candidates.py          transactional import, scientific inventory
pfas/core/coordinates.py         existing ordered XYZ/spin validator
pfas/core/geometries.py          geometry and ensemble evidence
pfas/core/legacy.py              read-only operational migration preflight
pfas/core/schema.sql             explicit schema (application version 2)
pfas/data/catalog.sqlite        shipped read-only seed for fresh-checkout reads
pfas/data/artifacts/...          exact archived original dataset

PFAS_WORKSPACE/
    catalog.sqlite
    artifacts/<hash-prefix>/<sha256>
```

SQLite foreign keys are enabled on **every** connection; readers use `mode=ro`,
writers `mode=rw` and `BEGIN IMMEDIATE`. SQL parameters bind user values. There is
no ORM, job scheduler, registry framework, FastAPI dependency or import-time I/O.
Schema version 2 deliberately rejects prototype v1 rather than treating its
structural differences as compatible. Future schema changes need explicit migrations.

| Entity | Relationships and meaning |
| --- | --- |
| artifacts | SHA-256 PK, relative path, byte size; exact immutable content |
| data_sources | dataset artifact FK, original filename, optional revision, import time |
| molecules | CID + original SMILES identity pair, no canonicalization |
| reference_molecules | stable reference ID → molecule, descriptive JSON |
| candidates | original cluster ID → representative molecule + data source; size, feature JSON, raw row JSON |
| geometries | optional molecule and candidate context → exact XYZ artifact and original filename; parent/producer, cell, periodicity and provenance |
| ensembles / ensemble_members | candidate context, provenance; explicit ordered geometry membership |
| calculations | geometry XOR ensemble; engine, operation, charge, multiplicity, parameter JSON and specification hash |
| calculation_inputs | calculation + logical filename → exact artifact |
| execution_attempts | calculation → many attempts; argv, distinct planned/observed JSON, status and times |
| attempt_artifacts | attempt + logical filename → output artifact |
| results | attempt → optional scientific result; convergence, acceptance, energy/unit and output geometry/ensemble |

The last five tables retain the prototype's starting structure but **do not yet
have supported write APIs/CLI operations**. Their presence is not a claim that
arbitrary input decks match a declared geometry or method. Do not populate them
through ad hoc SQL and treat the records as scientifically validated. Artifact
role/format metadata is currently implicit in geometry/input/output relationships;
a general role/format association and per-result multiplicity remain future work.
A nullable molecule link makes reusable/reference geometries possible without
forcing them into a candidate. Explicit host–guest component mappings remain open;
no generalized chemical ontology was added.

Programmatic entry points are keyword-only functions in the core modules:
`workspace.initialize/connect/verify/put_artifact`,
`candidates.import_candidates/list_candidates/inventory`,
`geometries.add/show/export/add_ensemble/ensemble`, and `legacy.report`.
No API requires parsing command-line arguments or starting a service.

Artifacts stream through a temporary file, hashing and copying in one pass.
Atomic hard-link publication cannot overwrite an existing blob; existing content
is rechecked before reuse. Explicit verification checks SQLite integrity, FKs,
paths, byte sizes and SHA-256. Files are read-only by convention, not a security
boundary. No container images are archived or repeatedly hashed by these APIs;
existing reviewed-image guards are unchanged. No automatic GC or synchronization.
Do not execute engines under `artifacts/`. Persistent mutable calculation staging
must be implemented separately with exclusive file creation before catalog command
generation can be offered.

Back up the database **and** artifact tree together. Stop writers and copy the
whole workspace, or take a SQLite online backup in a controlled writer pause and
copy all blobs referenced by that snapshot. Do not copy only a live SQLite file.
Paths are relative so the resulting workspace can be moved intact. A failed
initialization/import can leave unused blobs; retain them until a separately
reviewed cleanup policy exists. Hard-link support is required on the artifact
filesystem; multi-host shared-filesystem concurrency is not validated.

## Engine integration assessment and remaining boundaries

All seven existing command builders and `engine_cli.build_command` were inspected.
They accept native prepared inputs; their staging methods do not generate scientific
decks. The existing scientific adapters generate fixed reviewed protocols.

| Engine | Existing reusable functionality | Catalog preparation status |
| --- | --- | --- |
| ORCA | `engine_adapters/orca.py`: r2SCAN-3c SP/optimization, single CPU; standalone driver builder | Not wired yet |
| xTB | `engine_adapters/xtb.py` and `engines.xtb`: validated XYZ/state, GFN2 CLI | Not wired yet |
| CP2K | adapter: nonperiodic wavelet PBE/MOLOPT/GTH pilot; explicit basis/potential dependencies | Not wired; stored periodic cells must not be passed to this nonperiodic generator |
| QE | existing pipeline preparation plus adapter deck transformation/parsing; builder stages deck + pseudopotentials | Not wired; periodic preparation needs its existing pipeline contract, not molecular adapter substitution |
| CREST | adapter: starting XYZ, search options; standalone builder | Not wired yet |
| CENSO | adapter: ordered conformers, refinement input, external config/dependency paths | Not wired; config and actual ORCA/xTB paths must remain consistent |
| PySCF | adapter: exact archived shared-kernel driver, geometry and fixed PBE/3-21G settings | Not wired yet |

No `calculations command` example is advertised as runnable from this catalog yet.
Native, modules, Apptainer, srun and sbatch composition remains independently usable
through the existing `engine_cli` APIs and [standalone documentation](standalone-engines.md).
The next slice should prepare from an explicit geometry/ensemble, archive every
materialized dependency and code revision, stage into a fresh persistent directory,
then compose `build_command` from existing builders. Preserve ORCA's single-driver
and pilot CPU restrictions; resource requests are not scientific parallelism.
Candidate-only commands must not select an arbitrary geometry.

Output parsers, `engine_cli.metadata` and dashboard reproducibility manifests
already exist. Reuse them for an explicit attempt-import operation. Archive failed,
unconverged and unparseable evidence; do not equate exit status with acceptance.
Keep requested configuration separate from observed facts; unknown versions stay
unknown. An executable hash alone never identifies all loaded libraries/environment.
No new scientific runtime validation was performed in this slice.

The current manager keeps queue/review tokens, integrity checks, reconciliation,
cancellation, retries, accounting, grouped allocations and workflow dependencies.
None was replaced. A future bridge needs task-ID → calculation/attempt-ID mappings,
reliable idempotent publication, failure recovery and one scientific-result owner.
Do not have compute jobs write the shared scientific SQLite database or start a
second queue owner. The frontend inventory remains on its established operational
API; candidate identities/features now come from the catalog through that API.

## Legacy and derived scientific data

Read-only inspection of `.dashboard/tasks.sqlite` found 5,658 task rows and 19,674
artifact references: 4,334 succeeded, 1,014 interrupted, 300 canceled, 10 failed.
It uses JSON task rows plus artifacts, batches, settings and workflow-related tables.
`catalog legacy-report` reproduces counts/statuses/integrity without changing bytes,
importing records, resolving artifact paths or claiming scientific completeness.
No legacy import was performed. Existing scripts and artifact contents are untouched.
A real importer must preserve original IDs/scheduler IDs, classify native inputs,
retain unclassifiable legacy JSON, validate artifact contents and recover workflow
links without guessing identities, versions or methods.

`experiments/pf4/STATUS-2026-12-01.md` distinguishes frozen gas-phase interaction
energies from solution binding thermodynamics and calorimetry. Its host/guest/complex
coordinates and CREST ensemble can become reusable geometry records with source
artifact provenance. Measurement CSV rows, native logs, scheduler excerpts and
supporting PDF/workbooks must be archived with their actual definitions. No automatic
PF4 result ingestion was performed; timed-out/unconverged legs are not accepted energy
results, and calorimetry is not an engine single-point result.

Derived results are deferred. A small follow-up schema can use
`derived_results(id, kind, value, unit, definition_json, compatibility_json)` plus
`derived_result_inputs(derived_result_id, role, source_attempt_id, coefficient)`
with FK to the specific accepted source result. Frozen interaction roles are
complex (+1), host (-1), guest (-1). Validate common method/environment/energy
definition, explicit partition and fragment coordinates before deriving a value.
Do not infer compatibility from three numbers or build a workflow graph engine.

## Validation scope

The prototype archive/directory, tests, sample CSV and sample workspace were absent.
Only loose README, schema, catalog implementation and CLI were found and reviewed;
the missing prototype test suite could not be run. New repository tests cover full
source preservation, query operation with CSV access blocked, FK rollback, import
conflicts/idempotence, artifact dedup/corruption, relocation, CLI JSON/stdin/errors,
non-destructive legacy reporting, exact XYZ export, periodic geometry, ordered
ensembles and parent lineage. Geometry fixtures are explicitly synthetic and
unlinked to real candidates. Preparation, execution attempts, parsed result import,
managed-job mappings and seven-engine catalog command generation are not validated
or implemented by these tests. Existing runtime tests are a separate regression
check, not new scientific runtime evidence.

Validation completed on 2026-12-08:

- `.venv/bin/pytest tests/catalog -q`: 16 passed.
- `.venv/bin/pytest -q -m 'not slow' -o session_timeout=180`: 456 passed,
  8 deselected, 8 warnings, 106.65 seconds outside the sandbox. The preceding
  default-limit run reached 351 passes before its 60-second session timeout.
- Targeted Ruff lint/format and ty checks passed for `pfas`, its tests, modified
  compatibility modules, `engines` and `engine_cli`.
- Full candidate import and artifact verification used actual dataset bytes.
  Legacy preflight used the real database in read-only mode. CLI output for 500
  and 501 was demonstrated in `/tmp/pfas-catalog-candidates-500-501.json`; the
  preflight report is `/tmp/pfas-catalog-legacy-report.json`.
- Regression mocks and synthetic fixtures establish software behavior only.
  No scientific engine calculations, PACE submissions or container builds ran.
