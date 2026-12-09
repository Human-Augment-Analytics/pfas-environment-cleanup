# Scientific catalog: geometry preparation and two-molecule complexes

The local path is candidate/SMILES → RDKit ETKDGv3 → inline SQLite geometry →
molecular JSON → routine GFN2-xTB pre-optimization → a new immutable geometry.
Two existing geometries can also be placed as an exterior host–guest pair and
piped into xTB. No server, operational queue, runtime CSV lookup, Open Babel or
workflow engine is involved in this path.

Routine preparation writes **geometries, not jobs**. The comprehensive `jobs`
table is reserved for consequential scientific calculations whose energies or
properties enter comparisons. Failures are diagnostics and batch-summary entries;
failed preparation does not create persistent jobs or successful cache entries.
The shipped seed and dashboard task database are unchanged.

## Initialize and migrate explicitly

Use the repository Python 3.12 environment with RDKit (`chemistry` dependency
group). From the checkout:

```bash
source .venv/bin/activate
export PFAS_WORKSPACE=/persistent/pfas
python -m pfas catalog init
python -m pfas catalog migrate
python -m pfas catalog verify
```

Choose a writable persistent directory. Skip `init` for an existing workspace.
Global `--workspace PATH`, before the command group, overrides `PFAS_WORKSPACE`.
Without either, persistent writes use `~/.local/share/pfas`. Unconfigured
read-only candidate browsing can still use the shipped complete seed. Writes
require initialization/migration and never modify the seed automatically.

Initialization exclusively copies the existing v2 seed and dataset artifact.
Migration supports v2 and the interim v3 implementation, producing **v4**.
It makes a SQLite online backup named `catalog.v2.backup.sqlite` or
`catalog.v3.backup.sqlite`, then migrates transactionally and checks foreign keys
before commit. Repeating a successful migration is a no-op. Failure rolls back
and retains the backup; an existing backup is never overwritten. Investigate and
move a failed migration's backup explicitly before retrying. Stop other writers
while migrating, and back up/relocate the database and artifact tree together.

All candidate IDs, source rows, existing geometry IDs/bytes, artifact links,
ensembles and historical calculations/attempts/results are retained. Legacy XYZ
artifacts are verified and copied inline without deleting their original files.
Interim v3 jobs remain historical evidence. Their first successful producing job
supplies basic geometry provenance; new preparation creates no such jobs.
Custom v2 catalogs containing duplicate SMILES fail safely instead of silently
merging identities or reassigning historical references.

## Final schema

The [complete v4 schema](scientific-schema-v4.sql) is a reference snapshot; use
`catalog init`/`catalog migrate` to create a catalog. The executable migration is
`pfas/core/migration.py` with its explicitly named SQL migration files. The
existing `schema.sql` remains the v2 initialization baseline.

| Table | Meaning |
| --- | --- |
| `molecules` | Existing integer ID, unique exact SMILES, nullable PubChem CID, nullable default charge and positive default multiplicity |
| `geometries` | Existing text ID; primary and optional secondary molecule FKs; complete inline XYZ and exact SHA-256; zero-based fragment boundary; `created_by`, version, parameters JSON, creation time; primary and secondary parent geometry FKs |
| `jobs` | Consequential calculation provenance: molecule/input/output geometry FKs, program/version/operation, arguments/outputs JSON, input hash, executable/argv/environment, git identity, status/user/timestamps |
| `candidates`, `data_sources`, `artifacts`, `reference_molecules` | Original cluster mapping and source evidence, immutable historical artifacts/logs and independent reference identities |
| Existing ensemble/calculation/attempt/result tables | Retained historical records; no competing scientific database was introduced |

Text geometry IDs preserve existing foreign-key relationships. Legacy evidence
columns such as system label, original filename, artifact hash, cell, periodicity
and old provenance remain for compatibility; no new comment/description column
was added. Legacy geometries with unknown molecular context remain intact.
**New** geometry inserts require molecular identity, inline XYZ, hash and creator.
New manual imports require `--molecule` or `--candidate` and store their supplied
provenance in `parameters_json` as well as the retained compatibility field.

Indexes cover molecule identities, coordinate hashes, both parents, generation
cache keys, and scientific job inputs/outputs. Geometry UPDATE and DELETE triggers
make stored geometries immutable. Complex metadata must describe two nonempty
components with an integer boundary; isolated geometries have neither secondary
identity nor boundary. Job triggers enforce molecular/component identity and
boundary consistency across input/output geometries. Application validators also
check XYZ syntax, finite coordinates, ordered elements and electronic-state parity.

There is **no unique coordinate-hash constraint**. Identical coordinates with
different settings or parents remain distinct records. Compatible repeated
requests can reuse a geometry; `--force` always creates a new provenance record,
even when its XYZ/hash is identical. `catalog verify` checks inline hashes, SQLite
integrity, foreign keys and archived artifact bytes.

## RDKit commands

```bash
python -m pfas rdkit 'CCO'
python -m pfas rdkit 500
python -m pfas rdkit 501
python -m pfas rdkit 500 --seed 43
python -m pfas rdkit '[NH4+]'
python -m pfas rdkit '[CH3]'
python -m pfas rdkit '[CH3]' --multiplicity 2
python -m pfas rdkit status
```

Numeric inputs are original **cluster IDs**, not PubChem CIDs or molecule primary
keys. Other inputs are exact SMILES identities, registered if unseen. Equivalent
but differently written SMILES are not automatically canonicalized.

RDKit parses SMILES, adds hydrogens, obtains formal charge and embeds one ETKDGv3
conformer with one embedding thread. It performs no force-field or xTB
optimization. Radicals/non-main-group systems conservatively retain NULL spin;
ordinary closed-shell molecules use singlet preparation. This is an assumption,
not a ground-state determination. The clustering dataset's `Charge` feature is
never used as molecular charge. Disconnected fragments use RDKit's embedding
defaults; their relative arrangement is not a prepared host–guest pose.

Each geometry records program/version in dedicated columns and concise method,
seed, protocol version, Git commit/status and effective state provenance. Nondefault
fallback settings are retained. A SHA-256 key over canonical scientific input and
effective parameters enables reuse independently of Git commits. Individual `--charge` and
`--multiplicity` overrides affect only that geometry's preparation parameters;
they never replace molecular defaults inferred from SMILES. Valid geometries with
unresolved state are retained and reported; xTB requires a resolved state.

## Batch generation and resume

After reviewing the implementation, launch the complete dataset yourself:

```bash
python -m pfas rdkit --all --workers 15
```

The main process queries the catalog, submits unique SMILES/settings to process
workers, and is the only SQLite writer. Each worker uses one RDKit embedding
thread. Each completed geometry is committed separately. Repeating the command
reuses compatible geometries and retries previous failures or unfinished work.
There are no persistent failed preparation jobs or intermediate execution history.
Avoid overlapping batch invocations against one workspace; this is not a
cross-process claiming or distributed scheduling system.

Stdout contains one structured summary: total candidates, unique identities,
completed new embeddings, cache hits, successful geometries (including cached
ones), unresolved states/identities, failures with messages, and elapsed seconds.
Progress goes to stderr. Failed embeddings do not stop the rest of the batch.
`--all` excludes positional inputs and state overrides; `--workers` applies only
to batches. Exit 0 means complete, exit 1 means validation/scientific failure or
a partial batch, and argparse syntax errors exit 2. Unresolved spin is a successful
embedding with a warning/NULL state, rather than a failed geometry.

## Inspect and export

```bash
python -m pfas molecules list
python -m pfas molecules show 500
python -m pfas candidates show 500 501
python -m pfas geometries list 500
python -m pfas geometries get 500 --method rdkit
python -m pfas geometries get --geometry-id GEOMETRY_ID
python -m pfas geometries export GEOMETRY_ID > geometry.xyz
```

`molecules` reuses the candidate-query interface. Its v4 inventory includes
molecular defaults, related geometries and any historical/scientific jobs.
Candidate-based `get --method rdkit|xtb` selects the most recently inserted
**isolated** matching geometry by SQLite rowid; use `--geometry-id` for exact
selection, including complexes. This is an explicit selection policy, not an
arbitrary conformer. Unidentified legacy evidence is available through `show` and
raw `export` rather than claiming a resolved molecular identity.

Molecular JSON contains `smiles`, complete `xyz`, `charge`, `multiplicity`,
`molecule_id`, `geometry_id`, `created_by`, parent ID, and candidate ID when
applicable. Complex JSON also contains secondary identity/SMILES, fragment
boundary, component states and secondary parent where applicable.

## xTB pre-optimization

```bash
python -m pfas rdkit 'CCO' | python -m pfas xtb --optimize --cpus 4
python -m pfas rdkit 500 | python -m pfas xtb --optimize --cpus 4
python -m pfas geometries get 500 --method rdkit | python -m pfas xtb --optimize
python -m pfas geometries get 500 --method xtb

python -m pfas rdkit 'CCO' | python -m pfas xtb --optimize \
    --executable /absolute/path/to/xtb --cpus 2
python -m pfas rdkit 'CCO' | python -m pfas xtb --optimize \
    --runtime apptainer --image /absolute/path/to/xtb.sif --cpus 2
```

Options also include `--container-executable`, `--timeout SECONDS` (3600 default)
and `--force`. Existing `XTBCommandBuilder` and `engine_cli` functions construct
native/container commands and probe versions. No scheduler submission occurs.
Existing scientific output-parser modules are reused without starting a server.

Input requires resolved integer charge/multiplicity. Every supplied candidate,
molecule, secondary molecule, boundary and geometry ID must agree with the
SMILES/component composition and exact XYZ. Raw unregistered input is registered
as a manual geometry. A supplied existing geometry ID is retained as the parent.
Finite XYZ and electron-count/spin compatibility are checked before execution.

Each run uses a unique persistent `runs/xtb-*` directory and stages `geometry.xyz`.
The existing parser must confirm finite energy, electronic and geometry
convergence, normal termination, and matching ordered elements; exit status must
be zero. Accepted output becomes a **new** geometry with the input as parent,
method/version/effective settings and `converged: true`. Complex secondary
identity/boundary/component states remain intact, and the fragment-overlap check
runs again. Initial coordinates are never overwritten.

Exact stdout/stderr and native files remain in the working directory referenced
by preparation parameters. Failed runs return useful errors and that directory,
without creating a job or a reusable output geometry. The output energy is used
only as an acceptance check; it is not published as a scientific energy record.
Do not use routine pre-optimization logs as tracked scientific comparisons. A
consequential energy calculation needs the full `jobs` record, input geometry/hash,
actual command/environment, git/user/time provenance, energy units and convergence.
A scientific energy/interaction CLI and derived-energy references are deferred;
no interaction energies are inferred from this preparation path.

Cache identity includes input parent ID/hash, state, method, CPUs, observed version,
software/image identity and an explicit protocol version. Git commit/status are
provenance and do not enter the cache key. Unknown xTB versions disable
reuse. External native libraries and arbitrary xTB parameter-directory contents
are not completely fingerprinted; use `--force` after changing them. Actual
native/Apptainer scientific execution still needs a suitable installed engine.

## Combine and extract two components

First generate/retrieve isolated host and guest IDs. Neutral TFA is already a
reference molecule with SMILES `O=C(O)C(F)(F)F`:

```bash
python -m pfas rdkit 'O=C(O)C(F)(F)F'
python -m pfas combine --host HOST_GEOMETRY_ID --guest GUEST_GEOMETRY_ID --gap 2.5
python -m pfas combine --host HOST_GEOMETRY_ID --guest GUEST_GEOMETRY_ID |
    python -m pfas xtb --optimize --cpus 4
python -m pfas geometries split COMPLEX_GEOMETRY_ID
```

The shared exterior-placement helper is extracted from `place_molecular_pair()`
into `qespresso_pipeline/molecular_placement.py`. The QE module continues to expose
and use it. The new path imports no Open Babel, QE preparation or pymatgen.
It keeps host positions, aligns guest/host x-y centers, then translates the guest
so its minimum z is the host maximum z plus the requested gap. It preserves host
atoms followed by guest atoms and records both parent IDs, placement method and
gap. The existing `interaction.validate_fragment_spacing()` rejects severe overlap
below 0.5 Å. This safeguard is not docking or evidence of a chemically optimal pose.

Exactly two isolated input molecules are supported; combining an existing complex
is rejected. The zero-based `fragment_boundary` is the host atom count. Default
charge is the sum of resolved component charges; default multiplicity is 1 only
when both component states are singlets. Otherwise it remains unresolved.
`--charge`/`--multiplicity` allow an explicit total-state override, stored only on
this preparation; multiplicities are never added. `--force` creates a distinct
record even with identical coordinates. Extracted fragments preserve component
order/state and reference the complex parent, without scientific jobs. Geometry-only
extraction uses the existing ordered `interaction.fragment()` helper; the full
`split_complex()` helper additionally requires resolved, charge-conserving states
for all three scientific legs. A total-state override does not assign extra charge
to either component. Extracted component states remain the input preparation
assumptions; a scientific energy comparison must specify its fragment states.

Element order/composition checks cannot prove identical atom mapping between
same-element atoms, bonding, stereochemistry, or the electronic ground state of
arbitrary supplied coordinates. These limits apply to manual input and complexes.

## Python interfaces and retained history

```python
from pathlib import Path
from pfas.core import complexes, embedding, optimization, rdkit_geometry, scientific

molecular = rdkit_geometry.smiles_to_geometry(smiles="CCO", seed=42)
record = embedding.generate(workspace=Path("/persistent/pfas"), value="500", seed=42)
summary = embedding.generate_batch(
    workspace=Path("/persistent/pfas"), workers=2, candidate_ids=["500", "501"],
)
record = scientific.get_geometry(workspace=Path("/persistent/pfas"), candidate_id="500")
optimized = optimization.optimize(workspace=Path("/persistent/pfas"), data=record, cpus=2)
xyz = complexes.combine(host_xyz=host_xyz, guest_xyz=guest_xyz, gap=2.5)
```

The small functions are independently usable; `smiles_to_geometry(*, smiles: str,
seed: int = 42) -> MolecularData` and `combine(*, host_xyz: str, guest_xyz: str,
gap: float = 2.5) -> str` need no database. Other public functions take keyword-only
settings, and parsers live in `pfas/app`. Core functions never parse arguments.

Original dataset SHA-256 is
`94808373ee5c285851157591f5f9700d9c68107557ab17676bdf0b9f2087f1b1`, source revision
`db84bb75c63ede7f95fbafe18c321051ad18bfce`. Candidate 500 is PubChem CID 5361 and
molecule 502; candidate 501 is CID 3018074 and molecule 503 in the shipped seed.
Reference `tfa` (CID 8442) is independent of cluster IDs. Source strings/features,
including clustering Charge, remain intact.

`catalog legacy-report PATH` remains read-only. Earlier inspection found 5,658
operational tasks and 19,674 artifact references; none was altered or automatically
imported. Historical scientific records remain queryable and are not interpreted
as missing results. No legacy table or artifact was deleted. Other engines,
scientific energy/derived interaction workflows and dashboard redesign remain
outside this implementation. See [validation and example records](scientific-validation.md).

### Source provenance and geometry browsing

Generation (`rdkit`, `combine`, `geometries split`) and xTB calculations inspect
`git rev-parse HEAD` and `git status --porcelain` before execution. A dirty tree
requires `--force`, which enables nonpersistent development mode with a warning
on stderr. Development execution never writes database records or reuses computed
results. `--no-save` enables the same mode on a clean checkout; dirty checkouts
still require `--force`. On clean checkouts, `--force` alone bypasses the cache and
persists new results with full Git commit/status provenance. Git inspection failure refuses execution. These commands never
commit or stash changes. Queries and exports do not require a clean checkout.

RDKit reuse depends on scientific input, RDKit version, effective parameters and
an explicit generation protocol version, not the Git commit. Compatible historical
records remain available without migration or regeneration. Historical dirty results
are excluded from automatic cache reuse. Development results are molecular JSON
without identifiers for unsaved entities. xTB uses temporary working directories
and cleans them up on success or failure; no input identity or geometry is registered.
RDKit batch development runs return unsaved molecular JSON in the summary’s
`geometries` list, with zero cache hits.

`geometries list CANDIDATE_ID` shows identities, program/version, lineage, state
and creation time. Add `--verbose` for complete stored provenance and `--xyz` for
coordinates (the flags are independent). `geometries get` returns complete
molecular JSON for engine pipes; `geometries export ID` emits raw XYZ.


## Independent process concurrency

Catalog connections use a 30-second SQLite busy timeout. Writable connections
ensure WAL journal mode; read-only commands do not change journal configuration.
SQLite still permits only one writer at a time: `BEGIN IMMEDIATE` serializes the
read/check/insert portion of persistence, with related records committed or
rolled back together. RDKit embeddings, conformer generation and xTB engine
execution happen outside these write transactions. A competing writer can time
out and fail explicitly; SQLite is not an unbounded job queue.

Persistence rechecks embedding, conformer ensemble and xTB caches after obtaining
the write lock, so overlapping normal requests reuse the committed result even
when both processes computed it. Explicit `--force` reruns remain separate
observations with their own provenance. Geometry identity alone is deliberately
not unique: equal coordinates can have distinct methods or provenance. Existing
calculation specification uniqueness and atomic related-result transactions
remain in effect. Duplicate calculation *execution* is possible; this does not
introduce a scheduler or a claim/lease service.

Use a local filesystem supporting SQLite WAL shared memory and locking. Do not
run concurrent catalog writers on network filesystems without verified SQLite
locking support. Initialize and migrate a workspace before launching a batch;
initialization and schema migration are administrative operations, not batch jobs.
See [container batch execution](../containers/README.md#external-batch-execution)
for GNU Parallel command generation and log capture.
