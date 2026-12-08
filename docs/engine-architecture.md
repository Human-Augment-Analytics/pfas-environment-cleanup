# Computational engine boundaries

## Existing lifecycle and migration plan

The Environment and workflow catalogs read operator-verified runtime TOML.
A molecular preview validates XYZ and charge/spin, renders an input and
command, and binds their hashes to a review token. Queue admission repeats
the review and archives the inputs. Local execution uses a timed and
cancelable process monitor. Slurm archives a direct batch script and commits
submission intent before invoking sbatch. Polling recovers uncertain
submissions, collects accounting data, and hands native logs and coordinates
to the scientific result reader. Dependent legs consume accepted results.
QE has its own reviewed deck and pseudopotential path, including scratch,
continuations, RAM batches, and allocation-specific MPI behavior.

1. Introduce immutable resolved scientific input, native command and file specs.
   Move xTB through preview, runtime resolution, local execution, direct
   Slurm rendering, and adapter-selected result parsing.
2. Move the remaining molecular adapters onto the same contracts, preserving
   operation gates and protocol settings. Treat CP2K and CENSO data as
   declarations resolved by the runtime. Archive the PySCF driver.
3. Extract reusable process and Slurm execution primitives from the queue.
   Preserve submission intent, cancellation, grouped allocations, and
   accounting. Keep QE deck generation and continuation validation in their
   existing workflow and reuse generic execution primitives.
4. Record reproducibility metadata and test the boundary without chemistry
   executables or a live Slurm cluster.

Dependencies flow from jobs to chemistry adapters, runtimes and execution.
Chemistry adapters consume resolved geometry and produce native command data.
Runtimes resolve logical executable and file references. Execution consumes
commands, working directories and resource settings. The queue keeps review,
persistence, dependencies, and the distinction between execution outcome and
scientific acceptance. Existing task records and Environment response fields
remain readable.

## Library evaluation

- PSI/J covers local and Slurm jobs. Its batch launcher deployment and polling
  would overlap with direct scripts, persistent submission reconciliation,
  and allocation accounting. Keep the existing execution primitives.
  [PSI/J architecture](https://psi-j-python.readthedocs.io/en/latest/development/programming.html)
- ASE is already used by periodic preparation. Retain that integration. The
  small molecular decks are auditable in native form, and ASE's CP2K calculator
  uses a live shell process that is a poor fit for this batch workflow.
  [ASE CP2K calculator](https://ase.gitlab.io/ase/ase/calculators/cp2k.html)
- cclib could add richer ORCA and xTB properties. The current acceptance
  checks also depend on engine-specific termination, optimization and ensemble
  artifacts. Preserve those checks without adding a parser dependency.
  [cclib parser history](https://cclib.github.io/changelog.html)
- QCSchema and QCElemental are useful interchange formats for molecular
  geometries and atomic results. Existing XYZ geometry is immutable and
  preserves the native input representation. Keep QCSchema as an optional
  future interchange boundary.
  [QCElemental models](https://molssi.github.io/QCElemental/dev/models.html)
- AiiDA's split between input staging, execution and parsing is a useful
  pattern. Reuse the project queue and artifact store.
  [AiiDA CalcJob](https://aiida-core-tmp.readthedocs.io/en/latest/reference/apidoc/aiida.engine.processes.calcjobs.html)

## Implementation

- `dashboard/core/chemistry/engine_adapters` contains the molecular adapter
  registry and the periodic QE adapter. Molecular adapters accept an immutable
  `Calculation` with ordered XYZ frames, charge, spin multiplicity and CPU
  budget. The periodic adapter accepts the reviewed native deck and declares
  its UPF dependencies. Candidate storage, starting poses and continuation
  geometry selection stay outside both paths.
- `dashboard/core/runtimes/configured.py` resolves the target's molecular
  executable, module stack and staged support files. A TOML entry with an
  `image` resolves through `runtimes/apptainer.py`; it binds the invocation
  directory at `/work`, passes explicit thread settings and verifies the
  reviewed SIF digest before execution. Image provisioning is external.
- `dashboard/core/backends` owns runnable command data, local process
  observation, and Slurm rendering and CLI submission. Dashboard scheduling
  owns persistent intent, grouped RAM attempts, retries, cancellation state,
  and linking scheduler observations to task records. Native MPI steps use
  `srun`; the QE image keeps its single-node Open MPI launcher inside
  Apptainer. ORCA and CP2K retain their verified single-CPU molecular presets.
- Engine parsers validate native output independently of process status.
  The job result reader combines those observations and retains finite
  unconverged energies as evidence. Dependent calculations still require
  accepted results and compatible ordered coordinates.

## Availability and replay

The Environment catalog combines implemented operations, target availability
and operator-recorded smoke coverage. Native runtime resolution checks files
and executable permission. Image resolution checks the launcher and image
identity. `engines.probe_commands` returns separately runnable executable
and version checks for explicit execution in the target environment. ORCA
reports its version in the native calculation banner. A version probe or
executable check does not establish scientific convergence.
[ORCA installation test](https://www.faccts.de/docs/orca/6.1/tutorials/first_steps/install.html)

Queued calculation directories contain `calculation.json`,
`replay.sh`, and an input checksum file beside the native decks and staged
dependencies. The manifest records exact arguments, resource requests and
preparation checkout identity. The Slurm submission archives its exact script.
Exit state and observed resources remain attributed to the attempt in the
dashboard, with native output and scheduler logs retained in the artifact
store. Run `bash replay.sh` with the recorded software installation or
image. Native software, its module stack and licensed dependencies remain
external. A native QE replay whose command starts with `srun` needs a Slurm
allocation. Replay runs the scientific command with the recorded thread
settings. The dashboard supplies cancellation, accounting, and workstation
QE memory supervision when it runs the job.

New PySCF jobs archive the exact driver source and verify its hash with the
other inputs. They require the pinned PySCF installation. Historical records
retain their originally captured command, including older PySCF module
entry points.

The archived recipe reproduces the inputs and launch. The current CREST
preset keeps the engine's default random-number behavior and does not claim
bitwise repeatability for a stochastic search.

## Standalone xTB command boundary

`engines.xtb.XTBAdapter` now constructs native GFN2 argv and thread environment
requirements from keyword-only ordinary Python values. It performs no I/O and
knows no execution environment. `engines.app` prints those commands with
`shlex.join`; call sites compose them with independent `engine_cli` constructors.
See the README's standalone xTB examples and public signatures.

The dashboard xTB adapter consumes those values and translates them into its
existing `CommandSpec`, `EnvironmentVariable`, and `EngineJobSpec`. This bridge
provides reviewed artifact/protocol packaging, runtime configuration, and native
output acceptance; it is not a second command generator. It remains until those
consumers can accept ordinary values while preserving the reviewed lifecycle.
Geometry/spin validation, availability and smoke gates, configured executable
paths, isolated containers with image guards, monitoring and direct Slurm scripts
remain in their existing modules. Quick-protocol labels are preserved verbatim;
this extraction does not add solvent flags or reinterpret existing provenance.
Only xTB native command generation has moved. Other engines and their supporting
file requirements remain in the dashboard for a later, separately tested slice.
