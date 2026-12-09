# Running project coding preferences

Updated 2026-12-08 during scientific CLI failure handling:

- Check executable availability in the selected runtime using the existing builder
  probes before executing scientific calculations. Stop on nonzero process status
  before scientific output validation, preserve process diagnostics, and return a
  nonzero CLI exit status for failures.

Updated 2026-11-20 during output-driven continuation work:

- Treat coordinate continuation and electronic checkpoint restart as separate
  operations. Automatic continuations use complete coordinates, fresh electronic
  initialization and new empty output directories; checkpoint file presence is
  not proof of a usable restart.
- Keep output inspection, next-input preparation and queue submission separate so
  pipeline changes and new job types can reuse the existing queue.
- Make automatic continuation opt-in, bounded and duplicate-safe; require review
  for ambiguous output or changed pipeline/input/runtime identities.
- Reuse one-shot chain recovery for periodic dispatcher health checks; do not add
  another resident dispatcher or parallel scheduling framework.

Updated 2026-10-23. These preferences supplement the project's AGENTS.md and
were confirmed during the PACE dashboard refactor.

- Use module namespaces for constants, in Python and TypeScript. Avoid long
  `from ... import CONSTANT_A, CONSTANT_B, ...` lists.
- Organize dashboard code under singular `app`, `core`, and `test` directories.
  Group core modules by responsibility: chemistry, jobs, runtimes, and Slurm.
- Make job kinds visible as separate named modules in the file tree. Keep
  non-Python frontend source and tooling outside Python `app` and `core`;
  the proposed frontend location is `dashboard/web`.
- Write architecture walkthroughs from the inside out: explain each module's
  core work before the dependencies, wrappers, and interfaces supporting it.
- Build every command-line parser in `app.get_parser()`; app entry points pass
  parsed options as keyword arguments to keyword-only `core.main(*, ...)`.
  Keep argument parsing and `sys.argv` out of core.
- Keep module imports free of workflow execution and environment-dependent
  initialization. In particular, importing diagram code must not generate files.
- Keep the dashboard a thin wrapper around the existing chemistry pipeline.
  Reuse preparation/input-generation functions. Prefer ordinary Slurm scripts
  launching Apptainer and pw.x directly to a compute-side Python worker or a
  second pipeline framework.
- Preserve behavior incrementally, add comprehensive type hints, and explain
  why remaining wrappers are necessary. Treat compatibility code as temporary
  and state its removal condition.
- Maintain this running preferences file as more preferences are learned and
  periodically remind the user that it is being updated.
- Show the full dashboard task ID in task history so users can copy it and
  locate the corresponding run folder.
- Expose QE geometry optimization progress, total-force history, run statistics,
  and a previewed option to continue from a previous run's atomic positions.

- Keep functions around 20 lines or fewer and explain logical blocks every
  5–10 lines. Split orchestration, I/O, validation, and result handling into
  focused helpers. Document a concrete reason in the docstring only for a
  genuine exception that cannot be sensibly split.

Updated 2026-11-14 during compute chaining work:

- Complete and record a repository-specific architecture assessment before
  implementing a substantial scheduling change. Clearly separate existing
  capabilities, missing pieces, and cluster policy assumptions.
- Adapt existing task persistence, queue controls and Slurm submission paths;
  avoid a parallel queue, new database, resident dispatcher or workflow engine.
- Keep Slurm chaining recoverable without the dashboard server. Persist external
  submission intent first, reconcile uncertain outcomes, and serialize queue
  mutations across processes before selecting or submitting work.
- Keep compute failures separate from orchestration failures. Continue a chain
  after terminal compute outcomes, but never automatically retry ambiguous
  submissions or failed calculations.

- For RAM estimation, offer isolated candidate and TFA complex checks together,
  run sequentially in one Slurm allocation. Preserve individual inputs, outcomes
  and RAM results. Show shared allocations with their individual checks nested
  underneath, rather than presenting every check as a separate node request.

Updated 2026-12-01 during the molecular pilot:

- Gate new engine runtimes on completed smoke evidence for each execution target.
  Reuse the dashboard preview and queue for bounded molecular calculations and
  preserve process or scheduler outcomes independently of scientific acceptance.
- Keep literature reference values and engine-produced results attributable to
  their source, protocol and input geometry. Record the scope of resource
  measurements, especially when comparing workstation and scheduler runs.

- For method comparisons, preserve the individual fragment legs and document
  frozen interaction energies separately from relaxed electronic energies and
  experimental binding free energies. Continue independent local work while
  submitted cluster jobs run.

Updated 2026-12-01 during the workflow release:

- Publish a reviewed workflow and all of its ordinary task records together
  under the existing queue lock. Use the reviewed submission ID to make
  retries of the submission itself idempotent.
- Keep resource reservations and observations separately attributable. Require
  three comparable completed attempts before presenting a provisional estimate,
  and retain the original accounting scope for each resource metric.
- Reuse accepted legs and final geometries in dependent calculations. Capture
  a fresh review for new inputs and preserve the identities of screened poses
  when sending a subset to a second method.

Updated 2026-12-01 during the dashboard redesign:

- Keep aggregate dashboard reads available for compatibility. Load new views
  from route-specific projections and defer geometry, logs, and reviewed inputs.
- Use the same ordered Cartesian placement for QE and molecular starting
  poses. Keep the molecular path independent of QE conversion and execution.
- Preserve filtered-out candidate selections and require explicit confirmation
  of the eligible candidate set before publishing a reviewed workflow group.

Updated during the frontend modernization:

- Add generated OpenAPI types with the corresponding Query migration.
- Keep AG Grid lazy, use semantic theme tokens and feature CSS Modules, and
  keep light mode as the default with System and Dark available.
- Use native controls or individual accessible primitives. Make unavailable
  choices visible and link backend-supplied explanations to Environment.
- Document architecture conventions and record handwritten size, build size,
  performance, and desktop and narrow visual verification.

Updated 2026-12-08 during the engine adapter refactor:

- Keep native scientific inputs and output interpretation in per-engine
  adapters. Resolve host executables, images, and staged dependencies in
  runtimes. Keep process and scheduler primitives independent of chemistry.
- Test an end-to-end native CLI slice before migrating the other adapters.
  Exercise local and Slurm launch paths with lightweight executables.
- Archive an inspectable, hashed calculation recipe and a standalone
  PySCF driver. Keep executable probes, installed version evidence, and
  scientific smoke evidence distinct.

Updated 2026-12-08 during the minimal CLI implementation:

- Prefer a standalone, standard-library CLI that prints inspectable commands or
  Slurm scripts from explicit flags and native argument vectors. Keep setup
  separate, leave execution to the shell, and avoid engine catalogs, implicit MPI
  choices, runtime configuration, and dashboard orchestration dependencies.

- CLI help must teach usage: show examples, explain flags and defaults, use a
  meaningful program name, show top-level help on bare invocation, and show
  subcommand-specific guidance for missing required command input.

Updated 2026-12-08 during composable standalone CLI refactoring:

- Represent commands as argument vectors. Compose pure, keyword-only functions
  for Apptainer exec/build/pull and generic sbatch --wrap construction.
- Keep the standalone CLI standard-library-only with two small implementation
  files. Avoid runtime abstractions, registries, configuration objects, and
  redundant compatibility interfaces.
- Serialize with shlex.join and parse stdin with shlex.split. Accept explicit
  arguments or stdin, reject both, and treat stdin as an argument vector rather
  than a shell program. Require an explicit container working directory.
- Separate construction from discovery, filesystem operations, execution,
  scientific engines, and dashboard scheduling.
- Keep entry points together at the bottom, dispatch with argparse function
  defaults, and match parser destinations to constructor keyword parameters.

Updated 2026-12-08 during standalone xTB extraction:

- Keep native scientific command construction in a standalone `engines` package.
  Use stateless classes with static/class methods for parallel engine families,
  ordinary typed argv/environment values, and keyword-only parameters.
- Keep `engines` and `engine_cli` independent in both directions; compose them at
  call sites. Keep serialization, argparse, and I/O outside scientific adapters.
- Start with one complete engine before adding shared interfaces or migrating
  others. Avoid parent classes, factories, protocols, and speculative layers.
- Retain dashboard bridges only for concrete reviewed-input, runtime, provenance,
  parsing, monitoring, and scheduling capabilities. Preserve direct Slurm scripts
  and runtime guards during incremental native command extraction.

Updated 2026-12-08 during standalone engine builder implementation:

- Use frozen, keyword-only dataclasses holding calculation options directly for
  native command builders. Keep all seven in one cohesive implementation module;
  avoid separate settings classes, registries, inheritance and engine CLIs.
- The Apptainer consumer owns its structural protocol. Compose native commands,
  container commands and Slurm commands explicitly; staging and bounded probes
  are separate operations. Construction must not execute or prepare anything.
- Stage supplied native inputs only into empty workdirs, never overwrite results,
  and use staged basenames or /work references. Preserve scientific deck settings.
- Store standalone definitions alongside ignored generated SIF images. Pin known
  scientific versions, cite installation sources, and mark unbuilt definitions
  unverified. Keep licensed ORCA installations private under .container-build/.
- Retain the existing pure xTB adapter for dashboard compatibility until reviewed
  lifecycle consumers can accept builders. Do not broaden this work into a
  dashboard, scheduler, database or scientific input-generation migration.
- These task-specific choices supersede the earlier static-adapter-only and
  no-protocol guidance for this standalone architecture.

Updated 2026-12-08 during native/module/Slurm standalone composition:

- Centralize ordered composition in `engine_cli.build_command`: native workdir and
  environment or Apptainer, optional srun, modules in one initialized shell, then
  sbatch. Keep low-level constructors independently useful and free of execution.
- Use frozen keyword-only ApptainerArgs, ModuleArgs, SrunArgs and SbatchArgs;
  native is the default. Allocation and step resources are distinct, with omitted
  step resources inheriting Slurm defaults. Never infer MPI strategy from an engine.
- Prefer `sbatch_command` and `EngineCommandBuilder`; retain old names as aliases
  for current CLI and Python consumers. Keep generalized probes bounded, explicit,
  and allocation-free; login-node absence does not establish compute-node absence.
- Scientific executable overrides belong on each builder; image and runtime
  overrides belong on ApptainerArgs. CENSO's explicit dependency overrides must
  match supplied config paths at preparation; do not silently rewrite configs.
- Keep PACE's declarative reference at `containers/pace.toml`, read with tomllib,
  and distinguish inventory confirmation from verified paths/scientific smoke.
- Demonstrate JSON metadata alongside outputs without a provenance framework.
  Observe the actual execution environment; keep requested configuration and
  submission-side plans separate from compute-node facts. Hash actual SIF bytes.
- Keep the default notebook executable without engines, SIFs, modules or Slurm.
  External probes and execution are opt-in; persistent shared workdirs are required
  for real submissions. Stop before dashboard integration.


Updated 2026-12-08 during CLI-first application integration:

- Applications consume all seven standalone native command builders without
  restaging already archived inputs. Preserve calculation-relative filenames,
  scientific decks, restricted presets, dependency configuration and acceptance.
- Keep one backend queue owner per artifact directory, claimed before recovery.
  CLI mutations go through the existing HTTP API. Preserve the explicitly limited
  one-shot Slurm dispatcher under its existing cross-process mutation locks;
  it must not start workers or recover local processes.
- Keep Action as the shared request schema. A scientific CLI submission requires
  its exact review token. Retrying creates a fresh review, never an implicit run;
  replay inspection never executes. Store original requests for reliable retries.
- Backend-only startup must not invoke Node/npm. Make frontend builds explicit.
- Distinguish configured software, submission-host observations and scientific
  execution observations. Use a small hashed shell observer after software setup;
  compute jobs do not need dashboard Python or SQLite. Unknown facts stay unknown.
- Reuse standalone module/native/Apptainer/srun constructors beneath existing
  image guards, workstation isolation and rich Slurm scripts. Preserve verified
  MPI launchers and do not purge established host modules during migration.
- Prefer high-level cleanenv and one-node defaults while preserving low-level
  inherited-environment/scheduler-default compatibility. Supporting a resource
  flag does not validate multi-node scientific operation.
- Keep example notebook science construction-only; temporary inputs must never
  be submitted asynchronously. Reject CREST dependency probe overrides that do
  not select its actual dependency; CENSO's supplied config remains authoritative.
- These integration instructions supersede the earlier task-specific instruction
  to stop before dashboard integration. Persisted existing-allocation execution
  still needs a reviewed resource model; command composition alone is insufficient.

Updated 2026-12-08 during scientific catalog integration:

- Keep scientific identities, coordinate evidence and candidate queries independent
  of the dashboard, HTTP services and managed execution. Use explicit SQLite and
  transactions; the job manager retains execution lifecycle ownership.
- Preserve raw cluster descriptors as source evidence; never infer representative
  charge or spin from cluster-average features. References are molecular identities,
  not synthetic clustering candidates.
- Keep exact ordered geometry bytes separate from electronic state and preserve
  ensemble order. System labels and matching element lists do not prove chemistry.
- Scientific workspace paths must relocate together. Archive immutable bytes by
  content hash and keep execution/staging out of the artifact tree.
- Initialize persistent workspaces explicitly. A shipped read-only complete seed
  preserves fresh-checkout candidate browsing without runtime CSV reads; explicit
  workspace configuration must fail visibly rather than fall back silently.
- Advance through tested vertical slices. Mark schema-only entities and deferred
  integrations explicitly; never report absent scientific history as a negative
  scientific finding or command construction as scientific runtime validation.

Updated 2026-12-08 during RDKit and scientific database simplification (including addendum):

- Center scientific data on molecules, immutable inline XYZ geometries, and jobs in
  the existing catalog. Preserve original cluster IDs, source rows and historical
  evidence through explicit backed-up migrations; never alter the task database.
- Routine RDKit embedding, xTB pre-optimization, combination and extraction create
  geometry records with basic settings/version/source identity and parent lineage.
  They do not create comprehensive jobs or persistent failed preparation records.
  Reserve jobs for consequential scientific properties/comparisons and retain
  specific source calculation references when derived energies are implemented.
- Support isolated molecules or exactly two components using secondary molecule,
  zero-based fragment boundary and two parent IDs; do not add a component registry.
  Never deduplicate identical XYZ in a way that discards distinct provenance.
- Reuse exterior placement: align x-y centers and separate z extents by 2.5 Å by
  default, then apply the existing severe-overlap safeguard. Preserve atom order.
- Derive formal charge from SMILES, sum component charges, and use singlet only
  when appropriate. Leave radicals/ambiguous spin unresolved. Overrides affect
  geometry parameters/calculation arguments and never molecular defaults.
- Batch workers embed with one RDKit thread; the parent alone writes SQLite and
  commits results incrementally. Repeating requests reuses compatible geometry
  records; failures remain useful diagnostics and structured batch-summary entries.
- Scientific pipes carry validated molecular JSON. Check identities/exact XYZ,
  preserve complex boundaries and lineage, and require parsed xTB convergence.
- The full 1,000-candidate run remains user-launched after implementation review.
  Other engines, docking, scientific energy workflows and dashboard redesign need
  separate requests.
- RDKit batch progress belongs on stderr as a compact, throttled indicator; stdout
  contains one final JSON summary. Keep failure details in that summary.
- Preserve compatible successful embeddings across retry/reporting source changes.
  Record the actual successful method/settings separately from the original request;
  use bounded deterministic retries and validate optional Open Babel identities.

- Catalog geometry provenance uses full Git SHA and dirty status, never new per-file
  source hash dictionaries. Scientific writes require a clean checkout or explicit
  `--force`; dirty forced execution is nonpersistent. `--no-save` enables this mode
  on clean checkouts too. Development execution must bypass caches and all database
  writes, return molecular JSON without unsaved IDs, and clean up temporary native
  engine directories. Resolve `scientific.execution_policy` before any registration
  in future calculation commands; share CLI execution options. Clean `--force`
  bypasses caches and persists. Historical dirty results are excluded from reuse.
  Cache identity uses scientific input, software version, effective settings and
  protocol version, independently of Git commits. Bump the protocol version when
  scientific generation behavior changes. Preserve historical SQLite evidence.
- Geometry listings are concise by default; `--verbose` includes provenance and
  `--xyz` includes coordinates. `get` remains complete molecular JSON for pipes.

Updated 2026-12-08 during the Apptainer staging fix:

- Stage container build inputs outside temporary mount paths (use `/opt` for
  copied installer scripts). Keep WSL build workarounds documented locally; do
  not change host configuration or launch sudo builds without explicit direction.

Updated 2026-12-08 during runtime configuration simplification:

- Resolve default scientific Apptainer images from repository `containers/` using
  the command builder's filenames; keep explicit image overrides caller-relative.
  Missing-engine errors should show manual build commands, the WSL sudo fallback,
  and container preparation instructions. Never provision software automatically.

Updated 2026-12-08 during explicit container management:

- Discover standalone containers from existing `.def` filenames, excluding legacy
  `chemistry.def`. Keep container inventory/builds explicit CLI operations; never
  rebuild automatically from scientific calculations. Hash only referenced local
  build inputs and check image hashes in management commands. Treat images lacking
  valid build metadata as unverified and require explicit rebuilding authorization.
- Protect each build with a per-image lock and stage output before replacing the
  existing image. Keep generated metadata, locks and images ignored by Git.

Updated 2026-12-08 during molecular-methodology integration:

- Keep docking, conformer generation, protonation and chemical pose validation
  independently callable, with pure science separated from catalog/execution code.
  Preserve host-first atom order and verify SMILES/XYZ correspondence by graph
  mapping; composition counts alone are insufficient. Persist each pose/conformer
  separately with effective scientific parameters and component lineage.
- Protonation creates derived species; never rewrite candidate SMILES. The imported
  conservative rules support approximate pH 7 only. Enforce the species check before
  expensive work only for explicitly requested aqueous pH calculations.
- Separate numerical convergence from chemical pose validity. Preserve rejected
  artifacts without assigning reacted products the original species identity.
  Rank only valid, comparable poses and distinguish relative electronic energies,
  frozen interaction energies, relaxed adsorption energies and binding free energies.
- Extend existing native builders/adapters for solvation and preserve gas defaults.
  Record adapted upstream commit/files and methodology changes; do not import CSV
  persistence, orchestration, subprocess wrappers or container/MPI changes.

Updated 2026-12-08 during Bash completion integration:

- Keep `pf_cli` standalone and retain argparse. Use argcomplete for shell
  completion, with read-only catalog queries and filename-only container discovery.
  Missing workspaces must yield no dynamic matches without initialization. Prefer
  activated uv environments and minimal Bash registration over custom wrappers.


Updated 2026-12-08 during composable batch command generation:

- Generate one shell-escaped existing PFAS invocation per selected operation,
  using the active Python interpreter and an absolute launcher path. Keep stdout
  for commands and plans on stderr; generation must not build, authenticate or
  mutate a catalog. Resolve batch selections before emitting commands.
- Delegate external concurrency and captured output to GNU Parallel. Preserve
  internal container workers and RDKit parallelism. Use noninteractive sudo for
  builds, with explicit authentication before launching a batch.
- Test catalog concurrency with independent processes. Serialize persistence
  cache rechecks with writes and preserve intentional forced observations; keep
  engine execution outside database write transactions.
