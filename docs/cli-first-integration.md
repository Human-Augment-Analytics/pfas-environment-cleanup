# CLI-first scientific application: first integration pass

The application now consumes the standalone engine builders and command
constructors. The existing Manager owns the scientific/job lifecycle. Both the
HTTP server and Python callers use that backend; the terminal client talks to
one active server. React is optional. No package rename, second queue, daemon,
broker, database migration, or compute-side dashboard installation was added.

## Architecture assessment and dependency direction

The traced paths and retained responsibilities are:

| Phase | Authoritative implementation and guarantee |
| --- | --- |
| Molecular preparation | `chemistry/engine_adapters`: validate ordered XYZ, charge/spin and supported operations; generate scientific decks and the PySCF driver. |
| Native argv and thread environment | All seven builders in `engines/core/command_builders.py`; adapters consume commands without invoking the builders' staging methods. |
| QE preparation | Existing pipeline functions and reviewed deck/pseudopotential archive, including RAM-only copies and coordinate continuations. |
| Runtime resolution | `runtimes/configured.py`: explicit executable, modules, image and dependency configuration; no fallback. |
| Preview | Manager recomputes inputs, runtime identity, resources and command; issues a process-local review token. |
| Admission | Under the existing mutation lock: check review, deduplicate active requests, stage immutable inputs, write checksums/recipe, publish persistent record. |
| Local execution | Existing cancelable, timed process monitor and CPU/memory budgets; workstation QE container supervision remains intact. |
| Slurm execution | Existing direct scripts with grouped attempts, checksum checks and atomic start/exit markers. Persistent intent precedes sbatch; reconcile uncertain submissions by unique name. |
| Recovery/cancellation | Existing queue, Slurm accounting, one-shot chain recovery, retry and stop logic. Compute jobs never open SQLite. |
| Scientific acceptance | Existing native output readers, convergence checks, geometry checks and workflow acceptance, independent of scheduler status. |

Dependency direction:

```text
React / terminal client -> HTTP adapter -> Manager and jobs operations
Python callers -------------------------> Manager and jobs operations
Manager -> scientific preparation/parsing + runtime resolution + execution/persistence
scientific adapters -> engines command builders
runtime composition -> engine_cli constructors
```

The standalone libraries do not import application code or one another.
`dashboard/core` retains its historical name. Its useful boundaries are being
established before considering a rename. `tasks.py` remains large; this pass
extracts request contracts and review/inspection/retry operations, rather than
splitting lifecycle orchestration into forwarding services.

## Public Python interface and package structure

- `engines.core.command_builders`: the seven frozen keyword-only builders;
  `get_command`, `get_environment`, explicit preparation and probe commands.
- `engine_cli`: `build_command`, its four argument dataclasses, independently
  usable native/module/Apptainer/srun/sbatch constructors and bounded probes.
- `engine_cli.metadata`: selected process observations, SHA-256, JSON persistence,
  and a shell-only execution observer.
- `dashboard.core.jobs.tasks.Manager`: existing `queue`, `queue_request`,
  `cancel_task`, `task_data`, `queue_data`, lifecycle and store access.
- `dashboard.core.jobs.requests.Action`: the shared scientific request schema.
- `dashboard.core.jobs.operations`: `preview_job`, `submit_job`,
  `reviewed_request`, `retry_request`, `get_results`, `get_recipe`.
- `dashboard.core.api_client.Client`: ordinary Python HTTP access to the active
  owner, using only the standard library.
- `dashboard/app/cli.py` and `jobs_cli.py`: argparse, terminal I/O and dispatch.
  `app/server.py` retains HTTP status codes and response formatting.
- `web/frontend/src/features/jobs/RecipeDetails.tsx`: lazy recipe/metadata view;
  the existing React/Vite/TanStack stack and generated OpenAPI types remain.

An independently owned Python session can construct `Manager(config, candidates)`,
use `Action.model_validate(payload)`, call `operations.preview_job`, inspect its
result, bind it with `reviewed_request`, and explicitly call `submit_job`.
Call `manager.start()` when local queue execution is desired and always call
`manager.close()` in `finally`. Constructing the Manager performs recovery;
construction claims exclusive ownership **before** recovery touches records.
Do not construct it against a running backend; use `Client` instead.
Direct `Store` reads are lower-level facilities, not a CLI scheduling mode.

## Process ownership and compatibility

`backend.owner.lock` uses a nonblocking process-lifetime flock per artifact
directory. A second owner fails before opening/recovering the database. Use one
Uvicorn worker; reload/worker replacement must close the old owner first.
Closing a Manager is idempotent. Existing SQLite and artifact locations are reused.

The existing one-shot Slurm dispatcher is a deliberate exception: it constructs
`Manager(..., recover=False, owns_queue=False)`, cannot start workers, and keeps
its existing cross-process mutation locking and durable submission protocol.
This preserves offline continuation while the backend is running. It is not a
second resident scheduling loop. Other callers should use normal ownership.
Shared filesystems must support reliable flock, as already required by the
existing cross-process mutation locks; cluster behavior remains unverified here.

Historical scripts, PySCF commands, archived recipes and result formats remain
readable. No queued command is rewritten. Old molecular jobs without a complete
original request cannot be safely reconstructed by `jobs retry`; supply a fresh
request or inspect their archived replay recipe. New jobs retain the original
request so retry preserves scientific settings and creates a fresh review.
Retry never submits. Tokens expire when the backend restarts and are consumed on
admission; re-preview after restart. Legacy HTTP hash-review compatibility remains
in `/api/tasks`; the new `jobs submit` path requires the exact scientific token.

## Terminal workflow without React

Install the existing Python dependencies, activate the project environment, and
start one backend in a terminal:

```bash
python -m dashboard serve --host 127.0.0.1 --port 8000
```

Bare `python -m dashboard` also starts it. Neither command invokes npm. Existing
built assets are served if present. `serve --frontend` explicitly installs/builds
the UI; `serve --dev` starts Vite; `export --output DIRECTORY` retains static export.
`serve --dev` replaces the previously documented root `--dev` spelling.

Use another terminal:

```bash
python -m dashboard environment list
python -m dashboard environment show orca --json
python -m dashboard jobs preview --request request.json --save-review reviewed.json
# Inspect the scientific input, command, resources and reviewed.json before submission.
python -m dashboard jobs submit --request reviewed.json --json
python -m dashboard jobs list --json
python -m dashboard jobs show JOB_ID
python -m dashboard jobs logs JOB_ID
python -m dashboard jobs results JOB_ID --json
python -m dashboard jobs replay JOB_ID --json
python -m dashboard jobs cancel JOB_ID
# This produces a new preview envelope, never an automatic submission:
python -m dashboard jobs retry JOB_ID --json > retry-reviewed.json
python -m dashboard jobs submit --request retry-reviewed.json
```

All job/environment commands require the existing backend. Every leaf command
accepts `--api-url`, `--request-timeout` and `--json`. Lists page by 25 with
`--offset` and can filter `--active`. JSON goes to stdout; diagnostics go to stderr;
failed operations return status 1 and argparse usage errors return status 2.
Detailed human output is indented JSON; human job lists are compact rows.
`--request -` reads stdin. Preview outputs an envelope with `request` and `preview`;
submit accepts that envelope or its bound request. Saving a review never submits.
Replay prints the archived recipe and metadata without executing it.

Example molecular request (replace the candidate ID with an existing catalog ID):

```json
{
  "kind": "chemistry",
  "candidate": "500",
  "target": "local",
  "runtime": "native",
  "processes": 1,
  "memory_gib": 4,
  "chemistry": {
    "engine": "orca",
    "operation": "single_point",
    "xyz": "3\nwater\nO 0 0 0\nH 0.76 0 0.5\nH -0.76 0 0.5\n",
    "charge": 0,
    "multiplicity": 1
  }
}
```

A real request requires an operator-verified installation. For native ORCA:

```toml
[local.orca]
executable = "/absolute/installed/orca"
version = "operator-declared version"
smoke_evidence = "Path/description of completed scientific smoke evidence"
operations = ["single_point"]
```

Set `PFAS_ENGINE_RUNTIMES` to this persistent TOML. Native modules additionally
use `module_init` and `modules`. The existing configured module stack loads
without purging, preserving verified host MPI prerequisites. Scientific presets
remain restricted: ORCA/CP2K molecular jobs still require one CPU.
For Apptainer, add `image` and optionally `launcher`, use the executable's absolute
**container** path, and explicitly request `"runtime": "apptainer"`.
Changing between native and image requires changing the selected configured
installation; this first pass supports one installation per engine and target.
Modules can configure host tools in either environment. There is no fallback.

[`scripts/examples/job-workflow.sh`](../scripts/examples/job-workflow.sh) is a
runnable workflow against an existing backend and supplied request. It previews,
requires the user to type `submit`, saves submission output alongside the review,
and inspects state/logs/results. It does not create a backend or fake inputs.

## Workstation, PACE and allocation boundaries

For independent PACE jobs, configure the existing `[slurm.ENGINE]` installation,
start the backend with `PFAS_EXECUTION=slurm`, and request `"target": "slurm"`.
Use persistent shared artifact/input/image paths visible to compute nodes. Supply
`scheduler` settings such as `walltime_hours`, `partition`, `account`, `qos`, and
`memory_mode: "manual"` in the same existing request schema. Review the direct
script before submitting. `containers/pace.toml` is a reference inventory, not a
verified runtime file; executable/module-init paths and smoke evidence remain
operator responsibilities. A missing login executable is not proof of compute
absence. This pass does not relax existing availability gates or allocate nodes
to populate Environment.

Standalone composition supports every requested native/container/module and
srun/sbatch combination:

```python
argv = build_command(
    argv=builder.get_command(), workdir=persistent_shared_workdir,
    env=builder.get_environment(),
    apptainer=ApptainerArgs(image=image),  # omit for native
    modules=ModuleArgs(modules=("site/compiler",)),  # optional host setup
    srun=SrunArgs(ntasks=1, cpus_per_task=4),
    sbatch=SbatchArgs(nodes=1, ntasks=1, cpus_per_task=4, mem="8G"),
)
```

These are construction-only examples, not verified PACE settings. Omit sbatch
for an existing allocation; omit srun for direct execution. Application submission
continues to use the richer direct scripts rather than `sbatch --wrap`.
The verified native QE Slurm step now uses the standalone srun constructor,
including the existing CPU binding and executable override. Image QE retains
its internal single-node Open MPI launcher, never multiple ORCA drivers.

A new persisted existing-allocation srun execution mode is **not implemented**.
Command-level composition is available; existing backend-allocation local paths
and their resource budget remain. `srun --exact` alone cannot establish memory
isolation or reserve the backend's own resources. A new UI mode would require
review of allocation memory partitioning and scheduler accounting first.
Allocation-contained calculations cannot outlive their allocation. Multi-node
requests are constructible but no multi-node scientific workflow is enabled.

## Reproducibility and frontend scope

Manifest schema 2 retains old fields and adds software environment plans and
submission-host observations. Actual native argv, final reviewed command,
requested thread environment/modules, supporting file hashes, actual selected
SIF hash, resources, and preparation revision/dirty state remain attributable.
Host executable lookup in the submission snapshot describes that host only;
it does not establish the executable inside a module, image or future job.

New molecular jobs archive a hashed `observe-execution.sh`. After module/container
setup, this shell utility observes hostname, cwd, the resolved executable/hash,
loaded modules if exposed, selected thread settings and Slurm IDs. It then execs
the science. No dashboard/Python installation is needed on compute nodes. Binary
NUL-separated observations are decoded into `execution-observed.json` at result
import and exposed by the recipe endpoint. ORCA version comes from its output
banner. Requested Slurm ranks remain separate from an unknown actual MPI process
count. MPI implementation/version, unavailable versions, and hidden module state
remain unknown. No unrestricted environment dump is taken.

Inside `--cleanenv` images, host modules may be hidden. Submission-host module
observations are not substituted for compute-host modules. Compute-host
observations outside the image and QE scientific launch observations remain
future work; existing QE output/rank/accounting readers remain authoritative.
`--cleanenv` improves environment isolation but does not guarantee complete
reproducibility or filesystem isolation. Native installs may change after review;
observations identify their launch-time bytes but do not yet enforce native
executable hashes. Images retain their reviewed-hash guard.

The frontend retains candidate browsing, job history, workflows, results and
scientific views. Job history lazily reads typed recipes and provides replay and
metadata copy controls. Molecular controls select native/modules versus image/
host modules explicitly and explain the one-driver CPU budget. Environment
labels operator versions as configured and explains login/compute uncertainty.
No new state library or visual redesign was introduced. Multiple selectable
runtime installations, full allocation/step resource controls and environment
probe UI remain outside this first slice.

## Review priorities

1. Review the CLI review/submit and process-ownership semantics, including the
   retained one-shot dispatcher exception and historical retry restrictions.
2. Validate actual engine/image/module combinations on the target before enabling
   broader scientific presets. Mocked success is not scientific/HPC validation.
3. Extend compute-side observations to QE and host setup around images; add
   observed versions only from real output/probes and retain unknown values.
4. Design one safe existing-allocation resource model before exposing persisted
   srun jobs. Keep backend CPU/memory usage in the budget.
5. Revisit `tasks.py`/`server.py` boundaries after reviewing these public operations;
   avoid moving code merely to reduce file length. Keep compatibility shims until
   historical/queued users are known to be gone.

## Implementation size and consolidation

Physical lines including blanks/comments, measured over the touched files plus
new files against the starting HEAD. Tests are separate; generated API types,
notebook JSON and documentation are excluded from implementation counts. These
are touched-file counts, not the entire repository.

| Group | Before | After |
| --- | ---: | ---: |
| Command libraries | 1,120 | 1,237 |
| Application Python | 5,162 | 5,749 |
| Handwritten frontend | 692 | 793 |
| Tests | 4,671 | 5,040 |

The application grows because it now has a usable CLI, ownership enforcement and
execution observations. Consolidated code includes molecular argv/thread settings,
module/native/Apptainer composition, native QE srun flags, Git identity collection
and CREST quick flags. Removed code includes the unused charge/spin argument
formatter and the notebook's optional compute observer/execution path.
The recipe archive, scheduler and scientific adapters remain for their concrete
lifecycle/scientific responsibilities.

`tasks.py` is 1,396 → 1,431 lines; `server.py` is 694 → 689. This is not a claim
that either module's decomposition is finished.

## Validation results

- Baseline: **433 passed, 8 slow tests deselected**.
- Full regression after integration: **440 passed, 8 deselected**, 58.31 s,
  using `.venv/bin/pytest -q -m 'not slow' -o session_timeout=180` outside the
  sandbox. The sandboxed API run stalled in AnyIO; it was stopped after the
  replacement completed.
- After the final metadata/CREST consolidation: **67 affected tests passed**.
  After adding CLI cancellation assertions: **7 CLI/backend tests passed**.
- Ruff lint and formatting: all **40 touched/new Python files passed**.
- `ty check engines engine_cli` plus the touched backend/request/client/adapter
  interfaces: passed. This is targeted checking, not a claim of whole-repository
  type correctness.
- `npm run build --prefix web/frontend`: TypeScript and production Vite build
  passed. Existing TanStack `use client` and large AG Grid chunk warnings remain.
- `npm test --prefix web/frontend`: **2 frontend test files passed**.
- Frontend Prettier check passed. Regenerated OpenAPI types match the checked-in
  output. Shell example syntax and `git diff --check` passed.

The vertical fixture covers preparation, preview, review-token rejection,
submission, local execution, accepted result reading, logs, replay/metadata,
fresh retry preview and queued cancellation. A separate test starts the actual
backend-only CLI process and uses real terminal subprocesses over localhost.
Scientific executables are shell fixtures. Existing tests exercise generated
Slurm scripts, grouped attempts, checksum failures, timeout/cancellation,
resource validation, reconciliation, restart, historical artifacts and workflows.
No real scientific calculation, image/module execution, PACE submission, container
build, licensed installation, or browser visual verification was performed.
These tests do not establish scientific accuracy or actual HPC compatibility.
