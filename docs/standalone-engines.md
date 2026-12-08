# Standalone scientific command construction

The seven frozen, keyword-only builders in `engines/core/command_builders.py`
prepare supplied native files and return scientific argv and thread environment.
They do not choose an execution environment. No dashboard migration is included.
`engines.xtb.XTBAdapter` retains the reviewed dashboard lifecycle consumers.

## Public interface

```python
from pathlib import Path
from engine_cli import (
    ApptainerArgs, ModuleArgs, SrunArgs, SbatchArgs, build_command,
)

# builder.get_command() is the same scientific argv in all examples.
argv = builder.get_command()
workdir = Path("/shared/calculation")
env = builder.get_environment()

native = build_command(argv=argv, workdir=workdir, env=env)
container = build_command(
    argv=argv, workdir=workdir, env=env,
    apptainer=ApptainerArgs(image=Path("/images/cp2k.sif")),
)
existing_allocation = build_command(
    argv=argv, workdir=workdir, env=env,
    srun=SrunArgs(ntasks=1, cpus_per_task=8),
)
new_allocation = build_command(
    argv=argv, workdir=workdir, env=env,
    srun=SrunArgs(),
    sbatch=SbatchArgs(ntasks=1, cpus_per_task=8, mem="16G", time="02:00:00"),
)
```

Every call returns `list[str]` without I/O. Print with `shlex.join(command)`.
`build_command` composes native workdir/environment or Apptainer, then srun,
then module loading, then sbatch. Runtime order is submission → module setup →
step → software environment → scientific program. Any mode accepts modules and
Apptainer independently; no fallback, availability detection or engine-based
parallelization decision happens during construction.

Configuration is held directly in frozen, keyword-only dataclasses:

| Arguments | Fields and defaults |
| --- | --- |
| `ApptainerArgs` | `image: Path`, `binds: tuple[str, ...] = ()`, `executable = "apptainer"`, `cleanenv = True` |
| `ModuleArgs` | `modules: tuple[str, ...]`, `init_script: Path \| None = None`, `purge = True` |
| `SrunArgs` | `ntasks = None`, `cpus_per_task = None`, `mpi = None`, `exact = True` |
| `SbatchArgs` | `nodes = 1`, `ntasks = 1`, `cpus_per_task = 1`, `mem/time/partition/account/qos = None` |

No native configuration object is needed. Working directory and environment
are shared top-level arguments. Dataclasses hold configuration only; constructors
validate supplied values. Explicit step task/CPU requests exceeding the requested
allocation are rejected. Omitted step resources inherit Slurm defaults; no resource
management, allocation probing or automatic thread/rank conversion is performed.

## Independently usable constructors

- `native_command(argv, workdir=None, env=None)` uses `env --` for explicit
  assignments and a small positional-argument shell to change directory. Without
  workdir or environment changes it returns a copy of argv.
- `apptainer_command(argv, image, workdir, env=None, binds=(), executable="apptainer", cleanenv=False)`
  binds the host workdir to `/work` and sets the container working directory.
- `load_modules_command(argv, modules, init_script=None, purge=True)` initializes
  optional site shell code, checks `module`, purges, loads, and execs in the same
  bash environment. Every phase is connected with `&&`; failure stops execution.
  An empty module list with no initialization and no purge needs no wrapper.
- `srun_command(argv, ntasks=None, cpus_per_task=None, mpi=None, exact=True)`
  launches a step in an existing allocation.
- `sbatch_command(argv, nodes=None, ntasks=None, cpus_per_task=None, mem=None, time=None,
  partition=None, account=None, qos=None)` constructs `sbatch --wrap`. Low-level
  omitted resources retain scheduler defaults, preserving the old interface.
- `apptainer_build(image, definition, fakeroot=False, executable="apptainer")`
  and `apptainer_pull(image, uri, executable="apptainer")` construct commands only.

All parameters above are keyword-only. Low-level image/workdir strings are
retained for CLI compatibility. `build_command` resolves Path-valued workdir and
image relative to the constructing process before wrapping. Low-level constructors
preserve literal paths; callers manage their execution context. Bind specifications
use Apptainer syntax; host workdir paths containing a colon require site-specific
mount handling. Bash and POSIX shell utilities must exist on execution hosts.

`slurm_command` aliases `sbatch_command` for existing Python users. Both
`python -m engine_cli sbatch-command` and `slurm-command` retain the existing CLI
options, literal argv after `--`, and shell-quoted argv on stdin. This iteration
adds no CLI for the high-level composition API. The other CLI operations remain
`apptainer-command`, `apptainer-build`, and `apptainer-pull`.

## Modules and scientific parallelism

```python
modules = ModuleArgs(
    modules=("gcc/12.3.0", "openmpi/4.1.5", "cp2k/2024.1"),
    init_script=Path("/site/verified/module-init.sh"),
)
command = build_command(
    argv=argv, workdir=workdir, env=env, modules=modules,
    srun=SrunArgs(), sbatch=SbatchArgs(ntasks=1, cpus_per_task=8),
)
```

The initialization path above is an operator placeholder, not a PACE discovery.
If omitted, `module` must already be available to noninteractive bash. Loading a
module in a separate subprocess does not modify the caller's environment.

xTB generally uses one task and several threads. ORCA starts its own parallel
workers: launch one driver, keep process choices in the prepared deck, and verify
its MPI dependencies. QE and MPI-enabled CP2K may support multiple cooperating
ranks, but direct srun launching requires installation-specific verification.
The library does not infer any of this from the builder. Existing verified QE
container MPI behavior and dashboard wrappers remain unchanged. No public MPI
launcher abstraction was added.

## Engine and image overrides

Every builder accepts `executable: str`, used consistently in calculation,
availability and version commands. Defaults remain container compatible, including
ORCA `/opt/orca/orca`. Use an installation-specific absolute driver path for native
ORCA. `cpus` sets the existing thread environment; it does not rewrite native decks.

CREST resolves xTB through PATH. The compatibility `xtb_executable` field only
accepts its default `xtb`; nondefault probe overrides now raise a clear error
because they cannot select the executable CREST launches. CENSO accepts `xtb_executable` and
`orca_executable` for required-executable probes. Its supplied `censo.ini` controls
actual dependency launching: when overriding dependency paths, staging validates
matching `[paths] xtb`/`orca` entries. Default configs remain untouched for
compatibility. Do not reuse container-specific paths in native configs. Prepared
decks/drivers should reference relative staged filenames and preparation
requires an empty directory; it never overwrites results or rewrites scientific
settings. The seven builders remain together, without inheritance or registries.

`ApptainerArgs` overrides image and runtime independently of scientific executables.
The original `apptainer_command_from_builder`, `apptainer_build_from_builder` and
`image_exists` conveniences remain for default IMAGE/DEFINITION class constants.
Use the low-level build/pull constructors for custom images or runtime executables.

## Explicit probes

`is_available(builder=..., apptainer=None, modules=None)` and
`get_version(builder=..., apptainer=None, modules=None)` reuse `build_command` in
an isolated temporary working directory with a 15-second subprocess timeout.
No Slurm resources are requested. Missing images and failing/timed-out probes
return false/None and diagnostic warnings. An unrecognized version returns None;
ORCA's unsupported version probe returns None without checking availability.
Neither executable availability nor a version identifies scientific validity.
`EngineCommandBuilder` is a structural protocol owned by this consumer;
`ApptainerCommandBuilder` remains an alias for compatibility.

Legacy `container_dir=...` requests the builder's default image and remains
supported. Supplying it together with `apptainer` is rejected. Without either,
probes now run natively. A failed login-node probe is not evidence of compute-node
absence. Run probes yourself in an appropriate existing allocation when needed.

## PACE reference

[containers/pace.toml](../containers/pace.toml) records intended CPU module stacks.
Read it using standard-library `tomllib`, then construct
`ModuleArgs(modules=tuple(settings["engines"]["cp2k"]["modules"]))`.
No loader, registry or environment framework is needed. Its familiar dashboard
keys do not make it a verified dashboard runtime file. Exact native executable
and initialization paths and compute-node availability still need verification.
See [dated findings](pace-inventory-2026-12-08.md). No raw inventory was available;
the record contains only user-confirmed findings. GPU capabilities are reference
only. Container definitions and their previously documented unverified build status
are retained; no images were built in this iteration.

## Small reproducibility demonstration

`engine_cli.metadata.collect_metadata` observes its calling process. Call it
**inside** the module/container/compute environment, immediately before running
the calculation. `save_metadata(path=..., metadata=...)` writes JSON beside outputs,
converting Path values explicitly. No job database or provenance framework is added.

```json
{
  "engine": "cp2k",
  "planned": {"native_argv": ["cp2k", "-i", "input.in"], "execution_argv": ["cp2k", "-i", "input.in"]},
  "observed": {"version": null, "mpi_implementation": null, "loaded_modules": [], "environment": {}}
}
```

This is a schema excerpt, not fabricated execution evidence. Full snapshots include
resolved executable identity/hash, hostname, cwd, actual LOADEDMODULES (including
dependencies when exposed), selected thread and Slurm variables, input hashes,
optional accessible SIF hash, and optional accessible checkout revision/dirty state.
Unknown information remains null. SIF filenames/definitions are not substituted
for image hashes. Bind the actual SIF read-only if hashing from inside a container.
Module metadata may need a separate host-side compute-node snapshot when container
environment filtering hides it. Rank variables are observations from Slurm, not
proof of an MPI engine's rank participation. MPI identity remains unknown unless
probed explicitly in the relevant environment.

The [notebook](../engines/sketch/example.ipynb) demonstrates construction and a
snapshot of its own Python process. Scientific commands are never executed or
submitted by its cells; there is no calculation execution flag. Temporary example
directories are deleted on completion. Real asynchronous submission requires
valid scientific inputs in persistent shared directories that outlive the jobs.
The application now stages a shell-only molecular observer; see the
[integration report](cli-first-integration.md).

## Earlier standalone implementation review

`engine_cli/core.py` holds pure configuration/composition and its existing bounded
probe consumer. `engine_cli/app.py` remains the CLI adapter. `engine_cli/metadata.py`
is separate because observing files/process state and JSON persistence are distinct
from constructing commands; it is intentionally opt-in. Engine implementations stay
in one module. No dependency on scientific engine implementations enters engine_cli.

Compatibility aliases and builder conveniences retain existing callers. Removing
these is a possible later simplification after callers migrate; no duplicate
implementation is retained. Splitting the command/probe module further would add
navigation without a current consumer benefit. Dashboard integration is described in [the first-pass report](cli-first-integration.md).

Physical implementation line counts (including comments and blank lines):

| File | Before | After |
| --- | ---: | ---: |
| `engine_cli/core.py` | 218 | 426 |
| `engine_cli/app.py` | 140 | 141 |
| `engine_cli/metadata.py` | — | 134 |
| `engine_cli/__init__.py` | 27 | 47 |
| `engine_cli/__main__.py` | 6 | 6 |
| `engines/core/command_builders.py` | 392 | 419 |

The growth adds four configuration dataclasses, three low-level transformations,
one composition function, native/module probe support and opt-in metadata. It
adds no execution manager. `tests/test_execution_commands.py` adds 19 focused
cases, including real shell fixtures and executing every default notebook cell.
The optional staged observer is tested with a fake CP2K executable; scientific
software and HPC services are not required.

Validation of the earlier standalone-only revision (before application integration):

- `.venv/bin/pytest -q -m 'not slow'`: **433 passed, 8 deselected**, 61.60 s,
  outside the sandbox after the sandboxed dashboard API tests stalled.
- Targeted Ruff lint and formatting checks for `engine_cli`, `engines` (including
  the notebook), and the new tests: passed.
- `.venv/bin/ty check engines engine_cli`: passed.
- `git diff --check`: passed.

Warnings were seven intentional missing-image diagnostics and an existing
Starlette/httpx deprecation warning. No real engine, SIF, module stack or Slurm
execution was verified. No compute allocations or image builds were attempted.

## Isolation and compatibility defaults

High-level `ApptainerArgs` and builder conveniences use `--cleanenv` by default;
set `cleanenv=False` explicitly to override. The low-level `apptainer_command`
and its CLI retain the previous inherited-environment default, with an opt-in
`--cleanenv` CLI flag. Host modules run before Apptainer; the image receives
explicit scientific environment settings. Environment filtering does not imply
filesystem isolation, immutable native software, or complete reproducibility.

High-level `SbatchArgs.nodes` defaults to one. Low-level `sbatch_command(nodes=None)`
retains scheduler defaults. `--nodes` is also available in the low-level CLI.
This is a resource-construction capability, not validation of multi-node science.
`SrunArgs` additionally supports an explicit executable and CPU binding for the
existing verified native QE step. The default standalone `ModuleArgs.purge=True`
is unchanged; existing verified application module stacks use `purge=False`.
