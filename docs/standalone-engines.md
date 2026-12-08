# Standalone engine commands

`engines.core.command_builders` implements seven frozen, keyword-only dataclasses.
Each holds calculation configuration directly and constructs ordinary argv and
environment dictionaries. There is no engine registry, mutable execution state,
settings model, inheritance tree, dashboard dependency or engine CLI.

```text
engines/
    __init__.py
    xtb.py                         # existing dashboard compatibility API
    core/
        __init__.py
        command_builders.py
    sketch/example.ipynb
engine_cli/
    __init__.py
    __main__.py
    app.py                         # existing argparse and shell serialization
    core.py                        # constructors, protocol, explicit probes
containers/
    README.md
    install-miniforge.sh
    {orca,xtb,qe,cp2k,crest,censo,pyscf}.def
    chemistry.def                  # retained unchanged
    qe-smoke.sh                    # retained unchanged
    qe/                            # retained existing QE files
    *.sif                          # generated, ignored, none built here
```

The single builder module is cohesive at 392 physical lines. Short parallel
methods make each engine easy to inspect; splitting seven classes into seven
files would add navigation without separating responsibilities. Shared helpers
only copy declared files safely, construct fixed executable-presence probes, and
extract version numbers. There is no general staging or execution framework.

## Public interfaces

All builders implement these instance methods:

```python
get_command() -> list[str]
get_environment() -> dict[str, str]
prepare_workdir(*, workdir: Path) -> Path
get_availability_command() -> list[str]
get_version_command() -> list[str] | None
parse_version(*, output: str) -> str | None
```

`IMAGE`, `DEFINITION`, `EXECUTABLE`, and `INPUT_FILENAME` are class constants;
CP2K and CENSO additionally name their fixed supporting filenames. Constructors
only validate numeric configuration and never inspect files or launch processes.

| Builder | Required configuration | Optional configuration / native behavior |
| --- | --- | --- |
| `ORCACommandBuilder` | `input_file: Path` | `cpus=1`; native deck governs method, geometry and process count |
| `XTBCommandBuilder` | `input_file: Path` | `cpus=1`, `charge=0`, `multiplicity=1`, `optimize=False`; GFN2, explicit SP/opt |
| `QuantumESPRESSOCommandBuilder` | `input_file: Path`, `pseudopotentials: tuple[Path, ...]` | `cpus=1`; `pw.x -in input.in` |
| `CP2KCommandBuilder` | `input_file: Path`, `basis_file: Path`, `potential_file: Path` | `cpus=1`; `cp2k -i input.in` |
| `CRESTCommandBuilder` | `input_file: Path` | `cpus=1`, `charge=0`, `multiplicity=1`, `quick=False`; GFN2 search |
| `CENSOCommandBuilder` | `input_file: Path`, `config_file: Path` | `cpus=1`, `charge=0`, `multiplicity=1`; refinement, one thread per worker |
| `PySCFCommandBuilder` | `driver: Path`, `inputs: tuple[Path, ...]` | `cpus=1`; isolated Python interpreter runs supplied driver |

No scientific defaults in supplied decks or drivers are rewritten. Existing
workflow choices (ORCA r2SCAN-3c, CP2K PBE and supplied basis/potentials, PySCF
method and basis, QE cutoff/pseudopotential choices) remain in preparation code.
The CREST quick option preserves the existing GBSA water, quick, 1 ps arguments.
Thread variables match the existing xTB implementation; CREST caps OpenBLAS at
one thread as its installation guide requires, while CENSO uses one per worker.

`engine_cli` publicly exports the existing `apptainer_command`,
`apptainer_build`, `apptainer_pull`, and independent `slurm_command`, plus:

```python
apptainer_command_from_builder(*, builder: ApptainerCommandBuilder,
                               workdir: Path, container_dir: Path) -> list[str]
apptainer_build_from_builder(*, builder: ApptainerCommandBuilder,
                             container_dir: Path, fakeroot: bool = False) -> list[str]
image_exists(*, builder: ApptainerCommandBuilder, container_dir: Path) -> bool
is_available(*, builder: ApptainerCommandBuilder, container_dir: Path) -> bool
get_version(*, builder: ApptainerCommandBuilder, container_dir: Path) -> str | None
```

`ApptainerCommandBuilder` is a structural protocol in `engine_cli.core`, defined
at its consumer. Neither package imports the other; no inheritance is needed.
Conveniences use absolute host paths and delegate to the existing low-level
constructors. They neither execute nor validate image/definition existence.
Slurm still accepts an arbitrary argv and has no builder or container knowledge.

## Preparation and path contract

`prepare_workdir()` returns an absolute resolved directory. Sources must be
regular files; duplicate target names, missing sources, symlink destination
workdirs and nonempty destinations are rejected. No overwrite option is offered.
Exclusive target creation prevents overwriting a file created concurrently.
Partial copies can remain after an I/O failure; inspect them and use a fresh
directory. Preparation is not a transactional job system or concurrency lock.

| Engine | Staged files and required native references |
| --- | --- |
| ORCA | Deck becomes `input.in`; use embedded coordinates for this initial interface |
| xTB / CREST | Geometry or ensemble becomes `source.xyz` |
| QE | Deck becomes `input.in`; pseudopotentials keep basenames at workdir root; set `pseudo_dir='.'` or `/work` |
| CP2K | Deck becomes `input.in`; refer to `basis.dat` and `potential.dat`; coordinates must be embedded |
| CENSO | Ensemble becomes `source.xyz`, configuration becomes `censo.ini`; executable paths must be paths inside the image |
| PySCF | Driver becomes `pyscf_calculation.py`; supplied inputs keep basenames; driver must reference those basenames |

Inputs are already prepared scientific documents, not templates. Host absolute
paths, external geometry sidecars, nested auxiliary trees and checkpoint restart
files are not automatically discovered, rewritten or staged. Keep deck/driver
references consistent with this explicit contract before preparation. Scientific
syntax, electron/spin consistency and all undeclared references remain caller
validation. Runtime dependencies inside the image remain image responsibilities.

## Example composition

The [notebook](../engines/sketch/example.ipynb) executes the full ORCA and xTB
walkthrough without building or submitting anything. A shorter xTB workflow is:

```python
from pathlib import Path
import shlex
from engines.core.command_builders import XTBCommandBuilder
from engine_cli import apptainer_command_from_builder, slurm_command

builder = XTBCommandBuilder(input_file=Path("water.xyz"), cpus=2, optimize=True)
workdir = builder.prepare_workdir(workdir=Path("new-water-calculation"))
print(shlex.join(builder.get_command()))
command = apptainer_command_from_builder(
    builder=builder, workdir=workdir, container_dir=Path("containers"),
)
print(shlex.join(command))
print(shlex.join(slurm_command(argv=command, cpus_per_task=2, mem="8G")))
```

A Python driver can explicitly execute a reviewed argv using `subprocess.run`.
Native host execution additionally needs `cwd=workdir` and an environment merged
with `builder.get_environment()`; relative staged paths assume that cwd. The
ORCA command uses the image's absolute installation path, so a host ORCA launch
requires an installation at that path or caller adaptation. Nothing executes
merely by constructing a builder or command.

## Probe semantics

Image existence means a regular image path exists, not that it is usable.
Availability means Apptainer successfully ran the engine-specific probe in that
image. Executable-presence probes check the native driver; CREST also checks
xTB, CENSO checks xTB and ORCA, and PySCF imports its package. This does not prove
all dynamic libraries, helper programs, configuration, datasets or calculations
will work. No scientific job is launched by these checks.

Probes use a temporary isolated working directory, capture both output streams,
inspect exit status, and time out after 15 seconds. Missing images return False
or None without launching anything. Missing launchers, timeout and failed probes
produce a RuntimeWarning with diagnostics and return False or None. Unsupported
ORCA version detection returns None without probing. A successful but
unrecognized version returns None and does not invalidate availability.
Version patterns identify engine-specific banners; no general first-number guess
is made. No image is built automatically.

## Removed and retained code

Removed `engines/app.py` (77 lines) and `engines/__main__.py` (6 lines), together
with their CLI-only tests and obsolete usage documentation. `engine_cli.app`
and its CLI entry point are retained unchanged, as are all four low-level
constructors. `engines.xtb.XTBAdapter` (61 lines) remains the authoritative GFN2
argv/thread implementation used by the new xTB builder and existing dashboard.
The new builder supplies immutable configuration, staging and probe construction;
it does not duplicate xTB command generation.

All dashboard adapters, databases, runtime discovery, orchestration, scientific
input generation, parsing and smoke gates remain intact. The xTB bridge can be
retired only when its reviewed lifecycle consumers accept builders without losing
those capabilities. Existing chemistry.def and its tests remain intact.

Implementation size: 392 lines in the builder module, 61 in the retained xTB
compatibility module, 218 in engine_cli.core, and 140 in unchanged engine_cli.app.
Including package initializers and CLI entry point, the Python packages total
850 lines (previously 414). Growth implements seven engines, explicit preparation
and probes; no dashboard layer was added. Container definitions add 177 lines
plus an 8-line bootstrap script, excluding unchanged chemistry.def.

Container build results and installation sources are recorded separately in
[containers/README.md](../containers/README.md). All seven new definitions are
unverified; no new scientific smoke evidence is claimed.

## Validation results

- Full ordinary regression suite: `timeout 120 .venv/bin/pytest -q -m 'not slow'
  -o session_timeout=110`: **414 passed, 8 deselected**, in 57.53 seconds outside
  the sandbox. Includes existing CLI and dashboard tests. One existing
  Starlette/httpx deprecation warning remains. The sandboxed run stalled at
  `test_api_cancel_running_batch` and was terminated; the outside run passed it.
- Focused engine, CLI and molecular-dashboard checks: **103 passed**.
- Ruff lint and formatting checks passed for both packages and affected tests;
  `ty check` passed for both packages and affected tests. `git diff --check`
  and shell syntax validation for the bootstrap script passed.
- Every default notebook code cell executed in order with temporary inputs,
  absent images, and no container builds, Slurm submissions or calculations.
- Generated SIF and private installer paths were confirmed ignored by Git.
- A real PySCF image build failed at the host's Apptainer fakeroot prerequisite,
  before installation. No new image, native engine execution or scientific
  smoke-test success is claimed. See the per-engine container status table.
