# Standalone scientific images

Build from the **repository root**: `%files` paths are relative to that context.
Definitions and generated images belong together in this directory. Existing
`*.sif` and `.container-build/` ignore rules cover images and private build input.
Keep all downloaded installers, proprietary artifacts and temporary files under
`.container-build/` (or outside the checkout). Never commit them or credentials.

```bash
apptainer build --fakeroot containers/xtb.sif containers/xtb.def
```

On WSL, if fakeroot fails with
`FATAL: failed to mount binfmt_misc filesystem: invalid argument`, building with
`sudo apptainer build` instead was confirmed to get past that host failure:

```bash
sudo apptainer build containers/xtb.sif containers/xtb.def
```

That attempt subsequently failed because the bootstrap script staged under `/tmp`
was unavailable in `%post`; it did not complete the image. The Miniforge-based
definitions now copy and invoke the script at `/opt/install-miniforge.sh` to avoid
temporary filesystem mounts masking staged files. Other copied build inputs
already use `/opt`. Downloads and source trees created and consumed within
`%post` still use `/tmp`. The corrected definitions await local build verification;
no host configuration changes are required for this workaround.

The Python equivalent constructs this command without executing it:

```python
from pathlib import Path
from engine_cli import apptainer_build_from_builder
from engines.core.command_builders import XTBCommandBuilder

builder = XTBCommandBuilder(input_file=Path("geometry.xyz"))
argv = apptainer_build_from_builder(
    builder=builder, container_dir=Path("containers"), fakeroot=True,
)
```

| Engine | Pinned scientific version | Definition verification in this iteration |
| --- | --- | --- |
| ORCA | Operator-supplied licensed installation | **Unverified**; requires private input and compatible libraries |
| xTB | 6.7.1 | **Unverified** |
| QE | 7.6, commit `9f93ddec427d2b9a45bb72d828c6d324f62fcabd` | **Unverified** standalone definition; reuses chemistry.def build and MPI smoke |
| CP2K | 2024.1 | **Unverified** |
| CREST | 3.0.2, xTB 6.7.1 | **Unverified** |
| CENSO | 3.0.8, xTB 6.7.1, operator-supplied ORCA | **Unverified**; refinement requires licensed dependency |
| PySCF | 2.15.1 | **Unverified**; build attempted, host failed before package installation |

Actual attempt: Apptainer 1.5.4 `build --fakeroot` failed first with a
`newuidmap` ownership diagnostic inside the sandbox, then with
`failed to mount binfmt_misc filesystem: invalid argument` outside it. No new
SIF or scientific smoke evidence was produced. Other new builds share this host
prerequisite and were not attempted. Previous workstation molecular evidence in
`docs/agent/molecular-evidence/` does **not** verify these definitions.

`chemistry.def`, `qe-smoke.sh`, existing QE files, and their regression tests are
retained unchanged. `qe.def` reuses the pinned source configuration, explicit MPI
check and two-rank initialization smoke, omitting unrelated preparation software.
The other `%test` sections only check installation; scientific acceptance needs
separate representative calculations and inspection of native outputs.

## Licensed ORCA preparation

Obtain ORCA yourself from the official academic/commercial download service,
accept its license, select an appropriate Linux x86_64 distribution, and extract
or install it following the vendor instructions. Place the **complete installed
directory contents**, including its companion executables and libraries, under
`.container-build/orca/`, with executable `.container-build/orca/orca`.
Do not put an installer archive directly there. Record the chosen release and
installer checksum privately. No download URL, credentials or binary is embedded
in this repository. Check that its linked libraries and any MPI version match
the container OS; these definitions do not claim to provision an arbitrary ORCA
release's runtime dependencies. Extend the definition for the selected licensed
release if needed, then build and run the vendor's small water test.

The native ORCA command uses `/opt/orca/orca`, consistent with the vendor's
absolute-driver-path guidance. CPU process counts and methods remain in the
prepared deck; the builder's `cpus` controls thread environment only.

CENSO's image includes that same private installation and pinned xTB. Its
per-calculation `censo.ini` must use **container paths** in `[paths]`, for example
`orca = /opt/orca/orca` and `xtb = /opt/engine/bin/xtb`; follow the installed
CENSO version's config format. Refinement is the supported workflow. Other
CENSO stages may require additional tools (such as CREST or NMR executables)
and are not provisioned by this definition. The availability probe checks CENSO,
xTB and the ORCA driver, independently of the calculation-specific config.

## Installation sources and reproducibility scope

Scientific versions reuse the repository's recorded pilot environments rather
than upgrading. Installation commands were checked against these official sources:

- [xTB setup and conda-forge installation](https://xtb-docs.readthedocs.io/en/latest/setup.html).
- [CREST installation and external xTB requirement](https://crest-lab.github.io/crest-docs/page/installation/install_basic.html).
- [CENSO pip installation and configuration](https://xtb-docs.readthedocs.io/en/latest/CENSO_docs/censo.html).
- [CP2K distribution installation](https://manual.cp2k.org/trunk/getting-started/distributions.html).
- [PySCF binary wheel installation](https://pyscf.org/user/install.html).
- [QE source installation](https://www.quantum-espresso.org/Doc/user_guide/node7.html).
- [ORCA licensed installation and testing](https://www.faccts.de/docs/orca/6.1/tutorials/first_steps/install.html).
- [Official Miniforge release inventory and SHA256](https://conda-forge.org/miniforge/).

`install-miniforge.sh` pins and verifies the bootstrap installer, and deliberately
supports Linux x86_64 only. Scientific package versions are pinned; transitive
conda/pip dependencies and Ubuntu package repositories are not locked. These
are auditable starting definitions, not bitwise reproducible builds. Conda solve
success and all native runtime behavior still require a successful build and
smoke test on the target. No container registry or automatic
provisioning service is introduced.

## Native and HPC comparison

`pace.toml` is a declarative reference for user-confirmed December 8, 2026 CPU
module stacks, with unverified paths and GPU capabilities clearly marked.
It is not a verified dashboard runtime file. See
[dated findings](../docs/pace-inventory-2026-12-08.md) and the
[standalone API](../docs/standalone-engines.md) for native/module/Apptainer/srun/sbatch
composition and the CP2K comparison notebook. Scientific executable overrides
are independent of SIF and Apptainer executable overrides. No new image build
or compute allocation was attempted for this extension.


Application integration now consumes the standalone command builders. See the
[CLI-first workflow and compatibility limits](../docs/cli-first-integration.md).
High-level container composition uses `--cleanenv` by default. Host modules still
configure Apptainer/MPI before launch. This is environment filtering, not complete
reproducibility or filesystem isolation. No image verification status above has
changed as a result of application integration tests.

## Local container management

Activate the project Python environment and put the repository root on `PATH` to
use the `pf_cli` launcher. Every command below is also available as
`python -m pfas containers ...`. Paths resolve from the repository root even when
invoked elsewhere; the scientific catalog/workspace is not needed.

```bash
pf_cli containers status
pf_cli containers status --json
pf_cli containers build xtb --command-only
pf_cli containers build xtb
pf_cli containers build xtb --sudo
pf_cli containers build xtb --force
pf_cli containers build --outdated
pf_cli containers build --outdated --sudo --workers 3
```

Status discovers standalone `containers/*.def` files and their matching `.sif`
images. `chemistry.def` is legacy and excluded. The table shows size, build date,
status and reason. `Current` means the recorded definition, local `%files` inputs
and SIF hash match. `Missing build dependency` identifies absent local sources;
ORCA and CENSO require the licensed installation described above. No proprietary
software is fetched for you. `%files` stage copies and nonliteral source syntax
are not supported by this local-input checker; unsupported inputs cannot be
classified as current.

An image without valid `ENGINE.build.json` metadata is `Unverified`.
`apptainer inspect --deffile` compares embedded definitions when available, but a
matching definition alone cannot verify external inputs used for an earlier
build. Bulk builds report these images separately and leave them alone. Rebuild
one deliberately with `pf_cli containers build ENGINE --force`, or authorize all
unverified images in the bulk selection with `build --outdated --force`.
Verified current images are skipped, except named or `--all` selections with `--force`.

Builds run from the repository root, using `apptainer build --fakeroot` by
default. `--sudo` explicitly selects `sudo --non-interactive apptainer build`
instead. Install Apptainer yourself and prepare required local inputs first.
Command-only mode prints one PFAS CLI invocation per line, runs no build or sudo
command, and never opens the catalog. The absolute launcher and
active Python interpreter preserve the checkout and environment from arbitrary
working directories. Generated invocations retain validation, metadata, locking
and atomic image replacement. It can preview unverified images without
`--force`; executing their rebuild requires `--force`. Current images produce no command unless forced.
Bulk execution first lists the build plan and reasons on stderr;
failures are independent and the final summary returns a nonzero status if any
selected build failed. Sequential execution is the default; `--workers` bounds
parallel builds to at most 16. JSON output is available for build summaries too.

Each build takes a per-image lock and produces a temporary sibling image. Failed
builds or changed inputs during a build preserve the old image and metadata.
After success, the image is atomically replaced and its metadata is published.
The two files cannot be replaced atomically as a pair: interruption between their
renames leaves a hash mismatch that status detects. Persistent lock files,
metadata, temporary build directories and SIF images are Git-ignored.

Metadata records the definition SHA-256, deterministic recursive hashes of only
the referenced local files/directories, build timestamp, Apptainer version, Git
commit and dirty state, exact executed argv (including the temporary output
path), and resulting SIF SHA-256. Recursive hashing includes file names, contents,
permissions and symlink targets; changes invalidate the corresponding image.
Images without metadata need only dependency existence checks, since hashing
cannot establish their provenance. Full image/dependency hashing occurs only
through management commands, never on
each scientific calculation. Calculations never automatically rebuild an image
and still support explicit custom `--image` paths.

This detects local build-input changes. It does **not** guarantee bitwise
reproducibility or detect changes in remote package repositories, mutable Docker
tags or other unpinned remote inputs. A current build record does not replace
scientific smoke tests or change the verification claims above. Engine versions
and MPI execution behavior are unchanged. The CP2K definition
selects the non-MPI 2024.1 package and checks its executable and data files as
described below.

## CP2K local execution

`cp2k.def` selects `cp2k=2024.1=openblas_nompi_*` from conda-forge. This
variant provides `cp2k.ssmp`; the definition requires that executable and creates
`/opt/engine/bin/cp2k -> cp2k.ssmp` for the existing command builders. It supports
single-process execution with OpenMP threads, not multi-rank MPI execution.

`CP2K_DATA_DIR` points to `/opt/engine/share/cp2k/data`. Both `%post` and `%test`
check that `BASIS_MOLOPT` and `GTH_POTENTIALS` are present and nonempty. `%test`
executes `cp2k --version`, checks its exit status and requires version 2024.1.
The corrected definition still needs a local build and runtime validation;
these management tests do not build containers.

### External batch execution

`--all` selects every standalone definition; current images still require
`--force`, and unverified images require explicit `--force` authorization when
executed. `--outdated` retains its narrower missing/outdated selection (plus
unverified images with `--force`). Choose one engine, `--all`, or `--outdated`.
Selection summaries go to stderr; stdout contains only shell commands. Each
command names one engine, without recursive batch selection or internal workers.
A missing local build dependency fails generation; fix it before using the file.

```bash
pf_cli containers build --outdated --force --sudo --command-only > commands.txt
sudo -v
parallel --jobs 4 --bar --joblog jobs.tsv --results 'logs/{#}/' < commands.txt
```

Authenticate before starting sudo builds. Every sudo invocation is noninteractive,
so unavailable or expired credentials fail clearly instead of competing for a
password prompt. Sudo timestamp policy must allow credentials to be reused by the
batch processes (terminal-scoped policies may not); configure an appropriate
administrator-approved policy on the build host. Long batches may outlive the
credential timeout. `sudo -v` alone does not guarantee that every host policy will
permit GNU Parallel jobs to reuse credentials. Fakeroot builds need no sudo step.
Internal `--workers` execution remains available and uses the same noninteractive
sudo policy.

The reusable batch convention is `--all` for meaningful complete selections and
`--command-only` for generation. For operations supporting it, GNU Parallel can
manage concurrency and capture each command's stdout/stderr:

```bash
parallel --jobs 8 \
    --bar \
    --joblog jobs.tsv \
    --results 'logs/{#}/' \
    < commands.txt
```

Engine logs and artifacts retain their existing locations. This release applies
the convention to container builds; scientific batch selection and bulk geometry
retrieval remain deferred. Existing RDKit parallel execution is unchanged.
