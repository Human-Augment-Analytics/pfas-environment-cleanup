"""Small opt-in snapshot: call inside the calculation environment, before execution.

This observes the calling process, never a future Slurm job. Versions and MPI
identity remain unknown unless independently probed there. No full environment
snapshot is taken, to avoid inadvertently persisting credentials.
"""

import hashlib
import json
import os
import shutil
import socket
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

LOADED_MODULES_ENV = "LOADEDMODULES"
OBSERVED_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SLURM_JOB_ID",
    "SLURM_STEP_ID",
    "SLURM_NTASKS",
    "SLURM_CPUS_PER_TASK",
)
GIT_TIMEOUT_SECONDS = 5


def file_sha256(*, path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_output(*, repository: Path, arguments: Sequence[str]) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def collect_metadata(
    *,
    engine: str,
    native_argv: Sequence[str],
    execution_argv: Sequence[str],
    inputs: Sequence[Path] = (),
    image: Path | None = None,
    repository: Path | None = None,
) -> dict[str, object]:
    """Observe *this* process's environment; never infer observations from requests.

    Call within the module/container/compute environment. An image is hashed only
    if supplied and accessible here; bind the actual SIF read-only if necessary.
    Execution argv is a supplied plan, not evidence that execution succeeded.
    """
    if not native_argv:
        raise ValueError("Native argv must be nonempty")
    observed = _software_identity(executable=native_argv[0])
    observed.update(_process_environment())
    observed.update(_git_identity(repository=repository))
    observed["image"] = (
        {"path": str(image), "sha256": file_sha256(path=image)} if image else None
    )
    observed["inputs"] = {str(path): file_sha256(path=path) for path in inputs}
    return {
        "engine": engine,
        "planned": {
            "native_argv": list(native_argv),
            "execution_argv": list(execution_argv),
        },
        "observed": observed,
    }


def _software_identity(*, executable: str) -> dict[str, object]:
    if not executable:
        raise ValueError("Executable must be nonempty")
    resolved = shutil.which(executable)
    path = Path(resolved).resolve() if resolved else None
    return {
        "version": None,
        "mpi_implementation": None,
        "resolved_executable": str(path) if path else None,
        "executable_sha256": file_sha256(path=path) if path else None,
    }


def _process_environment() -> dict[str, object]:
    loaded = os.environ.get(LOADED_MODULES_ENV)
    return {
        "hostname": socket.gethostname(),
        "cwd": str(Path.cwd()),
        "loaded_modules": loaded.split(":") if loaded else [],
        "environment": {
            name: os.environ[name] for name in OBSERVED_ENV_NAMES if name in os.environ
        },
    }


def _git_identity(*, repository: Path | None) -> dict[str, object]:
    if repository is None:
        return {"git_revision": None, "git_dirty": None}
    status = _git_output(repository=repository, arguments=("status", "--porcelain"))
    return {
        "git_revision": _git_output(
            repository=repository, arguments=("rev-parse", "HEAD")
        ),
        "git_dirty": bool(status) if status is not None else None,
    }


def save_metadata(*, path: Path, metadata: Mapping[str, object]) -> None:
    """Save JSON alongside outputs, including Path-valued intended configuration."""
    path.write_text(
        json.dumps(metadata, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )


def _json_default(value: object) -> str:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")
