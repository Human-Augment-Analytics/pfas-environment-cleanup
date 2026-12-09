"""Explicit local container inspection and builds; never used by calculations."""

import fcntl
import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from engine_cli import core as execution
from engine_cli import metadata

LEGACY_DEFINITION = "chemistry.def"
METADATA_SUFFIX = ".build.json"
PROBE_TIMEOUT = 10
MAX_WORKERS = 16
BUILD_SUCCEEDED = "Built"
BUILD_SKIPPED = "Skipped (current)"
BUILD_FAILED = "Failed"
CURRENT = "Current"
MISSING = "Missing"
OUTDATED = "Outdated"
UNVERIFIED = "Unverified"
MISSING_DEPENDENCY = "Missing build dependency"


@dataclass(frozen=True)
class Container:
    root: Path
    definition: Path

    @property
    def image(self) -> Path:
        return self.definition.with_suffix(".sif")

    @property
    def record(self) -> Path:
        return self.definition.with_suffix(METADATA_SUFFIX)

    @property
    def engine(self) -> str:
        return self.definition.stem


@dataclass(frozen=True)
class Status:
    engine: str
    image: str
    size: int | None
    built_at: str | None
    status: str
    reason: str


@dataclass(frozen=True)
class BuildResult:
    engine: str
    outcome: str
    reason: str = ""


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def discover(*, root: Path) -> list[Container]:
    return [
        Container(root=root, definition=path)
        for path in sorted((root / "containers").glob("*.def"))
        if path.name != LEGACY_DEFINITION
    ]


def dependencies(*, container: Container) -> list[Path]:
    """Read local %files sources; reject stage copies rather than mis-hash them."""
    sources = []
    in_files = False
    for line in container.definition.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("%"):
            fields = shlex.split(stripped, comments=True)
            in_files = fields[0] == "%files"
            if in_files and len(fields) != 1:
                raise ValueError("Only local %files sections are supported")
        elif in_files and (fields := shlex.split(stripped, comments=True)):
            if len(fields) != 2:
                raise ValueError(f"Expected source and destination: {line}")
            sources.append(container.root / fields[0])
    return sources


def validate_dependencies(*, container: Container) -> None:
    for path in dependencies(container=container):
        if not path.exists():
            raise FileNotFoundError(f"Missing build dependency: {path}")


def hash_path(path: Path, *, ancestors: frozenset[Path] = frozenset()) -> str:
    """Hash names, types, link targets and content, including empty directories."""
    resolved = path.resolve()
    if resolved in ancestors:
        raise ValueError(f"Cyclic build dependency: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Missing build dependency: {path}")
    if path.is_symlink():
        content = ["link", os.readlink(path), hash_path(resolved, ancestors=ancestors)]
    elif path.is_file():
        content = [
            "file",
            stat.S_IMODE(path.stat().st_mode),
            metadata.file_sha256(path=path),
        ]
    elif path.is_dir():
        children = [
            (child.name, hash_path(child, ancestors=ancestors | {resolved}))
            for child in sorted(path.iterdir())
        ]
        content = ["directory", stat.S_IMODE(path.stat().st_mode), children]
    else:
        raise ValueError(f"Unsupported build dependency: {path}")
    return hashlib.sha256(
        json.dumps(content, separators=(",", ":")).encode()
    ).hexdigest()


def input_hashes(*, container: Container) -> dict[str, object]:
    return {
        "definition_sha256": metadata.file_sha256(path=container.definition),
        "dependencies": {
            str(path.relative_to(container.root)): hash_path(path)
            for path in dependencies(container=container)
        },
    }


def probe(*, argv: list[str], root: Path) -> str | None:
    try:
        result = subprocess.run(
            argv,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def embedded_reason(*, container: Container) -> str:
    embedded = probe(
        argv=["apptainer", "inspect", "--deffile", str(container.image)],
        root=container.root,
    )
    if embedded is None:
        return "No build metadata; embedded definition unavailable"
    matches = embedded.strip() == container.definition.read_text().strip()
    return (
        "No build metadata; embedded definition "
        + ("matches" if matches else "differs")
        + "; external dependencies unverified"
    )


def _verified_status(
    *, container: Container, inputs: dict[str, object]
) -> tuple[str, str, str | None]:
    try:
        record = json.loads(container.record.read_text())
        if not isinstance(record, dict) or not isinstance(record.get("built_at"), str):
            raise ValueError("Invalid build record")  # noqa: TRY004 - invalid file content
        required = {
            *inputs,
            "sif_sha256",
            "command",
            "apptainer_version",
            "git_commit",
            "git_dirty",
        }
        if not required.issubset(record):
            raise ValueError("Incomplete build record")
    except (OSError, ValueError):
        return UNVERIFIED, "Missing or invalid build metadata", None
    if any(record.get(key) != value for key, value in inputs.items()):
        return OUTDATED, "Local build inputs changed", record["built_at"]
    if record["sif_sha256"] != metadata.file_sha256(path=container.image):
        return OUTDATED, "Image hash changed", record["built_at"]
    return CURRENT, "", record["built_at"]


def status(*, container: Container) -> Status:
    size = container.image.stat().st_size if container.image.is_file() else None
    built_at = None
    try:
        validate_dependencies(container=container)
        if size is None:
            state, reason = MISSING, "Image does not exist"
        elif not container.record.exists():
            state, reason = UNVERIFIED, embedded_reason(container=container)
        else:
            state, reason, built_at = _verified_status(
                container=container, inputs=input_hashes(container=container)
            )
    except FileNotFoundError as error:
        state, reason = MISSING_DEPENDENCY, str(error)
    return Status(container.engine, container.image.name, size, built_at, state, reason)


def build_command(
    *, container: Container, sudo: bool, image: Path | None = None
) -> list[str]:
    return (["sudo", "--non-interactive"] if sudo else []) + execution.apptainer_build(
        image=str(image or container.image),
        definition=str(container.definition),
        fakeroot=not sudo,
    )


def _build_record(
    *, container: Container, inputs: dict[str, object], command: list[str], image: Path
) -> dict[str, object]:
    dirty = probe(argv=["git", "status", "--porcelain"], root=container.root)
    return inputs | {
        "built_at": datetime.now(UTC).isoformat(),
        "apptainer_version": probe(
            argv=["apptainer", "--version"], root=container.root
        ),
        "git_commit": probe(argv=["git", "rev-parse", "HEAD"], root=container.root),
        "git_dirty": None if dirty is None else bool(dirty),
        "command": command,
        "sif_sha256": metadata.file_sha256(path=image),
    }


def require_sudo(*, root: Path) -> None:
    authenticated = probe(argv=["sudo", "--non-interactive", "--validate"], root=root)
    if authenticated is None:
        raise ValueError(
            "Noninteractive sudo authentication unavailable; run sudo -v before "
            "starting builds and configure credentials usable by batch processes"
        )


def _execute_build(*, container: Container, sudo: bool) -> str:
    if sudo:
        require_sudo(root=container.root)
    inputs = input_hashes(container=container)
    # A sibling temporary directory keeps replacement on the same filesystem.
    with tempfile.TemporaryDirectory(
        prefix=f".{container.engine}-", dir=container.image.parent
    ) as directory:
        temporary = Path(directory) / container.image.name
        command = build_command(container=container, sudo=sudo, image=temporary)
        # Keep build logs separate from machine-readable CLI summaries.
        subprocess.run(
            command,
            cwd=container.root,
            check=True,
            stdout=sys.stderr,
            stderr=sys.stderr,
        )
        if input_hashes(container=container) != inputs:
            raise ValueError(
                "Build inputs changed during build; previous image retained"
            )
        record = _build_record(
            container=container, inputs=inputs, command=command, image=temporary
        )
        staged_record = Path(directory) / container.record.name
        staged_record.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(container.image)
        staged_record.replace(container.record)
    return BUILD_SUCCEEDED


def build(*, container: Container, sudo: bool = False, force: bool = False) -> str:
    # Keep lock files in place: unlinking them creates races between waiters.
    with container.image.with_suffix(".build.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Build already running: {container.engine}") from error
        state = status(container=container)
        if not force and state.status == CURRENT:
            return BUILD_SKIPPED
        require_build_authorization(status=state, force=force)
        return _execute_build(container=container, sudo=sudo)


def build_many(
    *, containers: list[Container], sudo: bool, force: bool, workers: int
) -> list[BuildResult]:
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}")

    def attempt(container: Container) -> BuildResult:
        try:
            outcome = build(container=container, sudo=sudo, force=force)
            return BuildResult(container.engine, outcome)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            return BuildResult(container.engine, BUILD_FAILED, str(error))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(attempt, containers))


def require_build_authorization(*, status: Status, force: bool) -> None:
    if status.status == UNVERIFIED and not force:
        raise ValueError(
            f"Unverified {status.engine}; authorize rebuilding with "
            f"pf_cli containers build {status.engine} --force"
        )
