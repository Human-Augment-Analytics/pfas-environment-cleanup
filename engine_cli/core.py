"""Command composition and explicit, bounded Apptainer availability probes."""

import re
import shlex
import subprocess
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar, Protocol, runtime_checkable

CONTAINER_WORKDIR = "/work"
MEMORY_PATTERN = r"[1-9][0-9]*(?:[KMGTkmgt])?"
TIME_PATTERN = r"(?:[0-9]+-)?[0-9]+(?::[0-5][0-9]){0,2}"
ENVIRONMENT_NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"


def require_command(*, argv: Sequence[str]) -> None:
    if not argv or not argv[0]:
        raise ValueError("Supply a command after -- or as shell-quoted text on stdin")
    if any("\0" in argument for argument in argv):
        raise ValueError("Command arguments cannot contain NUL characters")


def apptainer_command(
    *,
    argv: Sequence[str],
    image: str,
    workdir: str,
    env: Mapping[str, str] | None = None,
    binds: Sequence[str] = (),
) -> list[str]:
    """Wrap a native command; paths are literal and must be valid at execution."""
    require_command(argv=argv)
    if not image or not workdir:
        raise ValueError("image and workdir must be nonempty")
    command = [
        "apptainer",
        "exec",
        "--bind",
        f"{workdir}:{CONTAINER_WORKDIR}",
        "--pwd",
        CONTAINER_WORKDIR,
    ]
    # Preserve explicit mount order and avoid interpreting environment values as shell text.
    for bind in binds:
        command.extend(["--bind", bind])
    for name, value in (env or {}).items():
        if not re.fullmatch(ENVIRONMENT_NAME_PATTERN, name):
            raise ValueError(f"Invalid environment variable name: {name!r}")
        command.extend(["--env", f"{name}={value}"])
    return [*command, image, *argv]


def apptainer_build(
    *, image: str, definition: str, fakeroot: bool = False
) -> list[str]:
    """Construct a build without inspecting the definition or destination."""
    if not image or not definition:
        raise ValueError("image and definition must be nonempty")
    return [
        "apptainer",
        "build",
        *(["--fakeroot"] if fakeroot else []),
        image,
        definition,
    ]


def apptainer_pull(*, image: str, uri: str) -> list[str]:
    """Construct a pull without downloading anything."""
    if not image or not uri:
        raise ValueError("image and uri must be nonempty")
    return ["apptainer", "pull", image, uri]


def slurm_command(
    *,
    argv: Sequence[str],
    ntasks: int | None = None,
    cpus_per_task: int | None = None,
    mem: str | None = None,
    time: str | None = None,
    partition: str | None = None,
    account: str | None = None,
    qos: str | None = None,
) -> list[str]:
    """Wrap any command in sbatch; omitted resources use scheduler defaults."""
    require_command(argv=argv)
    command = ["sbatch"]
    for name, value in (("ntasks", ntasks), ("cpus-per-task", cpus_per_task)):
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
            command.append(f"--{name}={value}")
    # Validate scheduler values separately from shell quoting of the wrapped command.
    resources = {
        "mem": mem,
        "time": time,
        "partition": partition,
        "account": account,
        "qos": qos,
    }
    for name, value in resources.items():
        if value is not None:
            validate_resource(name=name, value=value)
            command.append(f"--{name}={value}")
    return [*command, "--wrap", shlex.join(argv)]


def validate_resource(*, name: str, value: str) -> None:
    if not value or any(
        character.isspace() or character == "\0" for character in value
    ):
        raise ValueError(f"{name} must be nonempty and contain no whitespace or NUL")
    pattern = {"mem": MEMORY_PATTERN, "time": TIME_PATTERN}.get(name)
    if pattern and not re.fullmatch(pattern, value):
        raise ValueError(f"Invalid {name}: {value!r}")


# This structural contract belongs to the consumer, not to individual engines.

PROBE_TIMEOUT_SECONDS = 15


@runtime_checkable
class ApptainerCommandBuilder(Protocol):
    IMAGE: ClassVar[str]
    DEFINITION: ClassVar[str]

    def get_command(self) -> list[str]: ...
    def get_environment(self) -> dict[str, str]: ...
    def prepare_workdir(self, *, workdir: Path) -> Path: ...
    def get_availability_command(self) -> list[str]: ...
    def get_version_command(self) -> list[str] | None: ...
    def parse_version(self, *, output: str) -> str | None: ...


def apptainer_command_from_builder(
    *, builder: ApptainerCommandBuilder, workdir: Path, container_dir: Path
) -> list[str]:
    """Compose without staging files, checking availability, or running anything."""
    return apptainer_command(
        argv=builder.get_command(),
        image=str(container_dir.absolute() / builder.IMAGE),
        workdir=str(workdir.absolute()),
        env=builder.get_environment(),
    )


def apptainer_build_from_builder(
    *, builder: ApptainerCommandBuilder, container_dir: Path, fakeroot: bool = False
) -> list[str]:
    return apptainer_build(
        image=str(container_dir.absolute() / builder.IMAGE),
        definition=str(container_dir.absolute() / builder.DEFINITION),
        fakeroot=fakeroot,
    )


def image_exists(*, builder: ApptainerCommandBuilder, container_dir: Path) -> bool:
    return (container_dir / builder.IMAGE).is_file()


def _probe(
    *, builder: ApptainerCommandBuilder, container_dir: Path, argv: Sequence[str]
) -> str | None:
    """Run a bounded, isolated probe; warn with captured diagnostics on failure."""
    if not image_exists(builder=builder, container_dir=container_dir):
        return None
    with TemporaryDirectory(prefix="engine-probe-") as directory:
        command = apptainer_command(
            argv=argv,
            image=str(container_dir.absolute() / builder.IMAGE),
            workdir=directory,
            env=builder.get_environment(),
        )
        try:
            result = subprocess.run(
                command,
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=PROBE_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            warnings.warn(f"Engine probe failed: {error}", RuntimeWarning, stacklevel=2)
            return None
    output = result.stdout + "\n" + result.stderr
    if result.returncode:
        warnings.warn(
            f"Engine probe exited {result.returncode}: {output}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return output


def is_available(*, builder: ApptainerCommandBuilder, container_dir: Path) -> bool:
    """Check the image and required executables, independently of version identity."""
    return (
        _probe(
            builder=builder,
            container_dir=container_dir,
            argv=builder.get_availability_command(),
        )
        is not None
    )


def get_version(*, builder: ApptainerCommandBuilder, container_dir: Path) -> str | None:
    command = builder.get_version_command()
    if command is None:
        return None
    output = _probe(builder=builder, container_dir=container_dir, argv=command)
    return builder.parse_version(output=output) if output is not None else None
