"""Pure constructors for independently executable argument vectors."""

import re
import shlex
from collections.abc import Mapping, Sequence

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
