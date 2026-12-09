"""Pure command composition and explicit, bounded software-environment probes."""

import re
import shlex
import subprocess
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar, Protocol, runtime_checkable

CONTAINERS_DIRECTORY = "containers"
CONTAINERS_README = "containers/README.md"

CONTAINER_WORKDIR = "/work"
MEMORY_PATTERN = r"[1-9][0-9]*(?:[KMGTkmgt])?"
TIME_PATTERN = r"(?:[0-9]+-)?[0-9]+(?::[0-5][0-9]){0,2}"
ENVIRONMENT_NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"


@dataclass(frozen=True, kw_only=True)
class ApptainerArgs:
    image: Path
    binds: tuple[str, ...] = ()
    executable: str = "apptainer"
    cleanenv: bool = True


@dataclass(frozen=True, kw_only=True)
class ModuleArgs:
    modules: tuple[str, ...]
    init_script: Path | None = None
    purge: bool = True


@dataclass(frozen=True, kw_only=True)
class SrunArgs:
    executable: str = "srun"
    cpu_bind: str | None = None
    ntasks: int | None = None
    cpus_per_task: int | None = None
    mpi: str | None = None
    exact: bool = True


@dataclass(frozen=True, kw_only=True)
class SbatchArgs:
    nodes: int = 1
    ntasks: int = 1
    cpus_per_task: int = 1
    mem: str | None = None
    time: str | None = None
    partition: str | None = None
    account: str | None = None
    qos: str | None = None


def _environment_assignments(*, env: Mapping[str, str] | None) -> list[str]:
    assignments = []
    for name, value in (env or {}).items():
        if not re.fullmatch(ENVIRONMENT_NAME_PATTERN, name):
            raise ValueError(f"Invalid environment variable name: {name!r}")
        if "\0" in value:
            raise ValueError("Environment values cannot contain NUL")
        assignments.append(f"{name}={value}")
    return assignments


def native_command(
    *,
    argv: Sequence[str],
    workdir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Set a native working directory and environment without changing Python state."""
    require_command(argv=argv)
    assignments = _environment_assignments(env=env)
    command = ["env", "--", *assignments, *argv] if assignments else list(argv)
    if workdir is None:
        return command
    return [
        "/bin/sh",
        "-c",
        'cd -- "$1" && shift && exec "$@"',
        "engine-native",
        str(workdir),
        *command,
    ]


def load_modules_command(
    *,
    argv: Sequence[str],
    modules: Sequence[str],
    init_script: Path | None = None,
    purge: bool = True,
) -> list[str]:
    """Initialize, purge and load in one bash; every failure prevents execution."""
    require_command(argv=argv)
    if not modules and init_script is None and not purge:
        return list(argv)
    steps = []
    if init_script is not None:
        steps.append(f"source {shlex.quote(str(init_script))}")
    steps.append("type module >/dev/null 2>&1")
    if purge:
        steps.append("module purge")
    if modules:
        steps.append(shlex.join(["module", "load", *modules]))
    steps.append("exec " + shlex.join(argv))
    return ["bash", "-c", " && ".join(steps)]


def srun_command(
    *,
    argv: Sequence[str],
    ntasks: int | None = None,
    cpus_per_task: int | None = None,
    mpi: str | None = None,
    exact: bool = True,
    executable: str = "srun",
    cpu_bind: str | None = None,
) -> list[str]:
    """Launch a step; absent resource flags inherit the current allocation."""
    require_command(argv=argv)
    command = [executable]
    for name, value in (("ntasks", ntasks), ("cpus-per-task", cpus_per_task)):
        if value is not None:
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
            command.append(f"--{name}={value}")
    if mpi is not None:
        validate_resource(name="mpi", value=mpi)
        command.append(f"--mpi={mpi}")
    if cpu_bind is not None:
        validate_resource(name="cpu-bind", value=cpu_bind)
    return [
        *command,
        *(["--exact"] if exact else []),
        *([f"--cpu-bind={cpu_bind}"] if cpu_bind else []),
        "--",
        *argv,
    ]


def _validate_step(*, srun: SrunArgs, sbatch: SbatchArgs) -> None:
    for name in ("ntasks", "cpus_per_task"):
        step = getattr(srun, name)
        allocation = getattr(sbatch, name)
        if step is not None and step > allocation:
            raise ValueError(f"srun {name} exceeds sbatch allocation")


def build_command(
    *,
    argv: Sequence[str],
    workdir: Path,
    env: Mapping[str, str] | None = None,
    apptainer: ApptainerArgs | None = None,
    modules: ModuleArgs | None = None,
    srun: SrunArgs | None = None,
    sbatch: SbatchArgs | None = None,
) -> list[str]:
    """Compose software setup, step launching, modules and submission in that order."""
    command = _software_command(
        argv=argv, workdir=workdir, env=env, apptainer=apptainer
    )
    if srun is not None:
        if sbatch is not None:
            _validate_step(srun=srun, sbatch=sbatch)
        command = srun_command(argv=command, **asdict(srun))
    if modules is not None:
        command = load_modules_command(argv=command, **asdict(modules))
    if sbatch is not None:
        command = sbatch_command(argv=command, **asdict(sbatch))
    return command


def _software_command(
    *,
    argv: Sequence[str],
    workdir: Path,
    env: Mapping[str, str] | None,
    apptainer: ApptainerArgs | None,
) -> list[str]:
    # Resolve caller-relative paths before Slurm or a shell changes directory.
    if apptainer is None:
        return native_command(argv=argv, workdir=workdir.absolute(), env=env)
    return apptainer_command(
        argv=argv,
        workdir=str(workdir.absolute()),
        env=env,
        image=str(apptainer.image.absolute()),
        binds=apptainer.binds,
        executable=apptainer.executable,
        cleanenv=apptainer.cleanenv,
    )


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
    executable: str = "apptainer",
    cleanenv: bool = False,
) -> list[str]:
    """Wrap a native command; paths are literal and must be valid at execution."""
    require_command(argv=argv)
    if not image or not workdir:
        raise ValueError("image and workdir must be nonempty")
    command = [
        executable,
        "exec",
        *(["--cleanenv"] if cleanenv else []),
        "--bind",
        f"{workdir}:{CONTAINER_WORKDIR}",
        "--pwd",
        CONTAINER_WORKDIR,
    ]
    # Preserve explicit mount order and avoid interpreting environment values as shell text.
    for bind in binds:
        command.extend(["--bind", bind])
    for assignment in _environment_assignments(env=env):
        command.extend(["--env", assignment])
    return [*command, image, *argv]


def apptainer_build(
    *,
    image: str,
    definition: str,
    fakeroot: bool = False,
    executable: str = "apptainer",
) -> list[str]:
    """Construct a build without inspecting the definition or destination."""
    if not image or not definition:
        raise ValueError("image and definition must be nonempty")
    return [
        executable,
        "build",
        *(["--fakeroot"] if fakeroot else []),
        image,
        definition,
    ]


def apptainer_pull(*, image: str, uri: str, executable: str = "apptainer") -> list[str]:
    """Construct a pull without downloading anything."""
    if not image or not uri:
        raise ValueError("image and uri must be nonempty")
    return [executable, "pull", image, uri]


def sbatch_command(
    *,
    argv: Sequence[str],
    nodes: int | None = None,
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
    for name, value in (
        ("nodes", nodes),
        ("ntasks", ntasks),
        ("cpus-per-task", cpus_per_task),
    ):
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
class EngineCommandBuilder(Protocol):
    IMAGE: ClassVar[str]
    DEFINITION: ClassVar[str]

    def get_command(self) -> list[str]: ...
    def get_environment(self) -> dict[str, str]: ...
    def prepare_workdir(self, *, workdir: Path) -> Path: ...
    def get_availability_command(self) -> list[str]: ...
    def get_version_command(self) -> list[str] | None: ...
    def parse_version(self, *, output: str) -> str | None: ...


def container_build_help(*, builder: EngineCommandBuilder) -> str:
    """Use existing builder filenames for build guidance and prerequisites."""
    command = shlex.join(
        apptainer_build(
            image=f"{CONTAINERS_DIRECTORY}/{builder.IMAGE}",
            definition=f"{CONTAINERS_DIRECTORY}/{builder.DEFINITION}",
            fakeroot=True,
        )
    )
    return (
        f"Build it using:\n    pf_cli containers build {Path(builder.IMAGE).stem} --sudo\n\n"
        f"Or from the repository root using:\n  {command}\n\n"
        f"If fakeroot fails on WSL, try:\n  sudo {command.replace(' --fakeroot', '')}"
        f"\n\nSee {CONTAINERS_README} for preparation instructions, including "
        "licensed software and additional build inputs."
    )


def resolve_container_image(
    *, builder: EngineCommandBuilder, engine_name: str, image: Path | None = None
) -> Path:
    """Resolve repository defaults or caller-relative overrides before probing."""
    relative = Path(CONTAINERS_DIRECTORY) / builder.IMAGE
    resolved = (
        image.resolve()
        if image is not None
        else Path(__file__).resolve().parents[1] / relative
    )
    if not resolved.is_file():
        displayed = str(image) if image is not None else str(relative)
        raise ValueError(
            f"{engine_name} container image not found:\n  {displayed}\n\n"
            + f"Build the default image using:\n  pf_cli containers build {Path(builder.IMAGE).stem} --sudo\n\n"
            + container_build_help(builder=builder)
        )
    return resolved


# Compatibility for the original container-only consumer contract.
ApptainerCommandBuilder = EngineCommandBuilder
slurm_command = sbatch_command


def apptainer_command_from_builder(
    *, builder: ApptainerCommandBuilder, workdir: Path, container_dir: Path
) -> list[str]:
    """Compose without staging files, checking availability, or running anything."""
    return apptainer_command(
        argv=builder.get_command(),
        image=str(container_dir.absolute() / builder.IMAGE),
        workdir=str(workdir.absolute()),
        env=builder.get_environment(),
        cleanenv=True,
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
    *,
    builder: EngineCommandBuilder,
    argv: Sequence[str],
    container_dir: Path | None = None,
    apptainer: ApptainerArgs | None = None,
    modules: ModuleArgs | None = None,
) -> str | None:
    """Run a bounded, isolated probe; warn with captured diagnostics on failure."""
    if container_dir is not None:
        if apptainer is not None:
            raise ValueError("Use apptainer or legacy container_dir, not both")
        apptainer = ApptainerArgs(image=container_dir.absolute() / builder.IMAGE)
    if apptainer is not None and not apptainer.image.is_file():
        warnings.warn(f"Image does not exist: {apptainer.image}", RuntimeWarning)
        return None
    with TemporaryDirectory(prefix="engine-probe-") as directory:
        command = build_command(
            argv=argv,
            workdir=Path(directory),
            env=builder.get_environment(),
            apptainer=apptainer,
            modules=modules,
        )
        return _run_probe(command=command, workdir=directory)


def _run_probe(*, command: Sequence[str], workdir: str) -> str | None:
    try:
        result = subprocess.run(
            command,
            cwd=workdir,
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


def is_available(
    *,
    builder: EngineCommandBuilder,
    container_dir: Path | None = None,
    apptainer: ApptainerArgs | None = None,
    modules: ModuleArgs | None = None,
) -> bool:
    """Check the image and required executables, independently of version identity."""
    return (
        _probe(
            builder=builder,
            container_dir=container_dir,
            argv=builder.get_availability_command(),
            apptainer=apptainer,
            modules=modules,
        )
        is not None
    )


def get_version(
    *,
    builder: EngineCommandBuilder,
    container_dir: Path | None = None,
    apptainer: ApptainerArgs | None = None,
    modules: ModuleArgs | None = None,
) -> str | None:
    command = builder.get_version_command()
    if command is None:
        return None
    output = _probe(
        builder=builder,
        container_dir=container_dir,
        argv=command,
        apptainer=apptainer,
        modules=modules,
    )
    return builder.parse_version(output=output) if output is not None else None
