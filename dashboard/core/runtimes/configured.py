"""Resolve operator-configured programs and stage their declared dependencies."""

import os
import shutil
import tomllib
from configparser import ConfigParser
from configparser import Error as ConfigError
from dataclasses import dataclass
from pathlib import Path

from dashboard.core.backends.specs import (
    CommandSpec,
    EnvironmentVariable,
    FileDependency,
)
from dashboard.core.runtimes import apptainer
from engine_cli import core as commands
from engine_cli import metadata

RUNTIME_CONFIG_ENV = "PFAS_ENGINE_RUNTIMES"
MODULE_INIT_KEY = "module_init"
MODULES_KEY = "modules"
EXECUTABLE_KEY = "executable"
VERSION_KEY = "version"
SMOKE_EVIDENCE_KEY = "smoke_evidence"
OPERATIONS_KEY = "operations"
IMAGE_KEY = "image"
LAUNCHER_KEY = "launcher"
NOT_CONFIGURED = "runtime_not_configured"
NOT_INSTALLED = "software_not_installed"
VERIFICATION_INCOMPLETE = "verification_incomplete"
UNMET_PREREQUISITE = "unmet_prerequisite"


class RuntimeUnavailable(ValueError):
    """Explain a missing runtime prerequisite to a caller or catalog."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class Runtime:
    """Verified installation settings resolved from one target's configuration."""

    executable: Path
    version: str
    evidence: str
    operations: tuple[str, ...]
    files: tuple[tuple[FileDependency, Path], ...]
    module_init: Path | None = None
    modules: tuple[str, ...] = ()
    image: apptainer.Image | None = None

    def resolve(
        self,
        command: CommandSpec,
        environment: tuple[EnvironmentVariable, ...],
        *,
        observe: bool = False,
    ) -> CommandSpec:
        """Resolve the executable and render optional environment module setup."""
        program = CommandSpec(str(self.executable), command.arguments)
        if observe:
            program = CommandSpec(
                "bash",
                (
                    metadata.OBSERVATION_SCRIPT_FILE,
                    metadata.OBSERVATION_FILE,
                    *program.argv(),
                ),
            )
        return self.launch(program, environment)

    def availability_probe(self) -> CommandSpec:
        """Check executable permission in the same filesystem as the calculation."""
        return self.launch(
            CommandSpec("bash", ("-c", 'test -x "$1"', "probe", str(self.executable)))
        )

    def launch(
        self, program: CommandSpec, environment: tuple[EnvironmentVariable, ...] = ()
    ) -> CommandSpec:
        """Apply this host setup and image to a command in the runtime namespace."""
        if self.image is not None:
            resolved = self.image.resolve(program, environment)
        else:
            argv = commands.native_command(
                argv=program.argv(), env={item.name: item.value for item in environment}
            )
            resolved = CommandSpec(argv[0], tuple(argv[1:]))
        return with_modules(resolved, self.module_init, self.modules)

    def describe(self) -> dict[str, object]:
        """Expose runtime identity without mixing it with preparation provenance."""
        report: dict[str, object] = {
            "kind": "native",
            "executable": str(self.executable),
            "version": self.version,
            "smoke_evidence": self.evidence,
            "modules": list(self.modules),
            "module_init": str(self.module_init) if self.module_init else None,
            "supporting_files": {
                item.destination: str(path) for item, path in self.files
            },
        }
        if self.image is not None:
            report.update(
                kind="apptainer",
                image=str(self.image.path),
                image_sha256=self.image.digest,
                launcher=str(self.image.launcher),
                working_directory=apptainer.WORK_DIRECTORY,
            )
        return report

    def stage_files(self) -> dict[str, str]:
        """Read declared runtime files and validate referenced native executables."""
        return {
            dependency.destination: dependency_content(
                dependency, path, in_image=self.image is not None
            )
            for dependency, path in self.files
        }


def configured_path(value: object, *, executable: bool = False) -> Path:
    """Resolve an absolute operator path and check the requested access."""
    if not isinstance(value, str):
        raise ValueError("Expected an absolute runtime file path")  # noqa: TRY004
    path = Path(value)
    if not path.is_absolute() or not path.is_file():
        raise RuntimeUnavailable(
            NOT_INSTALLED if executable and path.is_absolute() else UNMET_PREREQUISITE,
            f"Runtime file is unavailable: {path}",
        )
    if executable and not os.access(path, os.X_OK):
        raise RuntimeUnavailable(
            NOT_INSTALLED, f"Runtime file is not executable: {path}"
        )
    return path


def entry_for(program: str, target: str) -> dict[str, object]:
    """Read a program's declared installation for a specific target."""
    settings = os.environ.get(RUNTIME_CONFIG_ENV)
    if not settings:
        raise RuntimeUnavailable(
            NOT_CONFIGURED,
            f"Set {RUNTIME_CONFIG_ENV} to configure verified chemistry engines",
        )
    with Path(settings).open("rb") as source:
        target_settings = tomllib.load(source).get(target)
    entry = target_settings.get(program) if isinstance(target_settings, dict) else None
    if not isinstance(entry, dict):
        raise RuntimeUnavailable(
            NOT_CONFIGURED, f"{program} has no verified {target} runtime"
        )
    return entry


def module_names(value: object) -> tuple[str, ...]:
    """Check module names before passing them as shell-quoted arguments."""
    if not isinstance(value, list) or any(
        not isinstance(name, str) or not name or name.startswith("-") for name in value
    ):
        raise ValueError("Runtime modules must be a list of module names")
    return tuple(value)


def identity(entry: dict[str, object], program: str) -> tuple[str, str]:
    """Read declared version and separately recorded scientific smoke evidence."""
    version, evidence = entry.get(VERSION_KEY), entry.get(SMOKE_EVIDENCE_KEY)
    if (
        not isinstance(version, str)
        or not version.strip()
        or not isinstance(evidence, str)
        or not evidence.strip()
    ):
        raise RuntimeUnavailable(
            VERIFICATION_INCOMPLETE,
            f"{program} requires a runtime version and completed smoke evidence",
        )
    return version, evidence


def verified_operations(
    value: object, program: str, operations: tuple[str, ...]
) -> tuple[str, ...]:
    """Limit configured operation claims to those implemented by the caller."""
    if value is None:
        return operations
    if (
        not isinstance(value, list)
        or not value
        or any(item not in operations for item in value)
    ):
        raise ValueError(f"Invalid operation list for {program}")
    return tuple(operation for operation in operations if operation in value)


def load(
    entry: dict[str, object],
    program: str,
    operations: tuple[str, ...],
    dependencies: tuple[FileDependency, ...],
) -> Runtime:
    """Resolve one native installation without running it."""
    version, evidence = identity(entry, program)
    modules = module_names(entry.get(MODULES_KEY, []))
    image = configured_image(entry)
    program_path = configured_program(entry.get(EXECUTABLE_KEY), image)
    return Runtime(
        program_path,
        version,
        evidence,
        verified_operations(entry.get(OPERATIONS_KEY), program, operations),
        tuple(
            (dependency, configured_path(entry.get(dependency.key)))
            for dependency in dependencies
        ),
        configured_path(entry.get(MODULE_INIT_KEY)) if modules else None,
        modules,
        image,
    )


def dependency_content(
    dependency: FileDependency, path: Path, *, in_image: bool
) -> str:
    """Read a staged file and check native executable paths declared by its adapter."""
    content = path.read_bytes().decode()
    if dependency.executable_settings:
        parser = ConfigParser()
        try:
            parser.read_string(content)
            for section, key in dependency.executable_settings:
                value = parser.get(section, key)
                if in_image:
                    absolute_program(value)
                else:
                    configured_path(value, executable=True)
        except ConfigError as error:
            raise ValueError(
                f"Invalid {dependency.destination} configuration: {error}"
            ) from error
    return content


def with_modules(
    command: CommandSpec, initialization: Path | None, modules: tuple[str, ...]
) -> CommandSpec:
    """Use the same host module stack as the verified runtime launch."""
    if initialization is None:
        return command
    argv = commands.load_modules_command(
        argv=command.argv(), modules=modules, init_script=initialization, purge=False
    )
    return CommandSpec(argv[0], tuple(argv[1:]))


def configured_image(entry: dict[str, object]) -> apptainer.Image | None:
    """Resolve an existing image and local launcher if the entry selects Apptainer."""
    if IMAGE_KEY not in entry:
        return None
    image_path = configured_path(entry[IMAGE_KEY])
    launcher = entry.get(LAUNCHER_KEY, shutil.which(apptainer.LAUNCHER))
    if launcher is None:
        raise RuntimeUnavailable(NOT_INSTALLED, "Apptainer executable is unavailable")
    return apptainer.Image.identify(
        image_path, configured_path(launcher, executable=True)
    )


def absolute_program(value: object) -> Path:
    """Check the image path syntax without looking up the executable on the host."""
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError("Expected an absolute executable path in the container")
    return Path(value)


def configured_program(value: object, image: apptainer.Image | None) -> Path:
    """Resolve a host binary or preserve its absolute path inside the image."""
    return (
        configured_path(value, executable=True)
        if image is None
        else absolute_program(value)
    )
