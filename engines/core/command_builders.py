"""Immutable native commands; preparation is explicit and never overwrites files.

Decks/drivers must reference staged basenames (or /work paths), not host paths.
Scientific settings embedded in prepared inputs are deliberately left untouched.
"""

import re
import shlex
import shutil
from configparser import ConfigParser
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from engines import xtb

VERSION_NUMBER = r"([0-9]+\.[0-9]+(?:\.[0-9]+)?)"


def _version(*, output: str, pattern: str) -> str | None:
    match = re.search(pattern, output, re.IGNORECASE)
    return match.group(1) if match else None


def _executable_probe(*, executables: tuple[str, ...]) -> list[str]:
    checks = [f"command -v {shlex.quote(name)} >/dev/null" for name in executables]
    return ["/bin/sh", "-c", " && ".join(checks)]


def _validate_input_name(name: str) -> None:
    if not name or Path(name).name != name or name in (".", "..") or "\0" in name:
        raise ValueError("input_name must be a calculation-relative basename")


def _prepare(*, workdir: Path, files: tuple[tuple[Path, str], ...]) -> Path:
    """Require an empty destination; validate all sources before copying anything."""
    destination = workdir.absolute()
    names = [name for _, name in files]
    if len(set(names)) != len(names):
        raise ValueError("Staged filenames must be unique")
    for source, _ in files:
        if not source.is_file():
            raise FileNotFoundError(source)
    if destination.is_symlink():
        raise ValueError("Working directory cannot be a symlink")
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError(f"Working directory must be empty: {destination}")
    # Exclusive creation also prevents overwrites if another writer races preparation.
    for source, name in files:
        with source.open("rb") as incoming, (destination / name).open("xb") as staged:
            shutil.copyfileobj(incoming, staged)
    return destination.resolve()


@dataclass(frozen=True, kw_only=True)
class ORCACommandBuilder:
    """Prepare supplied ORCA inputs and construct native argument vectors."""

    IMAGE: ClassVar[str] = "orca.sif"
    DEFINITION: ClassVar[str] = "orca.def"
    EXECUTABLE: ClassVar[str] = "/opt/orca/orca"
    INPUT_FILENAME: ClassVar[str] = "input.in"

    input_file: Path
    executable: str = EXECUTABLE
    cpus: int = 1
    input_name: str = INPUT_FILENAME

    def __post_init__(self) -> None:
        _validate_input_name(self.input_name)
        xtb.positive_integer(name="cpus", value=self.cpus)

    def get_command(self) -> list[str]:
        return [self.executable, self.input_name]

    def get_environment(self) -> dict[str, str]:
        return xtb.XTBAdapter.get_environment(cpus=self.cpus)

    def prepare_workdir(self, *, workdir: Path) -> Path:
        return _prepare(workdir=workdir, files=((self.input_file, self.input_name),))

    def get_availability_command(self) -> list[str]:
        return _executable_probe(executables=(self.executable,))

    def get_version_command(self) -> list[str] | None:
        return None

    def parse_version(self, *, output: str) -> str | None:
        return None


@dataclass(frozen=True, kw_only=True)
class XTBCommandBuilder:
    """Prepare supplied XTB inputs and construct native argument vectors."""

    IMAGE: ClassVar[str] = "xtb.sif"
    DEFINITION: ClassVar[str] = "xtb.def"
    EXECUTABLE: ClassVar[str] = "xtb"
    INPUT_FILENAME: ClassVar[str] = "source.xyz"

    input_file: Path
    charge: int = 0
    multiplicity: int = 1
    executable: str = EXECUTABLE
    cpus: int = 1
    input_name: str = INPUT_FILENAME
    optimize: bool = False
    solvation: str = "gas"
    solvent: str | None = None
    opt_level: str | None = None

    def __post_init__(self) -> None:
        _validate_input_name(self.input_name)
        xtb.positive_integer(name="cpus", value=self.cpus)
        xtb.positive_integer(name="multiplicity", value=self.multiplicity)
        if type(self.charge) is not int:
            raise ValueError("charge must be an integer")

    def get_command(self) -> list[str]:
        command = xtb.XTBAdapter.get_command(
            input_file=self.input_name,
            charge=self.charge,
            multiplicity=self.multiplicity,
            cpus=self.cpus,
            optimize=self.optimize,
            solvation=self.solvation,
            solvent=self.solvent,
            opt_level=self.opt_level,
        )
        return [self.executable, *command[1:]]

    def get_environment(self) -> dict[str, str]:
        return xtb.XTBAdapter.get_environment(cpus=self.cpus)

    def prepare_workdir(self, *, workdir: Path) -> Path:
        return _prepare(workdir=workdir, files=((self.input_file, self.input_name),))

    def get_availability_command(self) -> list[str]:
        return _executable_probe(executables=(self.executable,))

    def get_version_command(self) -> list[str] | None:
        return [self.executable, "--version"]

    def parse_version(self, *, output: str) -> str | None:
        return _version(output=output, pattern="xtb\\s+version\\s+" + VERSION_NUMBER)


@dataclass(frozen=True, kw_only=True)
class QuantumESPRESSOCommandBuilder:
    """Prepare supplied QuantumESPRESSO inputs and construct native argument vectors."""

    IMAGE: ClassVar[str] = "qe.sif"
    DEFINITION: ClassVar[str] = "qe.def"
    EXECUTABLE: ClassVar[str] = "pw.x"
    INPUT_FILENAME: ClassVar[str] = "input.in"

    input_file: Path
    pseudopotentials: tuple[Path, ...]
    executable: str = EXECUTABLE
    cpus: int = 1
    input_name: str = INPUT_FILENAME

    def __post_init__(self) -> None:
        _validate_input_name(self.input_name)
        xtb.positive_integer(name="cpus", value=self.cpus)

    def get_command(self) -> list[str]:
        return [self.executable, "-in", self.input_name]

    def get_environment(self) -> dict[str, str]:
        return xtb.XTBAdapter.get_environment(cpus=self.cpus)

    def prepare_workdir(self, *, workdir: Path) -> Path:
        return _prepare(
            workdir=workdir,
            files=((self.input_file, self.input_name),)
            + tuple((path, path.name) for path in self.pseudopotentials),
        )

    def get_availability_command(self) -> list[str]:
        return _executable_probe(executables=(self.executable,))

    def get_version_command(self) -> list[str] | None:
        return [self.executable, "-version"]

    def parse_version(self, *, output: str) -> str | None:
        return _version(
            output=output,
            pattern="(?:PWSCF|Quantum ESPRESSO)\\s+v?\\.?" + VERSION_NUMBER,
        )


@dataclass(frozen=True, kw_only=True)
class CP2KCommandBuilder:
    """Prepare supplied CP2K inputs and construct native argument vectors."""

    IMAGE: ClassVar[str] = "cp2k.sif"
    DEFINITION: ClassVar[str] = "cp2k.def"
    EXECUTABLE: ClassVar[str] = "cp2k"
    INPUT_FILENAME: ClassVar[str] = "input.in"
    BASIS_FILENAME: ClassVar[str] = "basis.dat"
    POTENTIAL_FILENAME: ClassVar[str] = "potential.dat"

    input_file: Path
    basis_file: Path
    potential_file: Path
    executable: str = EXECUTABLE
    cpus: int = 1
    input_name: str = INPUT_FILENAME

    def __post_init__(self) -> None:
        _validate_input_name(self.input_name)
        xtb.positive_integer(name="cpus", value=self.cpus)

    def get_command(self) -> list[str]:
        return [self.executable, "-i", self.input_name]

    def get_environment(self) -> dict[str, str]:
        return xtb.XTBAdapter.get_environment(cpus=self.cpus)

    def prepare_workdir(self, *, workdir: Path) -> Path:
        return _prepare(
            workdir=workdir,
            files=(
                (self.input_file, self.input_name),
                (self.basis_file, self.BASIS_FILENAME),
                (self.potential_file, self.POTENTIAL_FILENAME),
            ),
        )

    def get_availability_command(self) -> list[str]:
        return _executable_probe(executables=(self.executable,))

    def get_version_command(self) -> list[str] | None:
        return [self.executable, "--version"]

    def parse_version(self, *, output: str) -> str | None:
        return _version(
            output=output,
            pattern="CP2K version\\s+(?:CP2K version\\s+)?" + VERSION_NUMBER,
        )


@dataclass(frozen=True, kw_only=True)
class CRESTCommandBuilder:
    """Prepare supplied CREST inputs and construct native argument vectors."""

    IMAGE: ClassVar[str] = "crest.sif"
    DEFINITION: ClassVar[str] = "crest.def"
    EXECUTABLE: ClassVar[str] = "crest"
    INPUT_FILENAME: ClassVar[str] = "source.xyz"
    QUICK_ARGUMENTS: ClassVar[tuple[str, ...]] = (
        "--gbsa",
        "water",
        "-quick",
        "-mdlen",
        "1.0",
    )

    input_file: Path
    charge: int = 0
    multiplicity: int = 1
    executable: str = EXECUTABLE
    cpus: int = 1
    input_name: str = INPUT_FILENAME
    quick: bool = False
    solvation: str = "gas"
    solvent: str | None = None

    xtb_executable: str = XTBCommandBuilder.EXECUTABLE

    BLAS_THREAD_ENV: ClassVar[str] = "OPENBLAS_NUM_THREADS"

    def __post_init__(self) -> None:
        xtb.solvation_arguments(solvation=self.solvation, solvent=self.solvent)
        if self.quick and (self.solvation != "gas" or self.solvent is not None):
            raise ValueError(
                "quick has fixed GBSA water settings; omit solvation overrides"
            )
        if self.xtb_executable != XTBCommandBuilder.EXECUTABLE:
            raise ValueError(
                "CREST resolves xtb through PATH; a probe override cannot select its dependency"
            )
        _validate_input_name(self.input_name)
        xtb.positive_integer(name="cpus", value=self.cpus)
        xtb.positive_integer(name="multiplicity", value=self.multiplicity)
        if type(self.charge) is not int:
            raise ValueError("charge must be an integer")

    def get_command(self) -> list[str]:
        return [
            self.executable,
            self.input_name,
            "--gfn2",
            "-T",
            str(self.cpus),
            *(
                self.QUICK_ARGUMENTS
                if self.quick
                else xtb.solvation_arguments(
                    solvation=self.solvation, solvent=self.solvent
                )
            ),
            "--chrg",
            str(self.charge),
            "--uhf",
            str(self.multiplicity - 1),
        ]

    def get_environment(self) -> dict[str, str]:
        environment = xtb.XTBAdapter.get_environment(cpus=self.cpus)
        environment[self.BLAS_THREAD_ENV] = "1"
        return environment

    def prepare_workdir(self, *, workdir: Path) -> Path:
        return _prepare(workdir=workdir, files=((self.input_file, self.input_name),))

    def get_availability_command(self) -> list[str]:
        return _executable_probe(executables=(self.executable, self.xtb_executable))

    def get_version_command(self) -> list[str] | None:
        return [self.executable, "--version"]

    def parse_version(self, *, output: str) -> str | None:
        return _version(
            output=output, pattern="(?:CREST\\s+)?Version\\s+" + VERSION_NUMBER
        )


@dataclass(frozen=True, kw_only=True)
class CENSOCommandBuilder:
    """Prepare supplied CENSO inputs and construct native argument vectors."""

    IMAGE: ClassVar[str] = "censo.sif"
    DEFINITION: ClassVar[str] = "censo.def"
    EXECUTABLE: ClassVar[str] = "censo"
    INPUT_FILENAME: ClassVar[str] = "source.xyz"
    CONFIG_FILENAME: ClassVar[str] = "censo.ini"
    WORKER_THREADS: ClassVar[int] = 1

    input_file: Path
    config_file: Path
    xtb_executable: str = XTBCommandBuilder.EXECUTABLE
    orca_executable: str = ORCACommandBuilder.EXECUTABLE
    charge: int = 0
    multiplicity: int = 1
    executable: str = EXECUTABLE
    cpus: int = 1
    input_name: str = INPUT_FILENAME

    def __post_init__(self) -> None:
        _validate_input_name(self.input_name)
        xtb.positive_integer(name="cpus", value=self.cpus)
        xtb.positive_integer(name="multiplicity", value=self.multiplicity)
        if type(self.charge) is not int:
            raise ValueError("charge must be an integer")

    def get_command(self) -> list[str]:
        return [
            self.executable,
            "-i",
            self.input_name,
            "--refinement",
            "--inprc",
            self.CONFIG_FILENAME,
            "--maxcores",
            str(self.cpus),
            "--omp-min",
            str(self.WORKER_THREADS),
            "-c",
            str(self.charge),
            "-u",
            str(self.multiplicity - 1),
        ]

    def get_environment(self) -> dict[str, str]:
        return xtb.XTBAdapter.get_environment(cpus=self.WORKER_THREADS)

    def prepare_workdir(self, *, workdir: Path) -> Path:
        self._validate_dependency_paths()
        return _prepare(
            workdir=workdir,
            files=(
                (self.input_file, self.input_name),
                (self.config_file, self.CONFIG_FILENAME),
            ),
        )

    def _validate_dependency_paths(self) -> None:
        """Explicit dependency overrides must agree with the supplied CENSO config."""
        overrides = {
            "xtb": (self.xtb_executable, XTBCommandBuilder.EXECUTABLE),
            "orca": (self.orca_executable, ORCACommandBuilder.EXECUTABLE),
        }
        if all(value == default for value, default in overrides.values()):
            return
        config = ConfigParser(interpolation=None)
        with self.config_file.open(encoding="utf-8") as stream:
            config.read_file(stream)
        for name, (value, default) in overrides.items():
            if value != default and config.get("paths", name, fallback=None) != value:
                raise ValueError(f"CENSO [paths] {name} must match {value!r}")

    def get_availability_command(self) -> list[str]:
        return _executable_probe(
            executables=(
                self.executable,
                self.xtb_executable,
                self.orca_executable,
            )
        )

    def get_version_command(self) -> list[str] | None:
        return [self.executable, "--version"]

    def parse_version(self, *, output: str) -> str | None:
        return _version(
            output=output, pattern="CENSO\\s+(?:version\\s+)?" + VERSION_NUMBER
        )


@dataclass(frozen=True, kw_only=True)
class PySCFCommandBuilder:
    """Prepare supplied PySCF inputs and construct native argument vectors."""

    IMAGE: ClassVar[str] = "pyscf.sif"
    DEFINITION: ClassVar[str] = "pyscf.def"
    EXECUTABLE: ClassVar[str] = "python"
    INPUT_FILENAME: ClassVar[str] = "pyscf_calculation.py"

    driver: Path
    inputs: tuple[Path, ...]
    executable: str = EXECUTABLE
    cpus: int = 1
    input_name: str = INPUT_FILENAME

    def __post_init__(self) -> None:
        _validate_input_name(self.input_name)
        xtb.positive_integer(name="cpus", value=self.cpus)

    def get_command(self) -> list[str]:
        return [self.executable, "-I", self.input_name]

    def get_environment(self) -> dict[str, str]:
        return xtb.XTBAdapter.get_environment(cpus=self.cpus)

    def prepare_workdir(self, *, workdir: Path) -> Path:
        return _prepare(
            workdir=workdir,
            files=((self.driver, self.input_name),)
            + tuple((path, path.name) for path in self.inputs),
        )

    def get_availability_command(self) -> list[str]:
        return [self.executable, "-I", "-c", "import pyscf"]

    def get_version_command(self) -> list[str] | None:
        return [self.executable, "-I", "-c", "import pyscf; print(pyscf.__version__)"]

    def parse_version(self, *, output: str) -> str | None:
        return _version(output=output, pattern="^\\s*" + VERSION_NUMBER)
