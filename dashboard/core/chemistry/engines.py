"""Prepare bounded molecular jobs using operator-verified native runtimes."""

import hashlib
import json
import math
import os
import shlex
import tomllib
from abc import ABC, abstractmethod
from configparser import ConfigParser
from configparser import Error as ConfigError
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

from dashboard.core import config, execution
from dashboard.core.chemistry import pyscf_point, xyz
from dashboard.core.chemistry.engine_models import (
    ChemistryProtocol,
    ChemistryRequest,
    Engine,
    Operation,
)

RUNTIME_CONFIG_ENV = "PFAS_ENGINE_RUNTIMES"
SOURCE_FILE = "geometry.xyz"
USAGE_FILE = "engine-maxrss-kib.txt"
GNU_TIME = "/usr/bin/time"
MODULE_INIT_KEY = "module_init"
MODULES_KEY = "modules"
EXECUTABLE_KEY = "executable"
VERSION_KEY = "version"
SMOKE_EVIDENCE_KEY = "smoke_evidence"
OPERATIONS_KEY = "operations"
SINGLE_CPU = 1


@dataclass(frozen=True)
class Runtime:
    executable: Path
    version: str
    evidence: str
    operations: tuple[Operation, ...]
    basis: Path | None = None
    potential: Path | None = None
    censo_config: Path | None = None
    module_init: Path | None = None
    modules: tuple[str, ...] = ()


@dataclass(frozen=True)
class JobInput:
    text: str
    files: dict[str, str]
    command: list[str]
    chemistry: ChemistryProtocol


def checksum(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class RuntimeUnavailable(ValueError):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


NOT_CONFIGURED = "runtime_not_configured"
NOT_INSTALLED = "software_not_installed"
VERIFICATION_INCOMPLETE = "verification_incomplete"
UNMET_PREREQUISITE = "unmet_prerequisite"


def configured_path(value: object, *, executable: bool = False) -> Path:
    if not isinstance(value, str):
        raise ValueError("Expected an absolute runtime file path")  # noqa: TRY004
    path = Path(value)
    if not path.is_absolute() or not path.is_file():
        raise RuntimeUnavailable(
            NOT_INSTALLED if executable and path.is_absolute() else UNMET_PREREQUISITE,
            f"Runtime file is unavailable: {path}",
        )
    if executable and not os.access(path, os.X_OK):
        raise ValueError(f"Runtime file is not executable: {path}")
    return path


class _MolecularEngine(ABC):
    engine: Engine
    operations: tuple[Operation, ...]
    protocol: str
    requires_single_cpu = False
    required_version: str | None = None

    @classmethod
    def runtime_entry(cls, target: str) -> dict[str, object]:
        settings = os.environ.get(RUNTIME_CONFIG_ENV)
        if not settings:
            raise RuntimeUnavailable(
                NOT_CONFIGURED,
                f"Set {RUNTIME_CONFIG_ENV} to configure verified chemistry engines",
            )
        with Path(settings).open("rb") as source:
            target_settings = tomllib.load(source).get(target)
        entry = (
            target_settings.get(cls.engine)
            if isinstance(target_settings, dict)
            else None
        )
        if not isinstance(entry, dict):
            raise RuntimeUnavailable(
                NOT_CONFIGURED, f"{cls.engine} has no verified {target} runtime"
            )
        return entry

    @classmethod
    def runtime_identity(cls, entry: dict[str, object]) -> tuple[str, str]:
        version, evidence = entry.get(VERSION_KEY), entry.get(SMOKE_EVIDENCE_KEY)
        if (
            not isinstance(version, str)
            or not version.strip()
            or not isinstance(evidence, str)
            or not evidence.strip()
        ):
            raise RuntimeUnavailable(
                VERIFICATION_INCOMPLETE,
                f"{cls.engine} requires a runtime version and completed smoke evidence",
            )
        if cls.required_version is not None and version != cls.required_version:
            raise ValueError(
                f"{cls.__name__} pilot requires version {cls.required_version}"
            )
        return version, evidence

    @classmethod
    def read_runtime(cls, target: str) -> Runtime:
        return cls.load_runtime(cls.runtime_entry(target))

    @classmethod
    def load_runtime(cls, entry: dict[str, object]) -> Runtime:
        # Verify the operator's runtime identity and optional shell setup.
        version, evidence = cls.runtime_identity(entry)
        modules = module_names(entry.get(MODULES_KEY, []))
        module_init = configured_path(entry.get(MODULE_INIT_KEY)) if modules else None

        return Runtime(
            configured_path(entry.get(EXECUTABLE_KEY), executable=True),
            version,
            evidence,
            cls.verified_operations(entry.get(OPERATIONS_KEY)),
            module_init=module_init,
            modules=modules,
        )

    @classmethod
    def verified_operations(cls, value: object) -> tuple[Operation, ...]:
        if value is None:
            return cls.operations
        if (
            not isinstance(value, list)
            or not value
            or any(item not in cls.operations for item in value)
        ):
            raise ValueError(f"Invalid operation list for {cls.engine}")
        return tuple(operation for operation in cls.operations if operation in value)

    @classmethod
    def capabilities(cls, target: str) -> dict[str, object]:
        runtime = cls.read_runtime(target)
        return {
            "available": True,
            OPERATIONS_KEY: runtime.operations,
            VERSION_KEY: runtime.version,
            SMOKE_EVIDENCE_KEY: runtime.evidence,
        }

    @classmethod
    def validate_request(
        cls, request: ChemistryRequest, frames: list[xyz.Geometry], threads: int
    ) -> None:
        if request["operation"] not in cls.operations:
            raise ValueError(f"{cls.engine} does not support {request['operation']}")
        if cls.requires_single_cpu and threads != SINGLE_CPU:
            raise ValueError(f"{cls.engine} pilot requires one CPU")
        cls.validate_frames(frames)
        xyz.validate_spin(frames[0], request["charge"], request["multiplicity"])

    @classmethod
    def validate_frames(cls, frames: list[xyz.Geometry]) -> None:
        if len(frames) != 1:
            raise ValueError(f"{cls.engine} requires one XYZ frame")

    @classmethod
    def input_files(
        cls, request: ChemistryRequest, frames: list[xyz.Geometry], runtime: Runtime
    ) -> tuple[str, dict[str, str], str]:
        return frames[0].xyz, {}, cls.protocol

    @classmethod
    @abstractmethod
    def arguments(cls, request: ChemistryRequest, threads: int) -> list[str]:
        raise NotImplementedError

    @staticmethod
    def environment(threads: int) -> list[str]:
        return [f"{name}={threads}" for name in execution.THREAD_ENV_VARS]

    @classmethod
    def launch_command(
        cls, request: ChemistryRequest, runtime: Runtime, threads: int
    ) -> list[str]:
        command = [
            "env",
            *cls.environment(threads),
            str(runtime.executable),
            *cls.arguments(request, threads),
        ]
        return module_command(runtime, command)


class ORCA(_MolecularEngine):
    engine = Engine.ORCA
    operations = (Operation.SINGLE_POINT, Operation.OPTIMIZATION)
    protocol = "r2SCAN-3c TightSCF"
    requires_single_cpu = True

    @classmethod
    def input_files(
        cls, request: ChemistryRequest, frames: list[xyz.Geometry], runtime: Runtime
    ) -> tuple[str, dict[str, str], str]:
        return (
            cls.input_text(request, frames[0]),
            {SOURCE_FILE: frames[0].xyz},
            cls.protocol,
        )

    @classmethod
    def arguments(cls, request: ChemistryRequest, threads: int) -> list[str]:
        return [execution.INPUT_FILE]

    @classmethod
    def input_text(cls, request: ChemistryRequest, geometry: xyz.Geometry) -> str:
        mode = "Opt" if request["operation"] == Operation.OPTIMIZATION else "SP"
        return (
            f"! {cls.protocol} {mode}\n"
            f"* xyz {request['charge']} {request['multiplicity']}\n"
            f"{geometry.coordinates}\n*\n"
        )


class CP2K(_MolecularEngine):
    engine = Engine.CP2K
    operations = (Operation.SINGLE_POINT, Operation.OPTIMIZATION)
    requires_single_cpu = True
    BASIS_KEY = "basis"
    POTENTIAL_KEY = "potential"
    BASIS_FILE = "basis.dat"
    POTENTIAL_FILE = "potential.dat"
    ELEMENTS: ClassVar[dict[str, int]] = {"H": 1, "C": 4, "N": 5, "O": 6, "F": 7}
    BASIS = "DZVP-MOLOPT-SR-GTH"
    PROJECT = "pilot"
    MIN_CELL_ANGSTROM = 10
    VACUUM_ANGSTROM = 4
    MAX_CELL_ANGSTROM = 48
    protocol = f"PBE/{BASIS}/GTH-PBE"

    @classmethod
    def load_runtime(cls, entry: dict[str, object]) -> Runtime:
        runtime = super().load_runtime(entry)
        return replace(
            runtime,
            basis=configured_path(entry.get(cls.BASIS_KEY)),
            potential=configured_path(entry.get(cls.POTENTIAL_KEY)),
        )

    @classmethod
    def input_files(
        cls, request: ChemistryRequest, frames: list[xyz.Geometry], runtime: Runtime
    ) -> tuple[str, dict[str, str], str]:
        if runtime.basis is None or runtime.potential is None:
            raise ValueError("CP2K requires runtime basis and potential files")
        files = {
            SOURCE_FILE: frames[0].xyz,
            cls.BASIS_FILE: runtime.basis.read_text(),
            cls.POTENTIAL_FILE: runtime.potential.read_text(),
        }
        return cls.input_text(request, frames[0]), files, cls.protocol

    @classmethod
    def arguments(cls, request: ChemistryRequest, threads: int) -> list[str]:
        return ["-i", execution.INPUT_FILE]

    @classmethod
    def input_text(cls, request: ChemistryRequest, geometry: xyz.Geometry) -> str:
        """Keep the nested Quickstep deck together so section boundaries are auditable."""
        run_type = (
            "GEO_OPT" if request["operation"] == Operation.OPTIMIZATION else "ENERGY"
        )
        return f"""&GLOBAL
  PROJECT {cls.PROJECT}
  RUN_TYPE {run_type}
&END GLOBAL
&FORCE_EVAL
  METHOD Quickstep
  &DFT
    BASIS_SET_FILE_NAME {cls.BASIS_FILE}
    POTENTIAL_FILE_NAME {cls.POTENTIAL_FILE}
    CHARGE {request["charge"]}
    MULTIPLICITY {request["multiplicity"]}
    UKS {str(request["multiplicity"] > 1).upper()}
    &SCF
      EPS_SCF 1.0E-7
    &END SCF
    &POISSON
      PERIODIC NONE
      PSOLVER WAVELET
    &END POISSON
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
  &END DFT
  &SUBSYS
    &CELL
      ABC {cls.cell(geometry)}
      PERIODIC NONE
    &END CELL
    &TOPOLOGY
      &CENTER_COORDINATES
      &END CENTER_COORDINATES
    &END TOPOLOGY
{cls.coordinates(geometry)}
  &END SUBSYS
&END FORCE_EVAL
"""

    @classmethod
    def coordinates(cls, geometry: xyz.Geometry) -> str:
        elements = sorted(set(geometry.elements))
        if not set(elements) <= cls.ELEMENTS.keys():
            raise ValueError("CP2K pilot basis and potential support H, C, N, O and F")
        kinds = "\n".join(
            f"    &KIND {element}\n"
            f"      BASIS_SET {cls.BASIS}\n"
            f"      POTENTIAL GTH-PBE-q{cls.ELEMENTS[element]}\n"
            "    &END KIND"
            for element in elements
        )
        return f"    &COORD\n{geometry.coordinates}\n    &END COORD\n{kinds}"

    @classmethod
    def cell(cls, geometry: xyz.Geometry) -> str:
        positions = [
            tuple(map(float, line.split()[1:]))
            for line in geometry.coordinates.splitlines()
        ]
        lengths = []
        for axis in zip(*positions, strict=True):
            extent = max(axis) - min(axis)
            if extent > cls.MAX_CELL_ANGSTROM - 2 * cls.VACUUM_ANGSTROM:
                raise ValueError("Geometry exceeds the CP2K pilot cell size")
            lengths.append(
                max(cls.MIN_CELL_ANGSTROM, math.ceil(extent) + 2 * cls.VACUUM_ANGSTROM)
            )
        return " ".join(map(str, lengths))


class XTB(_MolecularEngine):
    engine = Engine.XTB
    operations = (Operation.SINGLE_POINT, Operation.OPTIMIZATION)
    MODEL = "2"
    protocol = "GFN2-xTB"

    @classmethod
    def input_files(
        cls, request: ChemistryRequest, frames: list[xyz.Geometry], runtime: Runtime
    ) -> tuple[str, dict[str, str], str]:
        source = frames[0].xyz
        # Preserve the protocol label for requests carrying the quick-search flag.
        protocol = (
            CREST.QUICK_PROTOCOL if request.get(CREST.QUICK_KEY) else cls.protocol
        )
        return source, {SOURCE_FILE: source}, protocol

    @classmethod
    def arguments(cls, request: ChemistryRequest, threads: int) -> list[str]:
        mode = "--opt" if request["operation"] == Operation.OPTIMIZATION else "--sp"
        return [
            SOURCE_FILE,
            mode,
            "--gfn",
            cls.MODEL,
            "--parallel",
            str(threads),
            *charge_spin_arguments(request, "--chrg", "--uhf"),
        ]


class CREST(_MolecularEngine):
    engine = Engine.CREST
    operations = (Operation.ENSEMBLE_SEARCH,)
    protocol = "GFN2-xTB"
    QUICK_PROTOCOL = "GFN2-xTB GBSA water quick 1 ps"
    QUICK_SETTINGS: ClassVar[dict[str, str | int]] = {
        "model": protocol,
        "solvent": "GBSA water",
        "mdlen_ps": 1,
    }
    QUICK_ARGUMENTS = ("--gbsa", "water", "-quick", "-mdlen", "1.0")
    QUICK_KEY = "crest_quick"
    QUICK_EVIDENCE_KEY = "bounded_search_smoke_evidence"

    @classmethod
    def bounded_evidence(cls, target: str) -> str | None:
        evidence = cls.runtime_entry(target).get(cls.QUICK_EVIDENCE_KEY)
        return evidence if isinstance(evidence, str) and evidence.strip() else None

    @classmethod
    def require_quick_evidence(cls, target: str) -> None:
        if not cls.bounded_evidence(target):
            raise ValueError(
                "Bounded CREST requires target-specific quick-search smoke evidence"
            )

    @classmethod
    def capabilities(cls, target: str) -> dict[str, object]:
        report = super().capabilities(target)
        evidence = cls.bounded_evidence(target)
        if evidence and report[OPERATIONS_KEY] == cls.operations:
            report[cls.QUICK_EVIDENCE_KEY] = evidence
        return report

    @classmethod
    def input_files(
        cls, request: ChemistryRequest, frames: list[xyz.Geometry], runtime: Runtime
    ) -> tuple[str, dict[str, str], str]:
        source = frames[0].xyz
        protocol = cls.QUICK_PROTOCOL if request.get(cls.QUICK_KEY) else cls.protocol
        return source, {SOURCE_FILE: source}, protocol

    @classmethod
    def arguments(cls, request: ChemistryRequest, threads: int) -> list[str]:
        quick = cls.QUICK_ARGUMENTS if request.get(cls.QUICK_KEY) else ()
        return [
            SOURCE_FILE,
            "--gfn2",
            "-T",
            str(threads),
            *quick,
            *charge_spin_arguments(request, "--chrg", "--uhf"),
        ]


class CENSO(_MolecularEngine):
    engine = Engine.CENSO
    operations = (Operation.REFINEMENT,)
    protocol = "CENSO per-run refinement"
    CONFIG_KEY = "config"
    CONFIG_FILE = "censo.ini"
    PATHS_SECTION = "paths"
    MIN_ENSEMBLE_SIZE = 2
    MAX_ENSEMBLE_SIZE = 20
    WORKER_THREADS = 1

    @classmethod
    def load_runtime(cls, entry: dict[str, object]) -> Runtime:
        runtime = super().load_runtime(entry)
        return replace(runtime, censo_config=configured_path(entry.get(cls.CONFIG_KEY)))

    @classmethod
    def validate_frames(cls, frames: list[xyz.Geometry]) -> None:
        if not cls.MIN_ENSEMBLE_SIZE <= len(frames) <= cls.MAX_ENSEMBLE_SIZE:
            raise ValueError(
                f"CENSO needs a validated ensemble with "
                f"{cls.MIN_ENSEMBLE_SIZE}–{cls.MAX_ENSEMBLE_SIZE} conformers"
            )

    @classmethod
    def input_files(
        cls, request: ChemistryRequest, frames: list[xyz.Geometry], runtime: Runtime
    ) -> tuple[str, dict[str, str], str]:
        if runtime.censo_config is None:
            raise ValueError("CENSO requires a runtime configuration file")
        settings = runtime.censo_config.read_text()
        cls.validate_paths(settings)
        text = cls.ensemble(frames)
        return text, {cls.CONFIG_FILE: settings, SOURCE_FILE: text}, cls.protocol

    @classmethod
    def environment(cls, threads: int) -> list[str]:
        # CENSO assigns worker cores itself. Bound each inherited BLAS pool.
        return super().environment(cls.WORKER_THREADS)

    @classmethod
    def arguments(cls, request: ChemistryRequest, threads: int) -> list[str]:
        return [
            "-i",
            SOURCE_FILE,
            "--refinement",
            "--inprc",
            cls.CONFIG_FILE,
            "--maxcores",
            str(threads),
            "--omp-min",
            str(cls.WORKER_THREADS),
            *charge_spin_arguments(request, "-c", "-u"),
        ]

    @classmethod
    def validate_paths(cls, settings: str) -> None:
        parser = ConfigParser()
        try:
            parser.read_string(settings)
            for engine in (Engine.ORCA, Engine.XTB):
                configured_path(parser.get(cls.PATHS_SECTION, engine), executable=True)
        except ConfigError as error:
            raise ValueError(f"Invalid CENSO configuration: {error}") from error

    @classmethod
    def ensemble(cls, frames: list[xyz.Geometry]) -> str:
        return "".join(
            f"{len(frame.elements)}\n{cls.conformer_comment(frame, index)}\n{frame.coordinates}\n"
            for index, frame in enumerate(frames, start=1)
        )

    @staticmethod
    def conformer_comment(frame: xyz.Geometry, number: int) -> str:
        # CENSO uses conformer names in working paths. Generate names and keep only
        # a finite, optional numeric energy from the original XYZ comment.
        name = f"CONF{number}"
        for token in frame.comment.split():
            try:
                energy = float(token)
            except ValueError:
                continue
            if math.isfinite(energy):
                return f"{name} {energy:.17g}"
        return name


class PySCF(_MolecularEngine):
    engine = Engine.PYSCF
    operations = (Operation.SINGLE_POINT,)
    protocol = f"{pyscf_point.FUNCTIONAL}/{pyscf_point.BASIS}"
    required_version = pyscf_point.VERSION
    PYTHON_PATH_ENV = "PYTHONPATH"
    ENTRY_POINT = "dashboard.app.pyscf_point"

    @classmethod
    def environment(cls, threads: int) -> list[str]:
        return [*super().environment(threads), f"{cls.PYTHON_PATH_ENV}={config.ROOT}"]

    @classmethod
    def arguments(cls, request: ChemistryRequest, threads: int) -> list[str]:
        arguments = [
            "-m",
            cls.ENTRY_POINT,
            execution.INPUT_FILE,
            "--charge",
            str(request["charge"]),
            "--multiplicity",
            str(request["multiplicity"]),
            "--threads",
            str(threads),
        ]
        if "max_cycles" in request:
            arguments.extend(["--max-cycles", str(request["max_cycles"])])
        return arguments


ENGINES: dict[Engine, type[_MolecularEngine]] = {
    Engine.ORCA: ORCA,
    Engine.CP2K: CP2K,
    Engine.XTB: XTB,
    Engine.CREST: CREST,
    Engine.CENSO: CENSO,
    Engine.PYSCF: PySCF,
}
INPUT_SIDECARS = (SOURCE_FILE, CP2K.BASIS_FILE, CP2K.POTENTIAL_FILE, CENSO.CONFIG_FILE)


def read_runtime(engine: Engine, target: str) -> Runtime:
    return ENGINES[engine].read_runtime(target)


def capabilities(target: str) -> dict[str, dict[str, object]]:
    report: dict[str, dict[str, object]] = {}
    for engine, implementation in ENGINES.items():
        try:
            report[engine] = implementation.capabilities(target)
        except (OSError, ValueError) as error:
            report[engine] = {
                "available": False,
                OPERATIONS_KEY: implementation.operations,
                "message": str(error),
                "reason": error.reason
                if isinstance(error, RuntimeUnavailable)
                else UNMET_PREREQUISITE,
            }
    return report


def prepare(request: ChemistryRequest, target: str, threads: int) -> JobInput:
    # Validate the requested operation and geometry before loading runtime files.
    engine = ENGINES[request["engine"]]
    frames = xyz.ensemble(request["xyz"])
    engine.validate_request(request, frames, threads)
    runtime = engine.read_runtime(target)
    if request.get(CREST.QUICK_KEY):
        CREST.require_quick_evidence(target)
    if request["operation"] not in runtime.operations:
        raise ValueError("Operation is unavailable in the configured runtime")

    # Capture the exact files and command used to identify this protocol.
    text, files, protocol = engine.input_files(request, frames, runtime)
    command = engine.launch_command(request, runtime, threads)
    file_hashes = {name: checksum(value) for name, value in files.items()}
    chemistry = describe_protocol(
        request, runtime.version, protocol, command, text, file_hashes
    )
    return JobInput(text, files, command, chemistry)


def module_names(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or any(
        not isinstance(name, str) or not name or name.startswith("-") for name in value
    ):
        raise ValueError("Runtime modules must be a list of module names")
    return tuple(value)


def module_command(runtime: Runtime, command: list[str]) -> list[str]:
    if runtime.module_init is None:
        return command
    # Load the same stack in the job shell that supplied the smoke evidence.
    initialize = shlex.join(["source", str(runtime.module_init)])
    load = shlex.join(["module", "load", *runtime.modules])
    return ["bash", "-c", f"{initialize} && {load} && exec {shlex.join(command)}"]


def charge_spin_arguments(
    request: ChemistryRequest, charge_flag: str, spin_flag: str
) -> list[str]:
    return [
        charge_flag,
        str(request["charge"]),
        spin_flag,
        str(request["multiplicity"] - 1),
    ]


def describe_protocol(
    request: ChemistryRequest,
    version: str,
    protocol: str,
    command: list[str],
    text: str,
    file_hashes: dict[str, str],
) -> ChemistryProtocol:
    # Include the exact deck, dependencies, command and operator-verified version.
    signature = [protocol, version, command, checksum(text), file_hashes]
    return ChemistryProtocol(
        engine=request["engine"],
        operation=request["operation"],
        version=version,
        protocol=protocol,
        protocol_hash=checksum(json.dumps(signature, sort_keys=True)),
        charge=request["charge"],
        multiplicity=request["multiplicity"],
        spin=request["multiplicity"] - 1,
        file_hashes=file_hashes,
    )


def slurm_command(command: list[str]) -> list[str]:
    # GNU time reports the maximum resident size returned for the launcher.
    # The measurement remains optional on nodes without GNU time.
    timed = shlex.join([GNU_TIME, "-f", "%M", "-o", USAGE_FILE, "--", *command])
    return [
        "bash",
        "-c",
        f"if test -x {GNU_TIME}; then exec {timed}; else exec {shlex.join(command)}; fi",
    ]


def verify_inputs(input_hash: str, hashes: dict[str, str], directory: Path) -> None:
    for name, expected in {execution.INPUT_FILE: input_hash, **hashes}.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Captured molecular input changed: {name}")
