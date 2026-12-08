"""Prepare bounded molecular jobs using operator-verified native runtimes."""

import hashlib
import json
import math
import os
import shlex
import tomllib
from configparser import ConfigParser
from configparser import Error as ConfigError
from dataclasses import dataclass
from pathlib import Path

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
BASIS_FILE = "basis.dat"
POTENTIAL_FILE = "potential.dat"
CENSO_CONFIG_FILE = "censo.ini"
USAGE_FILE = "engine-maxrss-kib.txt"
GNU_TIME = "/usr/bin/time"
PYTHON_PATH_ENV = "PYTHONPATH"
MODULE_INIT_KEY = "module_init"
MODULES_KEY = "modules"
INPUT_SIDECARS = (SOURCE_FILE, BASIS_FILE, POTENTIAL_FILE, CENSO_CONFIG_FILE)
CP2K_ELEMENTS = {"H": 1, "C": 4, "N": 5, "O": 6, "F": 7}
CP2K_BASIS = "DZVP-MOLOPT-SR-GTH"
CP2K_PROJECT = "pilot"
CP2K_MIN_CELL_ANGSTROM = 10
CP2K_VACUUM_ANGSTROM = 4
CP2K_MAX_CELL_ANGSTROM = 48
CREST_QUICK_SETTINGS = {"model": "GFN2-xTB", "solvent": "GBSA water", "mdlen_ps": 1}
CREST_QUICK_ARGUMENTS = ("--gbsa", "water", "-quick", "-mdlen", "1.0")
CREST_QUICK_EVIDENCE_KEY = "bounded_search_smoke_evidence"
XTB_MODEL = "2"
MIN_ENSEMBLE_SIZE = 2
MAX_ENSEMBLE_SIZE = 20
SERIAL_ENGINES = (Engine.ORCA, Engine.CP2K)
OPERATIONS = {
    Engine.ORCA: (Operation.SINGLE_POINT, Operation.OPTIMIZATION),
    Engine.CP2K: (Operation.SINGLE_POINT, Operation.OPTIMIZATION),
    Engine.XTB: (Operation.SINGLE_POINT, Operation.OPTIMIZATION),
    Engine.CREST: (Operation.ENSEMBLE_SEARCH,),
    Engine.CENSO: (Operation.REFINEMENT,),
    Engine.PYSCF: (Operation.SINGLE_POINT,),
}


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


def runtime_entry(engine: Engine, target: str) -> dict[str, object]:
    settings = os.environ.get(RUNTIME_CONFIG_ENV)
    if not settings:
        raise RuntimeUnavailable(
            NOT_CONFIGURED,
            f"Set {RUNTIME_CONFIG_ENV} to configure verified chemistry engines",
        )
    with Path(settings).open("rb") as source:
        target_settings = tomllib.load(source).get(target)
    entry = target_settings.get(engine) if isinstance(target_settings, dict) else None
    if not isinstance(entry, dict):
        raise RuntimeUnavailable(
            NOT_CONFIGURED, f"{engine} has no verified {target} runtime"
        )
    return entry


def runtime_identity(engine: Engine, entry: dict[str, object]) -> tuple[str, str]:
    version, evidence = entry.get("version"), entry.get("smoke_evidence")
    if (
        not isinstance(version, str)
        or not version.strip()
        or not isinstance(evidence, str)
        or not evidence.strip()
    ):
        raise RuntimeUnavailable(
            VERIFICATION_INCOMPLETE,
            f"{engine} requires a runtime version and completed smoke evidence",
        )
    if engine == Engine.PYSCF and version != pyscf_point.VERSION:
        raise ValueError(f"PySCF pilot requires version {pyscf_point.VERSION}")
    return version, evidence


def read_runtime(engine: Engine, target: str) -> Runtime:
    entry = runtime_entry(engine, target)
    version, evidence = runtime_identity(engine, entry)
    modules = module_names(entry.get(MODULES_KEY, []))
    module_init = configured_path(entry.get(MODULE_INIT_KEY)) if modules else None
    return Runtime(
        configured_path(entry.get("executable"), executable=True),
        version,
        evidence,
        verified_operations(engine, entry.get("operations")),
        basis=configured_path(entry.get("basis")) if engine == Engine.CP2K else None,
        potential=configured_path(entry.get("potential"))
        if engine == Engine.CP2K
        else None,
        censo_config=configured_path(entry.get("config"))
        if engine == Engine.CENSO
        else None,
        module_init=module_init,
        modules=modules,
    )


def verified_operations(engine: Engine, value: object) -> tuple[Operation, ...]:
    supported = OPERATIONS[engine]
    if value is None:
        return supported
    if (
        not isinstance(value, list)
        or not value
        or any(item not in supported for item in value)
    ):
        raise ValueError(f"Invalid operation list for {engine}")
    return tuple(operation for operation in supported if operation in value)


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


def bounded_crest_evidence(target: str) -> str | None:
    evidence = runtime_entry(Engine.CREST, target).get(CREST_QUICK_EVIDENCE_KEY)
    return evidence if isinstance(evidence, str) and evidence.strip() else None


def capabilities(target: str) -> dict[str, dict[str, object]]:
    report: dict[str, dict[str, object]] = {}
    for engine, operations in OPERATIONS.items():
        try:
            runtime = read_runtime(engine, target)
            report[engine] = {
                "available": True,
                "operations": runtime.operations,
                "version": runtime.version,
                "smoke_evidence": runtime.evidence,
            }
            if engine == Engine.CREST:
                evidence = bounded_crest_evidence(target)
                if evidence and Operation.ENSEMBLE_SEARCH in runtime.operations:
                    report[engine]["bounded_search_smoke_evidence"] = evidence
        except (OSError, ValueError) as error:
            report[engine] = {
                "available": False,
                "operations": operations,
                "message": str(error),
                "reason": error.reason
                if isinstance(error, RuntimeUnavailable)
                else UNMET_PREREQUISITE,
            }
    return report


def cp2k_coordinates(geometry: xyz.Geometry) -> str:
    elements = sorted(set(geometry.elements))
    if not set(elements) <= CP2K_ELEMENTS.keys():
        raise ValueError("CP2K pilot basis and potential support H, C, N, O and F")
    kinds = "\n".join(
        f"    &KIND {element}\n"
        f"      BASIS_SET {CP2K_BASIS}\n"
        f"      POTENTIAL GTH-PBE-q{CP2K_ELEMENTS[element]}\n"
        "    &END KIND"
        for element in elements
    )
    return f"    &COORD\n{geometry.coordinates}\n    &END COORD\n{kinds}"


def cp2k_cell(geometry: xyz.Geometry) -> str:
    positions = [
        tuple(map(float, line.split()[1:]))
        for line in geometry.coordinates.splitlines()
    ]
    lengths = []
    for axis in zip(*positions, strict=True):
        extent = max(axis) - min(axis)
        if extent > CP2K_MAX_CELL_ANGSTROM - 2 * CP2K_VACUUM_ANGSTROM:
            raise ValueError("Geometry exceeds the CP2K pilot cell size")
        lengths.append(
            max(CP2K_MIN_CELL_ANGSTROM, math.ceil(extent) + 2 * CP2K_VACUUM_ANGSTROM)
        )
    return " ".join(map(str, lengths))


def cp2k_input(request: ChemistryRequest, geometry: xyz.Geometry) -> str:
    """Keep the nested Quickstep deck together so section boundaries are auditable."""
    run_type = "GEO_OPT" if request["operation"] == Operation.OPTIMIZATION else "ENERGY"
    return f"""&GLOBAL
  PROJECT {CP2K_PROJECT}
  RUN_TYPE {run_type}
&END GLOBAL
&FORCE_EVAL
  METHOD Quickstep
  &DFT
    BASIS_SET_FILE_NAME {BASIS_FILE}
    POTENTIAL_FILE_NAME {POTENTIAL_FILE}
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
      ABC {cp2k_cell(geometry)}
      PERIODIC NONE
    &END CELL
    &TOPOLOGY
      &CENTER_COORDINATES
      &END CENTER_COORDINATES
    &END TOPOLOGY
{cp2k_coordinates(geometry)}
  &END SUBSYS
&END FORCE_EVAL
"""


def orca_input(request: ChemistryRequest, geometry: xyz.Geometry) -> str:
    mode = "Opt" if request["operation"] == Operation.OPTIMIZATION else "SP"
    return (
        f"! r2SCAN-3c TightSCF {mode}\n"
        f"* xyz {request['charge']} {request['multiplicity']}\n"
        f"{geometry.coordinates}\n*\n"
    )


def input_files(
    request: ChemistryRequest, frames: list[xyz.Geometry], runtime: Runtime
) -> tuple[str, dict[str, str], str]:
    source = "".join(frame.xyz for frame in frames)
    engine = request["engine"]
    if engine == Engine.ORCA:
        return (
            orca_input(request, frames[0]),
            {SOURCE_FILE: source},
            "r2SCAN-3c TightSCF",
        )
    if engine == Engine.CP2K and runtime.basis and runtime.potential:
        files = {
            SOURCE_FILE: source,
            BASIS_FILE: runtime.basis.read_text(),
            POTENTIAL_FILE: runtime.potential.read_text(),
        }
        return cp2k_input(request, frames[0]), files, f"PBE/{CP2K_BASIS}/GTH-PBE"
    if engine == Engine.CENSO and runtime.censo_config:
        settings = runtime.censo_config.read_text()
        validate_censo_paths(settings)
        return (
            censo_ensemble(frames),
            {CENSO_CONFIG_FILE: settings},
            "CENSO per-run refinement",
        )
    protocol = (
        f"{pyscf_point.FUNCTIONAL}/{pyscf_point.BASIS}"
        if engine == Engine.PYSCF
        else "GFN2-xTB"
        if not request.get("crest_quick")
        else "GFN2-xTB GBSA water quick 1 ps"
    )
    return source, {}, protocol


def censo_comment(frame: xyz.Geometry, number: int) -> str:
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


def censo_ensemble(frames: list[xyz.Geometry]) -> str:
    return "".join(
        f"{len(frame.elements)}\n{censo_comment(frame, index)}\n{frame.coordinates}\n"
        for index, frame in enumerate(frames, start=1)
    )


def validate_censo_paths(settings: str) -> None:
    parser = ConfigParser()
    try:
        parser.read_string(settings)
        for engine in (Engine.ORCA, Engine.XTB):
            configured_path(parser.get("paths", engine), executable=True)
    except ConfigError as error:
        raise ValueError(f"Invalid CENSO configuration: {error}") from error


def charge_spin_arguments(
    request: ChemistryRequest, charge_flag: str, spin_flag: str
) -> list[str]:
    return [
        charge_flag,
        str(request["charge"]),
        spin_flag,
        str(request["multiplicity"] - 1),
    ]


def xtb_arguments(operation: Operation, threads: int) -> list[str]:
    mode = "--opt" if operation == Operation.OPTIMIZATION else "--sp"
    return [SOURCE_FILE, mode, "--gfn", XTB_MODEL, "--parallel", str(threads)]


def censo_arguments(threads: int) -> list[str]:
    return [
        "-i",
        SOURCE_FILE,
        "--refinement",
        "--inprc",
        CENSO_CONFIG_FILE,
        "--maxcores",
        str(threads),
        "--omp-min",
        "1",
    ]


def pyscf_arguments(request: ChemistryRequest, threads: int) -> list[str]:
    arguments = [
        "-m",
        "dashboard.app.pyscf_point",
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


def arguments(request: ChemistryRequest, threads: int) -> list[str]:
    engine = request["engine"]
    if engine == Engine.ORCA:
        return [execution.INPUT_FILE]
    if engine == Engine.CP2K:
        return ["-i", execution.INPUT_FILE]
    if engine == Engine.XTB:
        return xtb_arguments(request["operation"], threads) + charge_spin_arguments(
            request, "--chrg", "--uhf"
        )
    if engine == Engine.CREST:
        quick = CREST_QUICK_ARGUMENTS if request.get("crest_quick") else ()
        return [
            SOURCE_FILE,
            "--gfn2",
            "-T",
            str(threads),
            *quick,
        ] + charge_spin_arguments(request, "--chrg", "--uhf")
    if engine == Engine.CENSO:
        return censo_arguments(threads) + charge_spin_arguments(request, "-c", "-u")
    return pyscf_arguments(request, threads)


def validate_request(
    request: ChemistryRequest, frames: list[xyz.Geometry], threads: int
) -> None:
    engine, operation = request["engine"], request["operation"]
    if operation not in OPERATIONS[engine]:
        raise ValueError(f"{engine} does not support {operation}")
    if engine in SERIAL_ENGINES and threads != 1:
        raise ValueError(f"{engine} pilot requires one CPU")
    if engine == Engine.CENSO:
        if not MIN_ENSEMBLE_SIZE <= len(frames) <= MAX_ENSEMBLE_SIZE:
            raise ValueError("CENSO needs a validated ensemble with 2–20 conformers")
    elif len(frames) != 1:
        raise ValueError(f"{engine} requires one XYZ frame")
    xyz.validate_spin(frames[0], request["charge"], request["multiplicity"])


def prepare(request: ChemistryRequest, target: str, threads: int) -> JobInput:
    frames = xyz.ensemble(request["xyz"])
    validate_request(request, frames, threads)
    runtime = read_runtime(request["engine"], target)
    if request.get("crest_quick"):
        evidence = bounded_crest_evidence(target)
        if not evidence:
            raise ValueError(
                "Bounded CREST requires target-specific quick-search smoke evidence"
            )
    if request["operation"] not in runtime.operations:
        raise ValueError("Operation is unavailable in the configured runtime")
    text, files, protocol = input_files(request, frames, runtime)
    if request["engine"] in (Engine.XTB, Engine.CREST, Engine.CENSO):
        files[SOURCE_FILE] = text

    command = launch_command(request, runtime, threads)
    file_hashes = {name: checksum(value) for name, value in files.items()}
    chemistry = describe_protocol(
        request, runtime.version, protocol, command, text, file_hashes
    )
    return JobInput(text, files, command, chemistry)


def launch_command(
    request: ChemistryRequest, runtime: Runtime, threads: int
) -> list[str]:
    # CENSO assigns worker cores itself. Set each worker's inherited BLAS pool to one.
    library_threads = 1 if request["engine"] == Engine.CENSO else threads
    environment = [f"{name}={library_threads}" for name in execution.THREAD_ENV_VARS]
    if request["engine"] == Engine.PYSCF:
        environment.append(f"{PYTHON_PATH_ENV}={config.ROOT}")
    command = [
        "env",
        *environment,
        str(runtime.executable),
        *arguments(request, threads),
    ]
    return module_command(runtime, command)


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
