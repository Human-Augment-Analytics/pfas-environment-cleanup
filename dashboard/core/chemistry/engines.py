"""Compose molecular preparation and runtimes for the dashboard job lifecycle."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from dashboard.core import execution
from dashboard.core.backends.specs import CommandSpec
from dashboard.core.chemistry.engine_adapters import (
    base,
    censo,
    cp2k,
    crest,
    pyscf,
    registry,
)
from dashboard.core.chemistry.engine_models import (
    ChemistryProtocol,
    ChemistryRequest,
    Engine,
)
from dashboard.core.runtimes import configured
from engine_cli import metadata

CENSO = censo
CREST = crest
RUNTIME_CONFIG_ENV = configured.RUNTIME_CONFIG_ENV
VERIFICATION_INCOMPLETE = configured.VERIFICATION_INCOMPLETE
NOT_CONFIGURED = configured.NOT_CONFIGURED
SOURCE_FILE = base.SOURCE_FILE
ENGINES = registry.ADAPTERS
INPUT_SIDECARS = (
    SOURCE_FILE,
    cp2k.BASIS_FILE,
    cp2k.POTENTIAL_FILE,
    CENSO.CONFIG_FILE,
    pyscf.DRIVER_FILE,
)


@dataclass(frozen=True)
class JobInput:
    """Compatibility projection of the resolved specification for reviewed tasks."""

    text: str
    files: dict[str, str]
    command: list[str]
    chemistry: ChemistryProtocol


def checksum(text: str) -> str:
    """Hash UTF-8 text as archived in a prepared job."""
    return hashlib.sha256(text.encode()).hexdigest()


def resolve_runtime(engine: Engine, entry: dict[str, object]) -> configured.Runtime:
    """Combine program requirements with one configured installation."""
    adapter = ENGINES[engine]
    runtime = configured.load(entry, engine, adapter.operations, adapter.dependencies)
    if (
        adapter.required_version is not None
        and runtime.version != adapter.required_version
    ):
        raise ValueError(f"PySCF pilot requires version {adapter.required_version}")
    return runtime


def read_runtime(engine: Engine, target: str) -> configured.Runtime:
    """Resolve the operator-selected installation for the target."""
    return resolve_runtime(engine, configured.entry_for(engine, target))


def probe_commands(
    engine: Engine, target: str
) -> tuple[CommandSpec, CommandSpec | None]:
    """Prepare runtime availability and version probes for explicit execution."""
    runtime = read_runtime(engine, target)
    probe = ENGINES[engine].version_probe
    return runtime.availability_probe(), runtime.resolve(probe, ()) if probe else None


def bounded_evidence(target: str) -> str | None:
    """Return target-specific evidence for the quick-search protocol."""
    value = configured.entry_for(Engine.CREST, target).get(crest.QUICK_EVIDENCE_KEY)
    return value if isinstance(value, str) and value.strip() else None


def capability(engine: Engine, target: str) -> dict[str, object]:
    """Report the installed runtime and separately declared smoke coverage."""
    runtime = read_runtime(engine, target)
    report = {
        "available": True,
        configured.OPERATIONS_KEY: runtime.operations,
        configured.VERSION_KEY: runtime.version,
        configured.SMOKE_EVIDENCE_KEY: runtime.evidence,
        "runtime": runtime.describe(),
        "version_evidence": "operator_reported",
    }
    if engine == Engine.CREST and (evidence := bounded_evidence(target)):
        report[crest.QUICK_EVIDENCE_KEY] = evidence
    return report


def capabilities(target: str) -> dict[str, dict[str, object]]:
    """Preserve the Environment catalog shape and actionable failure details."""
    report: dict[str, dict[str, object]] = {}
    for engine, adapter in ENGINES.items():
        try:
            report[engine] = capability(engine, target)
        except (OSError, ValueError) as error:
            report[engine] = {
                "available": False,
                configured.OPERATIONS_KEY: adapter.operations,
                "message": str(error),
                "reason": error.reason
                if isinstance(error, configured.RuntimeUnavailable)
                else configured.UNMET_PREREQUISITE,
            }
    return report


def prepare(request: ChemistryRequest, target: str, threads: int) -> JobInput:
    """Prepare science first, then resolve and freeze the target installation."""
    engine = request["engine"]
    calculation = base.Calculation.from_request(request, threads)
    spec = ENGINES[engine].prepare(calculation)
    runtime = read_runtime(engine, target)
    if calculation.crest_quick and not bounded_evidence(target):
        raise ValueError(
            "Bounded CREST requires target-specific quick-search smoke evidence"
        )
    if calculation.operation not in runtime.operations:
        raise ValueError("Operation is unavailable in the configured runtime")

    return resolve_job(request, spec, runtime)


def resolve_job(
    request: ChemistryRequest,
    spec: base.EngineJobSpec,
    runtime: configured.Runtime,
) -> JobInput:
    """Stage support files and project the reviewed command into the task schema."""
    files = {artifact.path: artifact.content for artifact in spec.artifacts}
    files.update(runtime.stage_files())
    files[metadata.OBSERVATION_SCRIPT_FILE] = metadata.OBSERVATION_SCRIPT
    command = list(runtime.resolve(spec.command, spec.environment, observe=True).argv())
    hashes = {name: checksum(value) for name, value in files.items()}
    chemistry = describe_protocol(
        request, runtime.version, spec.protocol, command, spec.input_text, hashes
    )
    chemistry.update(
        native_argv=list(spec.command.argv()),
        environment={item.name: item.value for item in spec.environment},
        runtime_installation=runtime.describe(),
    )
    return JobInput(spec.input_text, files, command, chemistry)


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


def verify_inputs(input_hash: str, hashes: dict[str, str], directory: Path) -> None:
    for name, expected in {execution.INPUT_FILE: input_hash, **hashes}.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Captured molecular input changed: {name}")
