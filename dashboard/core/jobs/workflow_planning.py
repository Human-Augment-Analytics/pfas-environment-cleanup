"""Resolve reviewed engine inputs from starting or accepted geometries."""

from dataclasses import asdict, replace
from typing import TYPE_CHECKING

from dashboard.core import execution, models
from dashboard.core.chemistry import (
    calculations,
    engine_results,
    engines,
    interaction,
    starting_pose,
    xyz,
)
from dashboard.core.chemistry.engine_models import ChemistryRequest, Engine, Operation
from dashboard.core.jobs import measurements, workflow_models
from dashboard.core.jobs.workflow_models import (
    Method,
    Phase,
    PlannedLeg,
    Review,
    Specification,
)
from dashboard.core.runtimes.cpu import compute_cpus

if TYPE_CHECKING:
    from dashboard.core.jobs.tasks import Manager

CANDIDATE_SYSTEM = "candidate"


def geometries(
    specification: Specification,
) -> tuple[dict[str, xyz.Geometry], dict[str, interaction.Spin]]:
    source = specification.source
    if (
        source
        in (
            workflow_models.SystemSource.CANDIDATE_TFA,
            workflow_models.SystemSource.CUSTOM,
        )
        and not specification.xyz
    ):
        raise ValueError("Prepare or supply explicit starting coordinates")
    if source == workflow_models.SystemSource.PF4 and specification.xyz is not None:
        raise ValueError("PF4 replay uses the bundled benchmark coordinates")
    if specification.xyz is None:
        text, host, guest, spins = interaction.pf4_input()
    else:
        text, host, guest, spins = (
            specification.xyz,
            specification.host,
            specification.guest,
            specification.spins,
        )
    return interaction.split_complex(text, host, guest, spins), spins


def resolve(
    method: Method, operation: Operation = Operation.SINGLE_POINT
) -> tuple[Engine, dict]:
    if operation == Operation.ENSEMBLE_SEARCH:
        if (
            method.preset != calculations.CREST_PRESET
            or method.target != execution.ExecutionMode.LOCAL
            or method.settings
        ):
            raise ValueError("Bounded searches use the local CREST preset")
        return Engine.CREST, dict(engines.CREST.QUICK_SETTINGS)
    if operation == Operation.OPTIMIZATION and method.preset != calculations.XTB_PRESET:
        raise ValueError("Workflow optimization requires the local xTB preset")
    preset = calculations.PRESETS.get(method.preset)
    if preset is None or method.target not in preset.frozen_targets:
        raise ValueError(
            f"{method.preset} has no verified frozen protocol for {method.target}"
        )
    engine = Engine(preset.engine)
    if method.settings.keys() - {"max_cycles"} or (
        method.settings and engine != Engine.PYSCF
    ):
        raise ValueError("Only PySCF max_cycles is editable in frozen workflows")
    if (
        "max_cycles" in method.settings
        and not 1 <= method.settings["max_cycles"] <= 500
    ):
        raise ValueError("PySCF max_cycles must be between 1 and 500")
    return engine, {**preset.settings, **method.settings}


def request_for(
    candidate: str,
    method: Method,
    geometry: xyz.Geometry,
    spin: interaction.Spin,
    operation: Operation,
) -> models.TaskRequest:
    engine, settings = resolve(method, operation)
    chemistry = ChemistryRequest(
        engine=engine,
        operation=operation,
        xyz=geometry.xyz,
        charge=spin.charge,
        multiplicity=spin.multiplicity,
    )
    if operation == Operation.ENSEMBLE_SEARCH:
        chemistry["crest_quick"] = True
    if engine == Engine.PYSCF:
        chemistry["max_cycles"] = settings["max_cycles"]
    return models.TaskRequest(
        chemistry=chemistry,
        kind=execution.TaskKind.CHEMISTRY,
        candidate=candidate,
        system=CANDIDATE_SYSTEM,
        processes=method.cpus,
        target=method.target,
        timeout=method.timeout,
        expected_hash=None,
        runtime=execution.Runtime.APPTAINER
        if engines.read_runtime(engine, method.target).image is not None
        else execution.Runtime.NATIVE,
        memory_gib=method.memory_gib,
        batch_id=None,
        position=None,
        checked_preflight=False,
        expected_pseudos=None,
        input_id=None,
        preview_id=None,
        scheduler=None,
    )


def describe_attempt(
    request: models.TaskRequest, chemistry: dict, geometry: xyz.Geometry, settings: dict
) -> dict:
    descriptor = {
        "engine": chemistry["engine"],
        "version": chemistry["version"],
        "operation": chemistry["operation"],
        "settings": settings,
        "atoms": len(geometry.elements),
        "elements": sorted(geometry.elements),
        "electrons": sum(xyz.ELEMENTS.index(item) + 1 for item in geometry.elements)
        - chemistry["charge"],
        "multiplicity": chemistry["multiplicity"],
        "hardware": measurements.hardware_class(),
        "target": request["target"],
        "ranks": 1,
        "threads": request["processes"],
    }
    return {**descriptor, "signature": measurements.signature(descriptor)}


def plan_leg(
    manager: "Manager",
    specification: Specification,
    method: Method,
    geometry: xyz.Geometry,
    spin: interaction.Spin,
    key: str,
    operation: Operation,
) -> PlannedLeg:
    request = manager.normalize_request(
        request_for(specification.candidate, method, geometry, spin, operation)
    )
    if request["target"] == execution.ExecutionMode.LOCAL and method.cpus > len(
        compute_cpus()
    ):
        raise ValueError("Job CPU count exceeds local compute capacity")
    preview = manager.molecular_preview(
        request, issue_token=False, validate_review=False
    )
    capture_protocol(preview, specification.objective, method, request, operation)
    descriptor = describe_attempt(
        request, preview["chemistry"], geometry, preview["resolved_settings"]
    )
    return {
        "key": key,
        "request": request,
        "preview": preview,
        "descriptor": descriptor,
    }


def capture_protocol(
    preview: dict,
    objective: calculations.Objective,
    method: Method,
    request: models.TaskRequest,
    operation: Operation,
) -> None:
    engine, settings = resolve(method, operation)
    runtime = engines.read_runtime(engine, request["target"])
    evidence = runtime.evidence
    if operation == Operation.ENSEMBLE_SEARCH:
        evidence = engines.bounded_evidence(request["target"])
    settings_hash = measurements.signature(settings)
    preview.update(
        runtime_evidence=evidence,
        runtime_signature=measurements.runtime_signature(runtime),
        resolved_settings=settings,
        settings_hash=settings_hash,
    )
    preview["calculation"] = asdict(
        calculations.Calculation(
            objective,
            engine,
            operation,
            calculations.ScientificProtocol(
                method.preset, settings, settings_hash, preview["input_hash"]
            ),
            calculations.ExecutionEnvironment(
                request["target"],
                request["runtime"],
                runtime.version,
                evidence,
                preview["resources"],
            ),
        )
    )


def plan(
    manager: "Manager", specification: Specification, workflow_id: str | None
) -> Review:
    validate_methods(specification)
    groups, spins = plan_geometries(manager, specification)
    keys = unsuccessful(manager, workflow_id) if workflow_id else None
    legs = plan_inputs(manager, specification, groups, spins, keys)
    parents = {}
    if workflow_id:
        existing = workflow_models.require_workflow(manager.store, workflow_id)[
            "attempts"
        ]
        parents = {leg["key"]: existing[leg["key"]][-1] for leg in legs}
        validate_retry_protocols(manager, legs, parents)
    hashes = {
        group: interaction.geometry_identity(frames[workflow_models.COMPLEX_LEG])
        for group, frames in groups.items()
    }
    return Review(
        specification, workflow_id, legs, next(iter(hashes.values())), parents, hashes
    )


def validate_methods(specification: Specification) -> None:
    methods = specification.methods
    if specification.objective == calculations.Objective.CONFORMER_SEARCH:
        if methods:
            raise ValueError("A conformer search uses only its preparation settings")
        return
    if not methods or len({method.preset for method in methods}) != len(methods):
        raise ValueError("Select at least one method and each preset at most once")
    if (
        specification.objective == calculations.Objective.POSE_SCREEN
        and len(methods) != 1
    ):
        raise ValueError(
            "Select one energy method for each pose screening or refinement stage"
        )
    for method in methods:
        resolve(method)


def preparation_operation(specification: Specification) -> Operation:
    if specification.objective == calculations.Objective.CONFORMER_SEARCH:
        return Operation.ENSEMBLE_SEARCH
    return Operation.OPTIMIZATION


def preparation_method(specification: Specification, operation: Operation) -> Method:
    if operation == Operation.ENSEMBLE_SEARCH:
        method = specification.preparation or Method(calculations.CREST_PRESET)
        if (
            method.timeout is not None
            and method.timeout > workflow_models.MAX_CONFORMER_SECONDS
        ):
            raise ValueError(
                f"Bounded CREST timeout must be at most {workflow_models.MAX_CONFORMER_SECONDS} seconds"
            )
        return replace(
            method, timeout=method.timeout or workflow_models.MAX_CONFORMER_SECONDS
        )
    return specification.preparation or Method(calculations.XTB_PRESET)


def plan_inputs(
    manager: "Manager",
    specification: Specification,
    groups: dict[str, dict[str, xyz.Geometry]],
    spins: dict[str, interaction.Spin],
    keys: set[str] | None,
) -> list[PlannedLeg]:
    operation = Operation.SINGLE_POINT
    methods = specification.methods
    if specification.phase == Phase.PREPARATION:
        operation = preparation_operation(specification)
        methods = [preparation_method(specification, operation)]
    planned = []
    for group, frames in groups.items():
        for index, method in enumerate(methods):
            for leg, frame in frames.items():
                key = workflow_models.leg_key(group, index, leg)
                if keys is None or key in keys:
                    planned.append(
                        plan_leg(
                            manager,
                            specification,
                            method,
                            frame,
                            spins[leg],
                            key,
                            operation,
                        )
                    )
    return planned


def plan_geometries(
    manager: "Manager", specification: Specification
) -> tuple[dict[str, dict[str, xyz.Geometry]], dict[str, interaction.Spin]]:
    if specification.objective == calculations.Objective.CONFORMER_SEARCH:
        frames = xyz.ensemble(specification.xyz or "")
        spin = specification.spins.get(workflow_models.COMPLEX_LEG)
        if len(frames) != 1 or spin is None:
            raise ValueError(
                "Bounded CREST requires one XYZ and its charge and multiplicity"
            )
        xyz.validate_spin(frames[0], spin.charge, spin.multiplicity)
        return {"": {workflow_models.COMPLEX_LEG: frames[0]}}, {
            workflow_models.COMPLEX_LEG: spin
        }
    frames, spins = geometries(specification)
    if specification.source == workflow_models.SystemSource.CANDIDATE_TFA:
        verify_starting_pose(manager, specification, frames)
    if specification.source in (
        workflow_models.SystemSource.CANDIDATE_TFA,
        workflow_models.SystemSource.CUSTOM,
    ):
        interaction.validate_fragment_spacing(frames["host"], frames["guest"])
    if specification.parent:
        return optimized_geometries(manager, specification, frames, spins), spins
    if specification.objective != calculations.Objective.POSE_SCREEN:
        return {"": frames}, spins
    return seeded_poses(specification, frames[workflow_models.COMPLEX_LEG]), spins


def verify_starting_pose(
    manager: "Manager", specification: Specification, frames: dict[str, xyz.Geometry]
) -> None:
    provenance = (specification.provenance or {}).copy()
    identifier = provenance.pop("receipt_id", "")
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("Starting pose receipt is required")
    receipt = manager.store.metadata(starting_pose.POSE_RECEIPT_PREFIX + identifier, {})
    hashes = {
        leg: interaction.geometry_identity(frame) for leg, frame in frames.items()
    }
    if (
        not receipt
        or provenance != receipt["provenance"]
        or specification.candidate != provenance.get("candidate")
        or hashes != provenance.get("geometry_hashes")
        or specification.host != receipt["host"]
        or specification.guest != receipt["guest"]
        or any(
            spin.charge != receipt["spins"][leg]["charge"]
            for leg, spin in specification.spins.items()
        )
    ):
        raise ValueError("Starting pose differs from preparation; prepare it again")


def seeded_poses(
    specification: Specification, source: xyz.Geometry
) -> dict[str, dict[str, xyz.Geometry]]:
    placements = [source.xyz, *specification.placements]
    if (
        specification.xyz is None
        or not 2 <= len(placements) <= workflow_models.MAX_SEEDED_POSES
    ):
        raise ValueError(
            f"Supply two to {workflow_models.MAX_SEEDED_POSES} starting placements of the same custom mapped complex"
        )
    seeds = {}
    for index, placement in enumerate(placements, start=1):
        frames = xyz.ensemble(placement)
        if len(frames) != 1 or frames[0].elements != source.elements:
            raise ValueError(
                "Every pose must share the starting geometry's ordered element list"
            )
        if specification.source == workflow_models.SystemSource.CUSTOM:
            host = interaction.fragment(frames[0], specification.host, "host")
            guest = interaction.fragment(frames[0], specification.guest, "guest")
            interaction.validate_fragment_spacing(host, guest)
        seeds[f"pose-{index}"] = {workflow_models.COMPLEX_LEG: frames[0]}
    return seeds


def accepted_coordinate(manager: "Manager", task_id: str) -> xyz.Geometry | None:
    task = manager.store.get(task_id)
    if interaction.accepted_hartree(task) is None:
        return None
    if task["chemistry"]["operation"] != Operation.OPTIMIZATION:
        raise ValueError("Expected a converged optimization")
    directory = manager.config.artifacts / task_id
    output = directory / engine_results.OPTIMIZED_FILES[task["chemistry"]["engine"]]
    frames = engine_results.read_coordinates(
        output, engine_results.source_geometry(directory)
    )
    if (
        len(frames) != 1
        or task.get("scientific_result", {}).get("geometry_converged") is not True
    ):
        raise ValueError("Optimization must yield one converged final geometry")
    return frames[0]


def optimized_geometries(
    manager: "Manager",
    specification: Specification,
    starting: dict[str, xyz.Geometry],
    spins: dict[str, interaction.Spin],
) -> dict[str, dict[str, xyz.Geometry]]:
    parent_id = specification.parent
    if parent_id is None:
        raise ValueError("Dependent workflow requires a parent")
    parent = workflow_models.require_workflow(manager.store, parent_id)
    if specification.phase == Phase.REFINEMENT:
        return screened_poses(manager, specification, spins, parent["attempts"])
    tasks = parent["attempts"]
    if specification.objective == calculations.Objective.RELAXED_BINDING:
        frames = {
            leg: accepted_coordinate(
                manager, tasks[workflow_models.leg_key("", 0, leg)][-1]
            )
            for leg in starting
        }
        if any(frame is None for frame in frames.values()):
            raise ValueError("All three independent optimizations must be accepted")
        return {"": {leg: frame for leg, frame in frames.items() if frame is not None}}
    return optimized_poses(manager, specification, spins, tasks)


def screened_poses(
    manager: "Manager",
    specification: Specification,
    spins: dict[str, interaction.Spin],
    attempts: dict[str, list[str]],
) -> dict[str, dict[str, xyz.Geometry]]:
    groups = {}
    for pose in specification.selected_poses:
        key = workflow_models.leg_key(pose, 0, workflow_models.COMPLEX_LEG)
        task = manager.store.get(attempts[key][-1])
        directory = manager.config.artifacts / task["id"]
        # Use the exact snapshot that produced the screening energy.
        engines.verify_inputs(
            task["input_hash"], task["chemistry"]["file_hashes"], directory
        )
        source = engine_results.source_geometry(directory).read_text()
        groups[pose] = interaction.split_complex(
            source, specification.host, specification.guest, spins
        )
    return groups


def optimized_poses(
    manager: "Manager",
    specification: Specification,
    spins: dict[str, interaction.Spin],
    tasks: dict[str, list[str]],
) -> dict[str, dict[str, xyz.Geometry]]:
    groups = {}
    for key, ids in tasks.items():
        pose, _, _ = key.split("/")
        if specification.selected_poses and pose not in specification.selected_poses:
            continue
        frame = accepted_coordinate(manager, ids[-1])
        if frame is not None:
            groups[pose] = interaction.split_complex(
                frame.xyz, specification.host, specification.guest, spins
            )
    if not groups:
        raise ValueError("No accepted pose geometry is available")
    return groups


def validate_retry_protocols(
    manager: "Manager", legs: list[PlannedLeg], parents: dict[str, str]
) -> None:
    for leg in legs:
        previous = manager.store.get(parents[leg["key"]])
        for identity_key in (
            "settings_hash",
            "runtime_signature",
            "source_hash",
            "input_hash",
        ):
            if previous.get(identity_key) != leg["preview"][identity_key]:
                raise ValueError(
                    "Retry requires the original geometry, scientific protocol and runtime; start a new workflow"
                )


def unsuccessful(manager: "Manager", id: str) -> set[str]:
    workflow = workflow_models.require_workflow(manager.store, id)
    tasks = {
        key: manager.store.get(ids[-1]) for key, ids in workflow["attempts"].items()
    }
    keys = {
        key
        for key, task in tasks.items()
        if not measurements.measurement_accepted(task)
        and task["status"] not in execution.ACTIVE_TASK_STATUSES
    }
    if not keys:
        raise ValueError("There are no unsuccessful terminal legs to retry")
    return keys
