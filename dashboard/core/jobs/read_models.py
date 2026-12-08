"""Route-specific dashboard reads that leave attempt hydration on demand."""

import json
from hashlib import sha256
from typing import TYPE_CHECKING, NotRequired, TypedDict

from dashboard.core import models
from dashboard.core.chemistry import calculations
from dashboard.core.jobs import workflow_results

if TYPE_CHECKING:
    from dashboard.core.jobs.tasks import Manager

REFERENCE_ID = "tfa"
SUMMARY_LIMIT = 5
PAGE_SIZE = 25


class StructureAttempt(TypedDict):
    id: str
    kind: str
    status: str
    artifacts: dict[str, str]


class WorkflowSummary(TypedDict):
    id: str
    candidate: str
    objective: str
    group_id: str | None
    finished: int
    accepted: int
    total: int
    target: str | None


class AcceptedResult(TypedDict):
    id: str
    candidate: str
    operation: str
    energy: float | None
    units: str | None


class JobsStatus(TypedDict):
    active: int
    revision: str


class Overview(TypedDict):
    mode: str
    candidate_count: int
    environment: str
    workflows: list[WorkflowSummary]
    accepted_results: list[AcceptedResult]


def workflow_summaries(
    manager: "Manager", limit: int, offset: int = 0
) -> list[WorkflowSummary]:
    # Read the newest attempt for each workflow leg from the same database snapshot.
    with manager.store.lock:
        rows = manager.store.db.execute(
            """
            WITH page AS (
                SELECT id, data, rowid FROM workflows ORDER BY rowid DESC LIMIT ? OFFSET ?
            )
            SELECT page.id, json_extract(page.data, '$.candidate'),
                   json_extract(page.data, '$.specification.objective'),
                   json_extract(page.data, '$.group_id'),
                   count(task.id),
                   sum(CASE WHEN json_extract(task.data, '$.status') NOT IN ('queued', 'running') THEN 1 ELSE 0 END),
                   sum(CASE WHEN json_extract(task.data, '$.scientific_result.accepted') = 1 THEN 1 ELSE 0 END),
                   min(json_extract(task.data, '$.target'))
            FROM page LEFT JOIN json_each(page.data, '$.attempts') AS leg
            LEFT JOIN tasks AS task ON task.id = json_extract(leg.value, '$[#-1]')
            GROUP BY page.id ORDER BY page.rowid DESC
            """,
            (limit, offset),
        ).fetchall()
    return [
        WorkflowSummary(
            id=identifier,
            candidate=candidate,
            objective=objective or calculations.Objective.FROZEN_INTERACTION,
            group_id=group_id,
            total=total,
            finished=finished,
            accepted=accepted,
            target=target,
        )
        for identifier, candidate, objective, group_id, total, finished, accepted, target in rows
    ]


def overview(manager: "Manager") -> Overview:
    return Overview(
        mode="live",
        candidate_count=len(manager.candidates) - 1,
        environment="PACE / Slurm" if manager.scheduler_enabled else "Local",
        workflows=workflow_summaries(manager, SUMMARY_LIMIT),
        accepted_results=recent_accepted(manager),
    )


def recent_accepted(manager: "Manager") -> list[AcceptedResult]:
    with manager.store.lock:
        rows = manager.store.db.execute(
            """
            SELECT id, json_extract(data, '$.candidate'), json_extract(data, '$.chemistry.operation'),
                   json_extract(data, '$.scientific_result.energy'),
                   json_extract(data, '$.scientific_result.energy_units')
            FROM tasks WHERE json_extract(data, '$.status') = 'succeeded'
                AND json_extract(data, '$.scientific_result.accepted') = 1
            ORDER BY rowid DESC LIMIT ?
            """,
            (SUMMARY_LIMIT,),
        ).fetchall()
    return [
        AcceptedResult(
            id=identifier,
            candidate=candidate,
            operation=operation or "calculation",
            energy=energy,
            units=units,
        )
        for identifier, candidate, operation, energy, units in rows
    ]


INDEX_DUPLICATE_FIELDS = frozenset({"cluster", "medoid_CID", "medoid_SMILES"})
DIAGRAM_ARTIFACT_SUFFIX = "-diagram.png"
ARTIFACT_PREFIX = "/api/artifacts/"
CandidateStatus = tuple[str, str, str, str, str, str | None]


def candidate_index(manager: "Manager") -> dict:
    return {
        "mode": "live",
        "candidates": [
            {
                **candidate,
                "fields": {
                    key: value
                    for key, value in candidate["fields"].items()
                    if key not in INDEX_DUPLICATE_FIELDS
                },
            }
            for identifier, candidate in manager.candidates.items()
            if identifier != REFERENCE_ID
        ],
        "reference": manager.candidates[REFERENCE_ID],
        "statuses": candidate_status(manager),
    }


def candidate_status(manager: "Manager") -> list[CandidateStatus]:
    # Retain the latest attempt, last success and any active action per system.
    with manager.store.lock:
        rows = manager.store.db.execute(
            """
            WITH actions AS (
                SELECT id, json_extract(data, '$.candidate') AS candidate,
                       json_extract(data, '$.kind') AS kind,
                       json_extract(data, '$.system') AS system,
                       json_extract(data, '$.status') AS status,
                       json_extract(data, '$.artifacts."diagram.png"') AS diagram,
                       rowid
                FROM tasks WHERE json_extract(data, '$.kind') IN ('diagram','prepare')
            ), ranked AS (
                SELECT *, row_number() OVER (
                    PARTITION BY candidate, kind, system ORDER BY rowid DESC
                ) AS latest, row_number() OVER (
                    PARTITION BY candidate, kind, system, status ORDER BY rowid DESC
                ) AS latest_status FROM actions
            )
            SELECT candidate, kind, system, status, id, diagram FROM ranked
            WHERE latest = 1 OR (latest_status = 1 AND status IN ('succeeded','queued','running'))
            ORDER BY rowid DESC
            """
        ).fetchall()
    return [
        (
            candidate,
            kind,
            system,
            status,
            identifier,
            compact_diagram(identifier, diagram),
        )
        for candidate, kind, system, status, identifier, diagram in rows
    ]


def compact_diagram(identifier: str, diagram: str | None) -> str | None:
    if diagram == ARTIFACT_PREFIX + identifier + DIAGRAM_ARTIFACT_SUFFIX:
        return ""
    return diagram


def candidate_history(manager: "Manager", candidate: str) -> list[models.TaskRecord]:
    with manager.store.lock:
        rows = manager.store.db.execute(
            """
            SELECT data FROM tasks
            WHERE json_extract(data, '$.candidate') = ?
               OR (? = 'tfa' AND json_extract(data, '$.artifacts."tfa.in"') IS NOT NULL)
            ORDER BY rowid DESC
            """,
            (candidate, candidate),
        ).fetchall()
    return [json.loads(row[0]) for row in rows]


def candidate_structure(manager: "Manager", candidate: str) -> list[StructureAttempt]:
    # Structure needs current artifacts only. Full attempt records belong to History.
    with manager.store.lock:
        rows = manager.store.db.execute(
            """
            SELECT id, CASE WHEN json_extract(data, '$.kind') = 'chemistry'
                           THEN 'optimized' ELSE json_extract(data, '$.kind') END,
                   json_extract(data, '$.status'), json_extract(data, '$.artifacts')
            FROM tasks
            WHERE json_extract(data, '$.status') = 'succeeded'
              AND (
                  json_extract(data, '$.kind') IN ('diagram', 'prepare')
                  OR (
                      json_extract(data, '$.chemistry.operation') = 'optimization'
                      AND json_extract(data, '$.scientific_result.accepted') = 1
                      AND json_extract(data, '$.scientific_result.geometry_converged') = 1
                  )
              )
              AND (json_extract(data, '$.candidate') = ?
                   OR (? = 'tfa' AND json_extract(data, '$.artifacts."tfa.in"') IS NOT NULL))
            ORDER BY rowid DESC
            """,
            (candidate, candidate),
        ).fetchall()
    selected: dict[str, StructureAttempt] = {}
    for identifier, kind, status, artifacts in rows:
        selected.setdefault(
            kind,
            {
                "id": identifier,
                "kind": kind,
                "status": status,
                "artifacts": json.loads(artifacts or "{}"),
            },
        )
    return list(selected.values())


class EngineCapability(calculations.Availability):
    implemented_operations: list[str]
    operations: NotRequired[list[str]]
    operation_status: NotRequired[dict[str, calculations.Availability]]
    version: NotRequired[str]
    smoke_evidence: NotRequired[str]
    bounded_search_smoke_evidence: NotRequired[str]
    bounded_search_status: NotRequired[calculations.Availability]
    runtimes: NotRequired[dict[str, dict[str, object]]]


class CalculationPreset(TypedDict):
    engine: str
    operation: str
    settings: dict[str, str | int]
    frozen_targets: list[str]
    implemented: bool
    availability: dict[str, calculations.Availability]


class Capabilities(TypedDict):
    calculation_presets: dict[str, CalculationPreset]
    calculation_catalog: dict[str, dict[str, EngineCapability]]
    queue: dict[str, object]


def capabilities(manager: "Manager") -> Capabilities:
    runtimes = manager.runtimes.availability()
    catalog = manager.calculation_catalog(runtimes)
    return {
        "calculation_presets": calculations.reported_presets(catalog),
        "calculation_catalog": catalog,
        "queue": {
            "settings": manager.settings,
            "runtimes": runtimes,
            "engines": manager.engine_capabilities(),
        },
    }


def job_page(manager: "Manager", offset: int, active: bool = False) -> list[dict]:
    # Project only the fields needed in the list. Inputs and logs stay on the attempt.
    sql = """
        SELECT id, json_extract(data, '$.candidate'), json_extract(data, '$.kind'),
               json_extract(data, '$.system'), json_extract(data, '$.status'),
               json_extract(data, '$.target'), json_extract(data, '$.scientific_result.accepted')
        FROM tasks
    """
    if active:
        sql += " WHERE json_extract(data, '$.status') IN ('queued', 'running')"
    with manager.store.lock:
        rows = manager.store.db.execute(
            sql + " ORDER BY rowid DESC LIMIT ? OFFSET ?", (PAGE_SIZE, offset)
        ).fetchall()
    return [
        {
            "id": id,
            "candidate": candidate,
            "kind": kind,
            "system": system,
            "status": status,
            "target": target,
            "accepted": None if accepted is None else bool(accepted),
        }
        for id, candidate, kind, system, status, target, accepted in rows
    ]


def ram_summaries(manager: "Manager", processes: int) -> list[dict]:
    with manager.store.lock:
        rows = manager.store.db.execute(
            """
            WITH estimates AS (
                SELECT id, json_extract(data, '$.candidate') AS candidate,
                       json_extract(data, '$.system') AS system,
                       json_extract(data, '$.created') AS created,
                       json_extract(data, '$.ram_estimate') AS ram,
                       row_number() OVER (
                           PARTITION BY json_extract(data, '$.candidate'), json_extract(data, '$.system')
                           ORDER BY rowid DESC
                       ) AS rank
                FROM tasks WHERE json_extract(data, '$.kind') = 'estimate_ram'
                    AND json_extract(data, '$.status') = 'succeeded'
                    AND json_extract(data, '$.processes') = ?
            )
            SELECT id, candidate, system, created, ram FROM estimates WHERE rank = 1
            """,
            (processes,),
        ).fetchall()
    return [
        {
            "id": identifier,
            "kind": "estimate_ram",
            "candidate": candidate,
            "system": system,
            "status": "succeeded",
            "created": created or "",
            "processes": processes,
            "artifacts": {},
            "ram_estimate": json.loads(ram) if ram else None,
        }
        for identifier, candidate, system, created, ram in rows
    ]


def jobs_status(manager: "Manager") -> JobsStatus:
    with manager.store.lock:
        rows = manager.store.db.execute(
            """
            SELECT id, json_extract(data, '$.status') FROM tasks
            WHERE json_extract(data, '$.status') IN ('queued', 'running')
            ORDER BY rowid
            """
        ).fetchall()
        latest = manager.store.db.execute(
            "SELECT id FROM tasks ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    version = sha256(json.dumps([latest, rows]).encode()).hexdigest()
    return {"active": len(rows), "revision": version}


def accepted_comparisons(manager: "Manager", candidate: str) -> list[dict]:
    # Resolve accepted results with the same compatibility rules as workflow detail.
    identifiers = manager.store.workflows(candidate)[:PAGE_SIZE]
    groups: dict[str, dict] = {}
    for identifier in identifiers:
        result = workflow_results.status(manager, identifier)
        for pose, methods in ({"": result["methods"]} | result["pose_groups"]).items():
            rows = comparison_rows(identifier, methods)
            if not rows:
                continue
            key = comparison_key(result, identifier, pose)
            group = groups.setdefault(
                key,
                {
                    "key": key,
                    "source": result["system_source"],
                    "system": result["system"],
                    "objective": result["objective"],
                    "geometry_hash": result["geometry_hash"],
                    "spins": result["spins"],
                    "pose": pose,
                    "rows": [],
                },
            )
            group["rows"].extend(rows)
    return list(groups.values())


def comparison_key(result: dict, identifier: str, pose: str) -> str:
    if result["objective"] != calculations.Objective.FROZEN_INTERACTION:
        return f"{identifier}/{pose}"
    # Frozen protocols use gas phase and exactly one ordered complex and partition.
    provenance = result.get("starting_pose") or {}
    hashes = provenance.get("geometry_hashes")
    if not hashes:
        return identifier
    condition = [result["system_source"], result["objective"], hashes, result["spins"]]
    return sha256(json.dumps(condition, sort_keys=True).encode()).hexdigest()


def comparison_rows(identifier: str, methods: list[dict]) -> list[dict]:
    return [
        {
            "id": f"{identifier}/{method['preset']}",
            "workflow": identifier,
            "preset": method["preset"],
            "energy": method["energy_kcal_mol"],
            "wall": method["wall_seconds"],
            "cpu": method["cpu_hours"],
        }
        for method in methods
        if method["energy_kcal_mol"] is not None
    ]
