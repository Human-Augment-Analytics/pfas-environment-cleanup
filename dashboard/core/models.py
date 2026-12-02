"""Persisted execution records; existing task JSON remains backwards compatible."""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from dashboard.core.chemistry.engine_models import (
    ChemistryProtocol,
    ChemistryRequest,
    ScientificResult,
)


class SchedulerSettings(TypedDict, total=False):
    partition: str
    account: str
    qos: str
    walltime_hours: int
    memory_mode: Literal["manual", "estimate"]
    headroom_percent: float


class Resources(TypedDict):
    cpus: int
    memory_bytes: int
    timeout: float | None
    hard_memory_limit: bool


class SchedulerRecord(TypedDict):
    token: str
    job_id: str | None
    state: str
    reason: str
    directory: str
    submitted: str
    command: list[str]


class ChainEvent(TypedDict):
    timestamp: str
    action: str
    error: str
    detail: str
    outcome: str
    enabled: bool
    paused: bool
    active_task_id: str | None
    dispatcher: SchedulerRecord | None


class ChainState(TypedDict):
    enabled: bool
    paused: bool
    active_task_id: str | None
    dispatcher: SchedulerRecord | None
    last_attempt: str | None
    error: str
    events: list[ChainEvent]


class ChainUpdate(TypedDict, total=False):
    enabled: bool
    paused: bool
    active_task_id: str | None
    dispatcher: SchedulerRecord | None
    last_attempt: str | None
    error: str
    events: list[ChainEvent]


class MemoryUsage(TypedDict):
    current_memory_bytes: int
    peak_memory_bytes: int
    measurement: str


class RAMValue(TypedDict):
    value: str
    unit: str
    bytes: float


class RAMReport(TypedDict):
    per_process: RAMValue | None
    total: RAMValue | None


class Evidence(TypedDict):
    job_done: bool
    scf_converged: bool
    relaxation_completed: bool
    confirmed: bool
    energy_ry: float | None
    provisional: bool


class TaskResult(TypedDict, total=False):
    scientific_result: ScientificResult
    status: str
    exit_code: int | None
    error: str
    started: str
    ended: str
    evidence: Evidence
    ram_estimate: RAMReport
    usage: MemoryUsage
    command: list[str]


class TaskRecord(TypedDict):
    chemistry: NotRequired[ChemistryProtocol]
    scientific_result: NotRequired[ScientificResult]
    id: str
    continuation_policy: NotRequired[ContinuationPolicy]
    continuation_parent: NotRequired[str]
    continuation_error: NotRequired[str]
    source: NotRequired[dict[str, str]]
    owner: NotRequired[str]
    chain_dispatchers: NotRequired[list[SchedulerRecord]]
    kind: str
    candidate: str
    system: str
    processes: int
    status: str
    runtime: str
    resources: Resources
    timeout: float | None
    command: list[str]
    image_hash: str | None
    input_hash: str
    calculation: NotRequired[dict]
    measurement_descriptor: NotRequired[dict]
    runtime_signature: NotRequired[str]
    runtime_evidence: NotRequired[str]
    resolved_settings: NotRequired[dict[str, str | int]]
    settings_hash: NotRequired[str]
    source_hash: str
    pseudopotentials: dict[str, str]
    artifacts: dict[str, str]
    target: NotRequired[str]
    batch_id: NotRequired[str | None]
    scheduler: NotRequired[SchedulerRecord]
    scheduler_settings: NotRequired[SchedulerSettings]
    created: NotRequired[str]
    position: NotRequired[int | None]
    version: NotRequired[str]
    executed_input_hash: NotRequired[str]
    geometries: NotRequired[dict]
    elapsed_seconds: NotRequired[float]
    stdout_tail: NotRequired[str]
    stderr_tail: NotRequired[str]
    stop_requested: NotRequired[bool]
    exit_code: NotRequired[int | None]
    error: NotRequired[str]
    ended: NotRequired[str | None]
    started: NotRequired[str | None]
    evidence: NotRequired[Evidence]
    ram_estimate: NotRequired[RAMReport]
    usage: NotRequired[MemoryUsage]


class ContinuationPolicy(TypedDict):
    remaining: int
    pipeline_hash: str


class CandidateRecord(TypedDict):
    id: str
    cid: str
    smiles: str
    fields: dict[str, str]


class BatchReviewRequest(TypedDict, total=False):
    estimate_systems: list[str] | None
    estimate_processes: list[int] | None
    candidates: list[str]
    kind: str
    system: str
    runtime: str
    processes: int
    memory_gib: float
    timeout: float | None
    retry: bool
    rerun_completed: bool
    target: str
    issue_tokens: bool
    scheduler: SchedulerSettings | None
    id: str
    expected: list[dict]
    image_hash: str | None


class RuntimeCapability(TypedDict):
    available: bool
    hard_memory_limit: bool
    parallel: bool
    message: NotRequired[str]


class ExecutionContext(TypedDict):
    mode: str
    allocation: str | None


class RuntimeAvailability(TypedDict):
    native: RuntimeCapability
    apptainer: RuntimeCapability
    execution: ExecutionContext


class SlurmExportRequest(TypedDict, total=False):
    candidates: list[str]
    include_tfa: bool
    processes: int
    memory_gib: float
    memory_mode: str
    headroom_percent: float
    walltime_hours: int
    partition: str
    account: str
    qos: str


class TaskRequest(TypedDict):
    chemistry: NotRequired[ChemistryRequest | None]
    kind: str
    candidate: str
    system: str
    processes: int
    target: str
    timeout: float | None
    expected_hash: str | None
    runtime: str
    memory_gib: float
    batch_id: str | None
    position: int | None
    checked_preflight: bool
    expected_pseudos: dict[str, str] | None
    input_id: str | None
    preview_id: str | None
    scheduler: SchedulerSettings | None
