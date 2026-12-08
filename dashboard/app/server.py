import subprocess
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from typing import cast
from urllib.parse import urlparse

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.datastructures import Default
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from starlette.middleware.gzip import GZipMiddleware

from dashboard.core import candidates as candidate_data
from dashboard.core import config as configuration
from dashboard.core import execution, models
from dashboard.core.chemistry import (
    calculations,
    geometry,
    interaction,
    optimization,
    starting_pose,
)
from dashboard.core.chemistry.engine_models import Engine, Operation
from dashboard.core.config import Config
from dashboard.core.jobs import (
    continuation,
    read_models,
    workflow_groups,
    workflow_models,
    workflow_results,
    workflows,
)
from dashboard.core.jobs.processes import tail
from dashboard.core.jobs.tasks import Manager


class MolecularAction(BaseModel):
    engine: Engine
    operation: Operation
    xyz: str
    charge: StrictInt
    multiplicity: StrictInt


class Action(BaseModel):
    chemistry: MolecularAction | None = None
    kind: str
    candidate: str
    system: str = "candidate"
    processes: StrictInt = 1
    target: str = "local"
    timeout: float | None = None
    expected_hash: str | None = None
    input_id: str | None = None
    preview_id: str | None = None
    expected_pseudos: dict[str, str] | None = None
    runtime: str = "native"
    memory_gib: float = 4
    scheduler: models.SchedulerSettings | None = None


class BatchAction(BaseModel):
    target: str = "local"
    candidates: list[str]
    kind: str
    system: str = "candidate"
    runtime: str = "native"
    processes: StrictInt = 1
    memory_gib: float = 4
    scheduler: models.SchedulerSettings | None = None
    estimate_processes: list[StrictInt] | None = None
    estimate_systems: list[str] | None = None
    timeout: float | None = None
    retry: bool = False
    rerun_completed: bool = False
    id: str | None = None
    image_hash: str | None = None
    expected: list[dict] = Field(default_factory=list)


class QueueSettings(BaseModel):
    paused: bool | None = None
    concurrency: StrictInt | None = None
    cpus: StrictInt | None = None
    memory_bytes: StrictInt | None = None


class ChainSettings(BaseModel):
    enabled: bool | None = None
    paused: bool | None = None


class ContinuationSettings(BaseModel):
    limit: StrictInt = Field(ge=0, le=continuation.MAX_CONTINUATIONS)


class QueueOrder(BaseModel):
    ids: list[str]
    expected: list[str]


class DispatcherRejection(BaseModel):
    token: str


class SlurmExport(BaseModel):
    candidates: list[str]
    include_tfa: bool = False
    processes: StrictInt = 8
    memory_gib: float = 16
    memory_mode: str = "estimate"
    headroom_percent: float = 50
    walltime_hours: StrictInt = 18
    partition: str = "ice-cpu"
    account: str = "coc"
    qos: str = "coc-ice"
    expected: dict | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    manager = app.state.manager
    manager.start()
    try:
        yield
    finally:
        manager.close()


async def same_origin(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if request.headers.get("sec-fetch-site") == "cross-site" or (
            origin and urlparse(origin).netloc != request.headers.get("host")
        ):
            return JSONResponse({"detail": "Same-origin actions only"}, status_code=403)
    return await call_next(request)


def data(request: Request) -> dict:
    manager = manager_for(request)
    return manager.data()


def preview(action: Action, request: Request) -> dict:
    manager = manager_for(request)
    if action.kind == execution.TaskKind.CHEMISTRY:
        request_data = cast(
            models.TaskRequest,
            action.model_dump()
            | {"batch_id": None, "position": None, "checked_preflight": False},
        )
        return checked(lambda: manager.preview_molecular_action(request_data))
    return checked(
        lambda: manager.preview(
            action.candidate,
            action.system,
            action.processes,
            action.target,
            action.runtime,
            action.input_id,
            action.kind,
            scheduler=action.scheduler,
            memory_gib=action.memory_gib,
            timeout=action.timeout,
        )
    )


def queue(action: Action, request: Request) -> dict:
    manager = manager_for(request)
    return checked(lambda: manager.queue(**action.model_dump()))


def batch_preview(action: BatchAction, request: Request) -> dict:
    manager = manager_for(request)
    review = checked(lambda: manager.batches.review(**action.model_dump()))
    # Bulk review has no geometry viewer; keep coordinates in single-job previews.
    review["entries"] = [
        {key: value for key, value in entry.items() if key != "geometry"}
        for entry in review["entries"]
    ]
    return review


def batch_submit(action: BatchAction, request: Request) -> dict:
    manager = manager_for(request)
    return checked(lambda: manager.batches.submit(action.model_dump()))


def slurm_preview(action: SlurmExport, request: Request) -> dict:
    manager = manager_for(request)
    from dashboard.core.slurm.export import review

    return checked(lambda: review(manager, **action.model_dump(exclude={"expected"})))


def slurm_export(action: SlurmExport, request: Request) -> Response:
    manager = manager_for(request)
    from dashboard.core.slurm.export import bundle

    content = checked(lambda: bundle(manager, **action.model_dump()))
    return Response(
        content,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="pfas-slurm-batch.zip"'},
    )


def queue_view(request: Request) -> dict:
    manager = manager_for(request)
    return manager.queue_data()


def queue_settings(settings: QueueSettings, request: Request) -> dict:
    manager = manager_for(request)
    return checked(lambda: manager.configure(settings.model_dump(exclude_none=True)))


def queue_clear(request: Request) -> dict:
    manager = manager_for(request)
    return manager.clear_queue()


def chain_settings(settings: ChainSettings, request: Request) -> models.ChainState:
    manager = manager_for(request)
    return checked(
        lambda: manager.chain.configure(**settings.model_dump(exclude_none=True))
    )


def chain_recover(request: Request) -> models.ChainState:
    return checked(lambda: manager_for(request).chain.recover())


def queue_order(order: QueueOrder, request: Request) -> list[str]:
    store = manager_for(request).store
    return checked(lambda: store.reorder(order.ids, order.expected))


def queue_remove(id: str, request: Request) -> None:
    return checked(lambda: manager_for(request).remove_waiting(id))


def dispatcher_rejected(
    action: DispatcherRejection, request: Request
) -> models.ChainState:
    chain = manager_for(request).chain
    return checked(lambda: chain.mark_dispatcher_rejected(action.token))


def batch_cancel(id: str, request: Request) -> dict[str, str]:
    manager = manager_for(request)
    with manager.guard:
        batch = manager.store.batch(id)
        if not batch:
            raise HTTPException(404, "Unknown batch")
        for task_id in batch["task_ids"]:
            manager.cancel_task(task_id)
    return {"status": "stop requested"}


def batch_retry(id: str, request: Request) -> dict:
    manager = manager_for(request)
    return checked(lambda: manager.batches.retry(id))


def task_logs(id: str, request: Request) -> dict[str, str]:
    manager = manager_for(request)
    return checked(
        lambda: {
            name: tail(
                manager.config.artifacts / manager.store.get(id)["id"] / (name + ".log")
            )
            for name in ("entrypoint", "stdout", "stderr")
        }
    )


def bulk(request: Request) -> list[dict]:
    manager = manager_for(request)
    successful = {
        t["candidate"]
        for t in manager.store.tasks()
        if t["kind"] == "diagram"
        and t["status"] == "succeeded"
        and (diagram_path := manager.store.artifact(t["id"] + "-diagram.png"))
        and Path(diagram_path).exists()
    }
    return [
        manager.queue("diagram", c)
        for c in manager.candidates
        if c != "tfa" and c not in successful
    ]


def stop(id: str, request: Request) -> None:
    manager = manager_for(request)
    return checked(lambda: manager.cancel_task(id))


def mark_rejected(id: str, request: Request) -> None:
    manager = manager_for(request)
    return checked(lambda: manager.scheduler.mark_rejected(manager.store.get(id)))


def artifact(id: str, request: Request) -> FileResponse:
    manager = manager_for(request)
    path = manager.store.artifact(id)
    if not path or not Path(path).is_file():
        raise HTTPException(404)
    headers = (
        {"Cache-Control": "private, max-age=31536000, immutable"}
        if Path(path).name == "diagram.png"
        else None
    )
    return FileResponse(path, headers=headers)


def task_optimization(id: str, request: Request) -> optimization.Report:
    manager = manager_for(request)
    task = checked(lambda: manager.store.get(id))
    if task["kind"] != execution.TaskKind.QE:
        raise HTTPException(400, "Optimization statistics require a QE task")
    return checked(lambda: optimization.report(manager.config.artifacts / task["id"]))


def task_continuation(
    id: str, body: ContinuationSettings, request: Request
) -> models.TaskRecord:
    return checked(lambda: continuation.configure(manager_for(request), id, body.limit))


class WorkflowMethod(BaseModel):
    preset: str
    target: str = execution.ExecutionMode.LOCAL
    cpus: StrictInt = 1
    memory_gib: float = 4
    timeout: float | None = None
    settings: dict[str, StrictInt] = Field(default_factory=dict)


class WorkflowSpin(BaseModel):
    charge: StrictInt
    multiplicity: StrictInt


class StartingPoseAction(BaseModel):
    candidate: str
    anion: bool = False
    guest: str | None = None


def prepare_starting_pose(action: StartingPoseAction, request: Request) -> dict:
    return checked(
        lambda: starting_pose.prepare(
            manager_for(request), action.candidate, action.guest, action.anion
        )
    )


class WorkflowAction(BaseModel):
    candidate: str
    methods: list[WorkflowMethod]
    source: workflow_models.SystemSource | None = None
    provenance: dict | None = None
    xyz: str | None = None
    host: list[StrictInt] = Field(default_factory=list)
    guest: list[StrictInt] = Field(default_factory=list)
    spins: dict[str, WorkflowSpin] = Field(default_factory=dict)
    objective: calculations.Objective = workflow_models.ENERGY_DEFINITION
    placements: list[str] = Field(default_factory=list)
    preparation: WorkflowMethod | None = None


class WorkflowAdvance(BaseModel):
    refinement: WorkflowMethod | None = None
    poses: list[str] = Field(default_factory=list)


class WorkflowSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preview_id: str


class WorkflowRetry(BaseModel):
    methods: list[WorkflowMethod] | None = None
    preparation: WorkflowMethod | None = None


def workflow_specification(action: WorkflowAction) -> workflow_models.Specification:
    objective = action.objective
    if objective == calculations.Objective.BINDING_FREE_ENERGY:
        raise HTTPException(
            400, "Binding free energy is available as a published reference"
        )
    phase = (
        workflow_models.Phase.ENERGY
        if objective == workflow_models.ENERGY_DEFINITION
        else workflow_models.Phase.PREPARATION
    )
    return workflow_models.Specification(
        **action.model_dump(exclude={"methods", "spins", "preparation", "objective"}),
        objective=objective,
        phase=phase,
        preparation=workflow_models.Method(**action.preparation.model_dump())
        if action.preparation
        else None,
        methods=[
            workflow_models.Method(**method.model_dump()) for method in action.methods
        ],
        spins={
            leg: interaction.Spin(**spin.model_dump())
            for leg, spin in action.spins.items()
        },
    )


def workflow_group_status(id: str, request: Request) -> Response:
    identifiers = manager_for(request).store.workflow_group(id)
    if identifiers is None:
        raise HTTPException(404, "Unknown workflow group")
    return conditional(request, {"group_id": id, "workflows": identifiers})


def workflow_preview(action: WorkflowAction, request: Request) -> dict:
    return checked(
        lambda: workflows.review(manager_for(request), workflow_specification(action))
    )


class WorkflowGroupAction(BaseModel):
    specifications: list[WorkflowAction] = Field(
        max_length=workflow_groups.MAX_CANDIDATES
    )


def workflow_group_preview(action: WorkflowGroupAction, request: Request) -> dict:
    return checked(
        lambda: workflow_groups.review(
            manager_for(request),
            [workflow_specification(item) for item in action.specifications],
        )
    )


def workflow_group_submit(action: WorkflowSubmission, request: Request) -> dict:
    return checked(
        lambda: workflow_groups.submit(manager_for(request), action.preview_id)
    )


def workflow_submit(action: WorkflowSubmission, request: Request) -> dict:
    return checked(lambda: workflows.submit(manager_for(request), action.preview_id))


def workflow_status(id: str, request: Request) -> dict:
    manager = manager_for(request)
    if manager.store.workflow(id) is None:
        raise HTTPException(404, "Unknown workflow")
    return checked(lambda: workflow_results.status(manager, id))


def workflow_list(candidate: str, request: Request) -> list[str]:
    return manager_for(request).store.workflows(candidate)


def workflow_retry(id: str, action: WorkflowRetry, request: Request) -> dict:
    methods = (
        None
        if action.methods is None
        else [
            workflow_models.Method(**method.model_dump()) for method in action.methods
        ]
    )
    preparation = (
        workflow_models.Method(**action.preparation.model_dump())
        if action.preparation
        else None
    )
    return checked(
        lambda: workflows.retry(manager_for(request), id, methods, preparation)
    )


def workflow_advance(id: str, action: WorkflowAdvance, request: Request) -> dict:
    method = (
        workflow_models.Method(**action.refinement.model_dump())
        if action.refinement
        else None
    )
    return checked(
        lambda: workflows.advance(manager_for(request), id, method, action.poses)
    )


def conditional(request: Request, payload: object) -> Response:
    response = JSONResponse(payload)
    etag = '"' + sha256(response.body).hexdigest() + '"'
    headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
    if etag in request.headers.get("if-none-match", "").split(", "):
        return Response(status_code=304, headers=headers)
    response.headers.update(headers)
    return response


def overview(request: Request) -> Response:
    return conditional(request, read_models.overview(manager_for(request)))


def candidate_index(request: Request) -> Response:
    return conditional(request, read_models.candidate_index(manager_for(request)))


def candidate_ram(request: Request, processes: int = Query(ge=1)) -> Response:
    return conditional(
        request, read_models.ram_summaries(manager_for(request), processes)
    )


def candidate_identity(candidate: str, request: Request) -> Response:
    identity = manager_for(request).candidates.get(candidate)
    if identity is None:
        raise HTTPException(404, "Unknown candidate")
    return conditional(request, identity)


def candidate_history(candidate: str, request: Request) -> Response:
    return conditional(
        request, read_models.candidate_history(manager_for(request), candidate)
    )


def candidate_results(candidate: str, request: Request) -> Response:
    return conditional(
        request, read_models.accepted_comparisons(manager_for(request), candidate)
    )


def candidate_structure(candidate: str, request: Request) -> Response:
    return conditional(
        request, read_models.candidate_structure(manager_for(request), candidate)
    )


def capabilities(request: Request) -> Response:
    return conditional(request, read_models.capabilities(manager_for(request)))


def input_versions(request: Request) -> Response:
    return conditional(request, manager_for(request).versions())


def benchmark(request: Request) -> Response:
    return conditional(request, interaction.pf4_reference())


def job_page(
    request: Request, offset: int = Query(0, ge=0), active: bool = False
) -> Response:
    manager = manager_for(request)
    return conditional(
        request,
        {
            "workflows": read_models.workflow_summaries(
                manager, read_models.PAGE_SIZE, offset
            ),
            "tasks": read_models.job_page(manager, offset, active),
        },
    )


def jobs_status(request: Request) -> Response:
    return conditional(request, read_models.jobs_status(manager_for(request)))


def task_detail(id: str, request: Request) -> Response:
    manager = manager_for(request)
    task = checked(lambda: manager.task_data(manager.store.get(id)))
    if not task.get("geometries"):
        task["geometries"] = geometry.optimized_geometry(
            task, lambda name: manager.registered_input(id, name)
        )
    return conditional(request, task)


ROUTES = (
    ("GET", "/api/overview", overview),
    ("POST", "/api/simulations/starting-pose", prepare_starting_pose),
    ("GET", "/api/candidates", candidate_index),
    ("GET", "/api/candidates/ram", candidate_ram),
    ("GET", "/api/candidates/{candidate}", candidate_identity),
    ("GET", "/api/candidates/{candidate}/history", candidate_history),
    ("GET", "/api/candidates/{candidate}/results", candidate_results),
    ("GET", "/api/candidates/{candidate}/structure", candidate_structure),
    ("GET", "/api/simulations/capabilities", capabilities),
    ("GET", "/api/simulations/input-versions", input_versions),
    ("GET", "/api/benchmarks/pf4", benchmark),
    ("GET", "/api/jobs", job_page),
    ("GET", "/api/jobs/status", jobs_status),
    ("GET", "/api/tasks/{id}", task_detail),
    ("GET", "/api/data", data),
    ("POST", "/api/workflow-groups/preview", workflow_group_preview),
    ("POST", "/api/workflow-groups", workflow_group_submit),
    ("GET", "/api/workflow-groups/{id}", workflow_group_status),
    ("GET", "/api/workflows", workflow_list),
    ("POST", "/api/workflows/preview", workflow_preview),
    ("POST", "/api/workflows", workflow_submit),
    ("GET", "/api/workflows/{id}", workflow_status),
    ("POST", "/api/workflows/{id}/retry", workflow_retry),
    ("POST", "/api/workflows/{id}/advance", workflow_advance),
    ("POST", "/api/preview", preview),
    ("POST", "/api/tasks", queue),
    ("POST", "/api/batches/preview", batch_preview),
    ("POST", "/api/batches", batch_submit),
    ("POST", "/api/slurm/preview", slurm_preview),
    ("POST", "/api/slurm/export", slurm_export),
    ("GET", "/api/queue", queue_view),
    ("POST", "/api/queue/settings", queue_settings),
    ("POST", "/api/queue/clear", queue_clear),
    ("POST", "/api/queue/chain", chain_settings),
    ("POST", "/api/queue/recover", chain_recover),
    ("POST", "/api/queue/order", queue_order),
    ("POST", "/api/queue/tasks/{id}/remove", queue_remove),
    ("POST", "/api/queue/dispatcher/rejected", dispatcher_rejected),
    ("POST", "/api/batches/{id}/cancel", batch_cancel),
    ("GET", "/api/batches/{id}/retry", batch_retry),
    ("GET", "/api/tasks/{id}/logs", task_logs),
    ("GET", "/api/tasks/{id}/optimization", task_optimization),
    ("POST", "/api/tasks/{id}/continuation", task_continuation),
    ("POST", "/api/diagrams", bulk),
    ("POST", "/api/tasks/{id}/stop", stop),
    ("POST", "/api/tasks/{id}/mark-rejected", mark_rejected),
    ("GET", "/api/artifacts/{id}", artifact),
)


def manager_for(request: Request) -> Manager:
    return request.app.state.manager


CONDITIONAL_RESPONSE_MODELS = {
    overview: read_models.Overview,
    jobs_status: read_models.JobsStatus,
    capabilities: read_models.Capabilities,
}


def get_router() -> APIRouter:
    router = APIRouter()
    for method, path, endpoint in ROUTES:
        model = CONDITIONAL_RESPONSE_MODELS.get(endpoint)
        router.add_api_route(
            path,
            endpoint,
            methods=[method],
            response_model=model if model else Default(None),
            responses={304: {"description": "Not modified"}} if model else None,
        )
    return router


def create_app(config: Config | None = None) -> FastAPI:
    manager = Manager(
        config or Config(),
        {
            candidate["id"]: candidate
            for candidate in [*candidate_data.load(), candidate_data.TFA]
        },
    )
    app = FastAPI(lifespan=lifespan)
    app.add_middleware(GZipMiddleware)
    app.state.manager = manager
    app.middleware("http")(same_origin)
    app.include_router(get_router())
    # The same origin serves UI and API, so forwarding needs only one port.
    static = configuration.ROOT / "web/frontend/dist"
    if static.exists():
        app.mount("/", StaticFiles(directory=static, html=True), name="frontend")
    return app


def checked[T](fn: Callable[[], T]) -> T:
    try:
        return fn()
    except NotImplementedError as error:
        raise HTTPException(501, str(error)) from error
    except (ValueError, OSError, StopIteration, subprocess.SubprocessError) as error:
        raise HTTPException(400, str(error)) from error
