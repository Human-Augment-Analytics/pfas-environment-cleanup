"""Attempt observations and empirical estimates for frozen workflow legs."""

import json
import platform
import re
import statistics
from datetime import datetime
from pathlib import Path

from dashboard.core import execution, models
from dashboard.core.backends import slurm as slurm_backend
from dashboard.core.chemistry import engines, interaction, pyscf_point
from dashboard.core.chemistry.engine_models import Operation
from dashboard.core.jobs.persistence import Store
from dashboard.core.runtimes import configured

ACCOUNTING_FILE = "workflow-accounting.txt"
PROCESS_SCOPE = "GNU time process"
SLURM_JOB_SCOPE = "Slurm allocation"
TASK_WALL_SCOPE = "Dashboard task window"
SLURM_BATCH_SCOPE = "Slurm batch MaxRSS"
SACCT_FORMAT = "--format=JobIDRaw,ElapsedRaw,TotalCPU,MaxRSS,Eligible,Start"
SLURM_KIB_EXPONENTS = {"K": 0, "M": 1, "G": 2, "T": 3}
MIN_COMPARABLE_ATTEMPTS = 3
CPU_INFO = Path("/proc/cpuinfo")


def hardware_class() -> str:
    try:
        for line in CPU_INFO.read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return f"{platform.machine()} {value.strip()}"
    except OSError:
        pass
    return platform.machine()


def timed_command(command: list[str]) -> list[str]:
    if not Path(slurm_backend.GNU_TIME).is_file():
        return command
    return [
        slurm_backend.GNU_TIME,
        "-o",
        ACCOUNTING_FILE,
        "-f",
        "%e %U %S %M",
        "--",
        *command,
    ]


def local_accounting(directory: Path) -> dict:
    try:
        elapsed, user, system, rss = map(
            float, (directory / ACCOUNTING_FILE).read_text().splitlines()[-1].split()
        )
    except (OSError, ValueError, IndexError):
        return {}
    return {
        "wall_seconds": elapsed,
        "cpu_hours": (user + system) / interaction.SECONDS_PER_HOUR,
        "peak_rss_kib": rss,
        "memory_scope": PROCESS_SCOPE,
        "wall_scope": PROCESS_SCOPE,
        "cpu_scope": PROCESS_SCOPE,
    }


def elapsed(start: str | None, end: str | None) -> float | None:
    if start is None or end is None:
        return None
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def observe(
    store: Store,
    task: models.TaskRecord,
    directory: Path,
    accounting: dict | None = None,
) -> dict | None:
    descriptor = task.get("measurement_descriptor")
    if descriptor is None or task["status"] in execution.ACTIVE_TASK_STATUSES:
        return None
    with store.lock:
        previous = store.measurement(task["id"])
        if previous is not None:
            return previous
        record = {**observation(task, directory, descriptor), **(accounting or {})}
        store.put_measurement(task["id"], record)
        return record


def measurement_accepted(task: models.TaskRecord) -> bool:
    if task["chemistry"]["operation"] == Operation.ENSEMBLE_SEARCH:
        return (
            task["status"] == execution.TaskStatus.SUCCEEDED
            and task.get("exit_code") == 0
            and task.get("scientific_result", {}).get("accepted") is True
        )
    return interaction.accepted_hartree(task) is not None


def observation(task: models.TaskRecord, directory: Path, descriptor: dict) -> dict:
    task_wall = elapsed(task["started"], task["ended"])
    record = {
        **descriptor,
        "task_id": task["id"],
        "status": task["status"],
        "accepted": measurement_accepted(task),
        "wall_seconds": task_wall,
        "wall_scope": TASK_WALL_SCOPE if task_wall is not None else None,
        "cpu_scope": None,
        "cpu_hours": None,
        "peak_rss_kib": None,
        "memory_scope": None,
        "scheduler_wait_seconds": None,
        "basis_size": None,
    }
    if task["target"] == execution.ExecutionMode.LOCAL:
        record.update(local_accounting(directory))
    record["basis_size"] = reported_basis_size(directory)
    return record


def reported_basis_size(directory: Path) -> int | None:
    try:
        stdout = (directory / execution.STDOUT_LOG_FILE).read_text(errors="replace")
    except OSError:
        return None
    match = re.search(rf"{pyscf_point.BASIS_SIZE_PREFIX} (\d+)", stdout)
    return int(match[1]) if match else None


def slurm_cpu_seconds(value: str) -> float:
    days, separator, clock = value.partition("-")
    seconds = float(days) * 24 * interaction.SECONDS_PER_HOUR if separator else 0
    fields = (clock if separator else days).split(":")
    return seconds + sum(
        float(field) * 60**power for power, field in enumerate(reversed(fields))
    )


def slurm_rss_kib(value: str) -> float | None:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)", value)
    if match is None:
        return None
    number = float(match[1])
    return (
        number * execution.KIB ** SLURM_KIB_EXPONENTS[match[2]]
        if match[2]
        else number / execution.KIB
    )


def slurm_job_measurements(fields: list[str]) -> dict:
    _, elapsed_raw, total_cpu, _, eligible, started = fields
    result = {}
    if elapsed_raw.isdecimal():
        result.update(wall_seconds=int(elapsed_raw), wall_scope=SLURM_JOB_SCOPE)
    if total_cpu:
        try:
            result["cpu_hours"] = (
                slurm_cpu_seconds(total_cpu) / interaction.SECONDS_PER_HOUR
            )
            result["cpu_scope"] = SLURM_JOB_SCOPE
        except ValueError:
            pass
    try:
        result["scheduler_wait_seconds"] = elapsed(eligible, started)
    except ValueError:
        pass
    return result


def parse_sacct(job_id: str, output: str) -> dict:
    result = {}
    for line in output.splitlines():
        fields = line.split("|")
        if len(fields) != 6:
            continue
        if fields[0] == job_id:
            result.update(slurm_job_measurements(fields))
        if fields[0] == f"{job_id}.batch":
            peak = slurm_rss_kib(fields[3])
            if peak is not None:
                result.update(peak_rss_kib=peak, memory_scope=SLURM_BATCH_SCOPE)
    return result


def runtime_signature(runtime: configured.Runtime) -> str:
    path = runtime.image.path if runtime.image else runtime.executable
    executable = path.stat()
    return signature(
        {
            "path": str(runtime.executable),
            "mtime_ns": executable.st_mtime_ns,
            "size": executable.st_size,
            "version": runtime.version,
            **({"image_sha256": runtime.image.digest} if runtime.image else {}),
            "module_init": str(runtime.module_init),
            "modules": runtime.modules,
        }
    )


def signature(descriptor: dict) -> str:
    return engines.checksum(json.dumps(descriptor, sort_keys=True))


def summary(values: list[float]) -> dict | None:
    if len(values) < MIN_COMPARABLE_ATTEMPTS:
        return None
    return {
        "count": len(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def estimate(store: Store, descriptor: dict) -> dict:
    samples = [
        row
        for row in store.matching_measurements(descriptor["signature"])
        if row["accepted"]
    ]
    slurm = descriptor["target"] == execution.ExecutionMode.SLURM
    compute_scope = SLURM_JOB_SCOPE if slurm else PROCESS_SCOPE
    memory_scope = SLURM_BATCH_SCOPE if slurm else PROCESS_SCOPE
    scopes = {
        "wall_seconds": ("wall_scope", compute_scope),
        "cpu_hours": ("cpu_scope", compute_scope),
        "peak_rss_kib": ("memory_scope", memory_scope),
    }
    return estimate_metrics(samples, scopes)


def estimate_metrics(samples: list[dict], scopes: dict[str, tuple[str, str]]) -> dict:
    result = {
        metric: summary(
            [
                row[metric]
                for row in samples
                if row.get(metric) is not None
                and row.get(key, row.get("memory_scope")) == scope
            ]
        )
        for metric, (key, scope) in scopes.items()
    }
    return {
        "status": "provisional" if any(result.values()) else "uncalibrated",
        **{
            key: scope if result[metric] else None
            for metric, (key, scope) in scopes.items()
        },
        **result,
    }
