"""Render direct Slurm execution scripts and invoke scheduler commands."""

import math
import os
import re
import shlex
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from dashboard.core import execution
from dashboard.core.backends.specs import RunnableJob

GNU_TIME = "/usr/bin/time"
USAGE_FILE = "engine-maxrss-kib.txt"
SCHEDULING_ATTRIBUTES = ("partition", "account", "qos")
SUBMISSION_ID = r"(\d+)(?:;[A-Za-z0-9_.-]+)?"
SQUEUE_FORMAT = "--format=%i|%.64j|%T|%R"
SACCT_FORMAT = "--format=JobIDRaw,JobName%64,State%40,ExitCode"
JobStates = dict[str, tuple[str, str]]
JobNames = dict[str, set[str]]
Invoke = Callable[[list[str]], subprocess.CompletedProcess[str]]

DIRECT_ATTEMPT_SCRIPT = r"""run_attempt() (
    cd -- "$1" || exit 1
    duration=$2
    shift 2
    date -u +%Y-%m-%dT%H:%M:%SZ > {started}
    if [ "$duration" != 0 ]; then
        set -- timeout --signal=TERM --kill-after={kill_seconds} "$duration" "$@"
    fi
    if {preflight}; then
        if "$@" > {stdout} 2> {stderr}; then code=0; else code=$?; fi
    else
        code={checksum_failure}
    fi
    printf '%s\n%s\n' "$code" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > {finished}.tmp
    mv -- {finished}.tmp {finished}
)
"""


def direct_attempt_template(*, check_inputs: bool) -> str:
    """Keep the shell template's filename substitution together for auditability."""
    preflight = (
        f"sha256sum --check {execution.SNAPSHOT_CHECKSUMS_FILE} > {execution.SNAPSHOT_CHECK_LOG} 2>&1"
        if check_inputs
        else "true"
    )
    return DIRECT_ATTEMPT_SCRIPT.format(
        started=execution.SLURM_STARTED_TEXT_FILE,
        finished=execution.SLURM_FINISHED_FILE,
        preflight=preflight,
        stdout=execution.STDOUT_LOG_FILE,
        stderr=execution.STDERR_LOG_FILE,
        kill_seconds=execution.TIMEOUT_KILL_SECONDS,
        checksum_failure=execution.SNAPSHOT_CHECK_FAILED,
    )


def attempt_line(job: RunnableJob) -> str:
    """Render a quoted invocation of the batch attempt function."""
    return shlex.join(
        ("run_attempt", str(job.directory), str(job.timeout or 0), *job.command.argv())
    )


def render(
    attempts: Sequence[RunnableJob],
    preflight: Sequence[str] = (),
    *,
    check_inputs: bool = False,
) -> str:
    """Prepare a direct batch script with optional staged-file verification."""
    header = ["#!/bin/bash", "set -euo pipefail"]
    header.extend(f"export {name}=1" for name in execution.THREAD_ENV_VARS)
    header.extend(preflight)
    return "\n".join(
        (
            *header,
            direct_attempt_template(check_inputs=check_inputs),
            *(attempt_line(attempt) for attempt in attempts),
            "",
        )
    )


def command(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a Slurm CLI command without inheriting parent allocation identity."""
    # Preserve module/runtime paths, but never inherit a parent's allocation,
    # MPI session, or SBATCH overrides into a newly requested allocation.
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(execution.PARENT_JOB_ENV_PREFIXES)
        or name in execution.SLURM_CONFIG_ENV
    }
    return subprocess.run(
        arguments,
        capture_output=True,
        text=True,
        timeout=execution.SLURM_COMMAND_TIMEOUT,
        check=False,
        env=environment,
    )


def timed_command(command: list[str]) -> list[str]:
    # GNU time reports the maximum resident size returned for the launcher.
    # The measurement remains optional on nodes without GNU time.
    timed = shlex.join([GNU_TIME, "-f", "%M", "-o", USAGE_FILE, "--", *command])
    return [
        "bash",
        "-c",
        f"if test -x {GNU_TIME}; then exec {timed}; else exec {shlex.join(command)}; fi",
    ]


@dataclass(frozen=True)
class Allocation:
    """Resource limits and site account settings for a single-node Slurm job."""

    cpus: int
    memory_bytes: int
    walltime_hours: int
    partition: str
    account: str
    qos: str

    def flags(self) -> tuple[str, ...]:
        """Render resource flags for a single batch step with a shared CPU budget."""
        return (
            "--nodes=1",
            "--ntasks=1",
            f"--cpus-per-task={self.cpus}",
            f"--mem={math.ceil(self.memory_bytes / execution.MIB)}M",
            f"--time={self.walltime_hours}:00:00",
            *(
                f"--{name}={value}"
                for name in SCHEDULING_ATTRIBUTES
                if (value := getattr(self, name))
            ),
        )


def submission(
    allocation: Allocation,
    name: str,
    directory: Path,
    cwd: Path,
) -> list[str]:
    """Prepare the exact sbatch arguments for inspection before submission."""
    return [
        execution.SBATCH_COMMAND,
        "--parsable",
        "--export=ALL",
        "--no-requeue",
        *allocation.flags(),
        f"--job-name={name}",
        f"--comment={name}",
        f"--output={directory / execution.SLURM_LOG_FILE}",
        f"--chdir={cwd}",
        str(directory / execution.SLURM_SCRIPT_FILE),
    ]


def submit(arguments: list[str], invoke: Invoke) -> str:
    """Submit one prepared batch and return the acknowledged Slurm job ID."""
    result = invoke(arguments)
    match = re.fullmatch(SUBMISSION_ID, result.stdout.strip())
    if result.returncode or match is None:
        raise ValueError(result.stderr.strip() or "Missing Slurm job ID")
    return match[1]


def cancel(job_id: str, invoke: Invoke) -> None:
    """Request cancellation of the acknowledged scheduler job."""
    result = invoke([execution.SCANCEL_COMMAND, job_id])
    if result.returncode:
        raise ValueError("Slurm cancellation failed: " + result.stderr)


def parse_observations(outputs: tuple[str, str]) -> tuple[JobStates, JobNames]:
    """Index allocation states and job names, preferring live scheduler rows."""
    states: JobStates = {}
    names: JobNames = {}
    # Live state takes precedence over accounting, which can lag.
    for output in outputs:
        for line in output.splitlines():
            fields = [field.strip() for field in line.split("|")]
            if len(fields) < 4 or not fields[0].isdigit():
                continue  # Ignore job steps; reconcile the allocation row.
            job_id, name, state, reason = fields[:4]
            if not state:
                continue
            states[job_id] = (state.split()[0].rstrip("+"), reason)
            names.setdefault(name, set()).add(job_id)
    return states, names


def query(
    jobs: tuple[str | None, ...],
    since: str,
    invoke: Invoke,
) -> tuple[JobStates, JobNames]:
    """Collect live and accounting states, including jobs with unknown IDs."""
    owner = str(os.getuid())
    live = invoke(
        [execution.SQUEUE_COMMAND, "--noheader", "--user", owner, SQUEUE_FORMAT]
    )
    arguments = [
        execution.SACCT_COMMAND,
        "--noheader",
        "--parsable2",
        "--starttime",
        since,
        SACCT_FORMAT,
        "--user",
        owner,
    ]
    # Search by the user's job names when submission did not return an ID.
    acknowledged = {job for job in jobs if job is not None}
    if acknowledged and None not in jobs:
        arguments += ["--jobs", ",".join(sorted(acknowledged))]
    accounting = invoke(arguments)
    if live.returncode or accounting.returncode:
        raise ValueError(live.stderr or accounting.stderr)
    return parse_observations((accounting.stdout, live.stdout))
