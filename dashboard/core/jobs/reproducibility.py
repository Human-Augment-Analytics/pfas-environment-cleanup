"""Archive the reviewed calculation recipe and preparation provenance."""

import json
import re
import shlex
from pathlib import Path

from dashboard.core import config, execution, models
from dashboard.core.backends import slurm
from dashboard.core.backends.specs import CommandSpec, EnvironmentVariable, RunnableJob
from dashboard.core.runtimes import apptainer
from engine_cli import metadata

MANIFEST_FILE = "calculation.json"
REPLAY_FILE = "replay.sh"
ARCHIVE_FILES = (
    MANIFEST_FILE,
    REPLAY_FILE,
    execution.SNAPSHOT_CHECKSUMS_FILE,
    metadata.OBSERVATION_SCRIPT_FILE,
    metadata.OBSERVATION_JSON_FILE,
)


def hashes(task: models.TaskRecord | dict) -> dict[str, str]:
    """Collect generated input and staged supporting file hashes."""
    files = {execution.INPUT_FILE: task["input_hash"]}
    files.update(task.get("chemistry", {}).get("file_hashes", {}))
    files.update(
        {
            f"{execution.PSEUDOS_DIRECTORY}/{name}": digest
            for name, digest in task["pseudopotentials"].items()
        }
    )
    return files


def replay(command: list[str], *, needs_scratch: bool) -> str:
    """Render a portable Bash entry point rooted at the prepared directory."""
    check = shlex.join(("sha256sum", "--check", execution.SNAPSHOT_CHECKSUMS_FILE))
    scratch = "mkdir -p Outputs\n" if needs_scratch else ""
    return (
        '#!/bin/bash\nset -euo pipefail\ncd -- "$(dirname -- "${BASH_SOURCE[0]}")"\n'
        f"{check}\n{scratch}exec {shlex.join(command)}\n"
    )


def inspect_slurm(command: list[str], timeout: float | None) -> str:
    """Preview the same direct Slurm attempt using the calculation as its cwd."""
    argv = slurm.timed_command(command)
    attempt = RunnableJob(CommandSpec(argv[0], tuple(argv[1:])), Path("."), timeout)
    return slurm.render((attempt,), check_inputs=True)


def write_input_checksums(inputs: dict[str, str], directory: Path) -> None:
    """Write the checksum list used by prepared jobs and direct batch scripts."""
    lines = "".join(f"{digest}  {name}\n" for name, digest in inputs.items())
    (directory / execution.SNAPSHOT_CHECKSUMS_FILE).write_text(lines)


def scientific_launch(task: dict, image: apptainer.Image | None) -> list[str] | None:
    """Resolve a standalone replay command independently of the job monitor."""
    argv = task["command"]
    if "chemistry" in task:
        return argv
    threads = tuple(
        EnvironmentVariable(name, "1") for name in execution.THREAD_ENV_VARS
    )
    if image is not None:
        native = CommandSpec(argv[0], tuple(argv[1:]))
        return list(image.resolve(native, threads).argv())
    if task["runtime"] == execution.Runtime.APPTAINER:
        return None
    return ["env", *(f"{item.name}={item.value}" for item in threads), *argv]


def archive(
    task: dict, directory: Path, image: apptainer.Image | None = None
) -> tuple[str, ...]:
    """Write the prepared recipe before publishing its queue record."""
    inputs = hashes(task)
    write_input_checksums(inputs, directory)
    launch = scientific_launch(task, image)
    if launch:
        script = replay(launch, needs_scratch="chemistry" not in task)
        (directory / REPLAY_FILE).write_text(script)
    write_manifest(task, directory, inputs, launch, image)
    return tuple(name for name in ARCHIVE_FILES if (directory / name).is_file())


def write_manifest(
    task: dict,
    directory: Path,
    inputs: dict[str, str],
    launch: list[str] | None,
    image: apptainer.Image | None,
) -> None:
    """Record reviewed inputs and the software needed to reproduce the science."""
    manifest = {
        "schema_version": 2,
        "software_environment": software_environment(task=task, launch=launch),
        "input_sha256": inputs,
        "chemistry": task.get("chemistry"),
        "argv": task["command"],
        "replay_argv": launch,
        "image": str(image.path) if image else None,
        "image_sha256": task.get("image_hash"),
        "resources": task["resources"],
        "scheduler_settings": task.get("scheduler_settings"),
        "preparation_repository": metadata.repository_state(repository=config.ROOT),
    }
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")


def software_environment(*, task: dict, launch: list[str] | None) -> dict:
    """Submission observations cannot establish a future compute environment."""
    chemistry = task.get("chemistry", {})
    native = chemistry.get("native_argv", task["command"])
    snapshot = metadata.collect_metadata(
        engine=chemistry.get("engine", "qe"),
        native_argv=native,
        execution_argv=launch or task["command"],
    )
    return {
        "planned": snapshot["planned"]
        | {
            "runtime": chemistry.get("runtime_installation"),
            "thread_environment": chemistry.get("environment"),
            "resources": task["resources"],
            "scheduler": task.get("scheduler_settings"),
            "nodes": 1,
        },
        "submission_host_observation": snapshot["observed"],
        "execution_observation": None,
    }


def execution_observation(*, directory: Path) -> dict | None:
    """Decode launch observations and derive ORCA's version only from real output."""
    observed = metadata.read_observations(directory=directory)
    if observed is None:
        return None
    stdout = directory / execution.STDOUT_LOG_FILE
    if stdout.is_file():
        match = re.search(
            r"Program Version\s+(\d+\.\d+(?:\.\d+)?)",
            stdout.read_text(errors="replace"),
        )
        if match:
            observed["version"] = match.group(1)
            observed["version_source"] = execution.STDOUT_LOG_FILE
    return observed
