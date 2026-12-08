"""Archive the reviewed calculation recipe and preparation provenance."""

import json
import shlex
import subprocess
from pathlib import Path

from dashboard.core import config, execution, models
from dashboard.core.backends import slurm
from dashboard.core.backends.specs import CommandSpec, EnvironmentVariable, RunnableJob
from dashboard.core.runtimes import apptainer

MANIFEST_FILE = "calculation.json"
REPLAY_FILE = "replay.sh"
ARCHIVE_FILES = (MANIFEST_FILE, REPLAY_FILE, execution.SNAPSHOT_CHECKSUMS_FILE)


def repository_state() -> dict[str, str | bool | None]:
    """Identify the checkout used for preparation when Git metadata is available."""
    try:
        revision = git_output("rev-parse", "HEAD")
        changes = git_output("status", "--porcelain")
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}
    return {"revision": revision.strip(), "dirty": bool(changes.strip())}


def git_output(*arguments: str) -> str:
    """Read Git metadata without modifying the checkout."""
    return subprocess.run(
        ["git", "-C", str(config.ROOT), *arguments],
        check=True,
        capture_output=True,
        text=True,
        timeout=execution.SLURM_COMMAND_TIMEOUT,
    ).stdout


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
    return (
        ARCHIVE_FILES if launch else (MANIFEST_FILE, execution.SNAPSHOT_CHECKSUMS_FILE)
    )


def write_manifest(
    task: dict,
    directory: Path,
    inputs: dict[str, str],
    launch: list[str] | None,
    image: apptainer.Image | None,
) -> None:
    """Record reviewed inputs and the software needed to reproduce the science."""
    manifest = {
        "schema_version": 1,
        "input_sha256": inputs,
        "chemistry": task.get("chemistry"),
        "argv": task["command"],
        "replay_argv": launch,
        "image": str(image.path) if image else None,
        "image_sha256": task.get("image_hash"),
        "resources": task["resources"],
        "scheduler_settings": task.get("scheduler_settings"),
        "preparation_repository": repository_state(),
    }
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
