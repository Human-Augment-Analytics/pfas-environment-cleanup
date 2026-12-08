"""Render explicit Bash setup and launch scripts without executing them."""

import shlex
from pathlib import Path

HEADER = ["#!/bin/bash", "set -euo pipefail"]
RESOURCE_NAMES = (
    "ntasks",
    "cpus-per-task",
    "mem",
    "time",
    "partition",
    "account",
    "qos",
)


def absolute(value: str) -> str:
    return str(Path(value).expanduser().absolute())


def setup_lines(
    *, modules: list[str], module_init: str | None, venv: str | None
) -> list[str]:
    lines: list[str] = []
    if module_init:
        lines.append(shlex.join(["source", absolute(module_init)]))
    if modules:
        lines.append(shlex.join(["module", "load", *modules]))
    if venv:
        lines.append(shlex.join(["source", str(Path(absolute(venv)) / "bin/activate")]))
    return lines


def main(
    *,
    action: str,
    slurm: bool,
    apptainer: bool,
    image: str | None,
    definition: str | None,
    workdir: str,
    modules: list[str],
    module_init: str | None,
    venv: str | None,
    resources: dict[str, str],
    command: list[str],
) -> str:
    if apptainer and venv:
        raise ValueError("--venv cannot be used with --apptainer")
    setup = setup_lines(modules=modules, module_init=module_init, venv=venv)
    if action == "setup":
        return render_setup(setup, definition, image)
    if definition:
        raise ValueError("--definition is only available for setup")
    if not command:
        raise ValueError("Supply a native command after --")
    if bool(image) != apptainer:
        raise ValueError("--image and --apptainer must be supplied together")
    return render_command(command, setup, workdir, image, slurm, resources)


def render_setup(setup: list[str], definition: str | None, image: str | None) -> str:
    if bool(definition) != bool(image):
        raise ValueError("Image builds require both --definition and --image")
    if definition and image:
        setup.append(
            shlex.join(["apptainer", "build", absolute(image), absolute(definition)])
        )
    if not setup:
        raise ValueError("Supply modules, environment activation, or an image build")
    return "\n".join([*HEADER, *setup, ""])


def render_command(
    command: list[str],
    setup: list[str],
    workdir: str,
    image: str | None,
    slurm: bool,
    resources: dict[str, str],
) -> str:
    directives: list[str] = []
    if resources and not slurm:
        raise ValueError("Slurm resources require --slurm")
    if slurm:
        allocation = {"ntasks": "1", "cpus-per-task": "1", **resources}
        directives = ["#SBATCH --nodes=1"] + [
            f"#SBATCH --{key}={shlex.quote(value)}" for key, value in allocation.items()
        ]
    if image:
        command = [
            "apptainer",
            "exec",
            "--bind",
            f"{absolute(workdir)}:/work",
            "--pwd",
            "/work",
            absolute(image),
            *command,
        ]
    # Scheduler directives must precede the first executable shell statement.
    return "\n".join(
        [
            HEADER[0],
            *directives,
            HEADER[1],
            shlex.join(["cd", "--", absolute(workdir)]),
            *setup,
            shlex.join(["exec", *command]),
            "",
        ]
    )
