"""Command construction and real CLI pipes without container or scheduler software."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from engine_cli import apptainer_build, apptainer_command, apptainer_pull, slurm_command

CLI = [sys.executable, "-m", "engine_cli"]
SPECIAL = "spaces ' quotes \" $HOME ; $(false) | &"


def invoke(*arguments: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*CLI, *arguments], input=stdin, capture_output=True, text=True, check=False
    )


def test_apptainer() -> None:
    argv = ["pw.x", "-in", SPECIAL]
    assert apptainer_command(
        argv=argv,
        image="image space.sif",
        workdir="/calc space",
        env={"THREADS": "8"},
        binds=["/data:/data:ro"],
    ) == [
        "apptainer",
        "exec",
        "--bind",
        "/calc space:/work",
        "--pwd",
        "/work",
        "--bind",
        "/data:/data:ro",
        "--env",
        "THREADS=8",
        "image space.sif",
        *argv,
    ]
    assert argv == ["pw.x", "-in", SPECIAL]


def test_build_and_pull() -> None:
    assert apptainer_build(image="a.sif", definition="a.def", fakeroot=True) == [
        "apptainer",
        "build",
        "--fakeroot",
        "a.sif",
        "a.def",
    ]
    assert apptainer_pull(image="a.sif", uri="docker://a") == [
        "apptainer",
        "pull",
        "a.sif",
        "docker://a",
    ]


def test_slurm_and_composition() -> None:
    native = ["printf", "%s", SPECIAL, ""]
    container = apptainer_command(
        argv=native, image="missing.sif", workdir="/missing dir"
    )
    command = slurm_command(argv=container, cpus_per_task=8, mem="16G")
    assert command[:3] == ["sbatch", "--cpus-per-task=8", "--mem=16G"]
    assert shlex.split(command[-1]) == container
    assert slurm_command(argv=native) == ["sbatch", "--wrap", shlex.join(native)]


def test_cli_equivalence_and_stdin() -> None:
    native = ["printf", "%s", SPECIAL, ""]
    flags = [
        "apptainer-command",
        "--image",
        "image space.sif",
        "--workdir",
        "/calc space",
    ]
    expected = apptainer_command(
        argv=native, image="image space.sif", workdir="/calc space"
    )
    direct = invoke(*flags, "--", *native)
    piped = invoke(*flags, stdin=shlex.join(native))
    assert direct.returncode == piped.returncode == 0
    assert direct.stdout == piped.stdout == shlex.join(expected) + "\n"
    result = invoke(
        "slurm-command", "--cpus-per-task", "8", "--mem", "16G", stdin=piped.stdout
    )
    assert shlex.split(result.stdout) == slurm_command(
        argv=expected, cpus_per_task=8, mem="16G"
    )


def test_real_terminal_pipeline() -> None:
    first = shlex.join(
        [*CLI, "apptainer-command", "--image", "qe.sif", "--workdir", "/calc"]
    )
    second = shlex.join([*CLI, "slurm-command", "--mem", "16G"])
    result = subprocess.run(
        ["bash", "-c", f"printf '%s' 'printf hello' | {first} | {second}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert shlex.split(shlex.split(result.stdout)[-1]) == apptainer_command(
        argv=["printf", "hello"], image="qe.sif", workdir="/calc"
    )


@pytest.mark.parametrize(
    "name,flags,expected",
    [
        (
            "apptainer-build",
            ["--definition", "a.def"],
            apptainer_build(image="a.sif", definition="a.def"),
        ),
        (
            "apptainer-pull",
            ["--uri", "docker://a"],
            apptainer_pull(image="a.sif", uri="docker://a"),
        ),
    ],
)
def test_build_pull_cli(name: str, flags: list[str], expected: list[str]) -> None:
    assert shlex.split(invoke(name, "--image", "a.sif", *flags).stdout) == expected


@pytest.mark.parametrize(
    "arguments,stdin",
    [
        (["apptainer-command", "--image", "a"], "true"),
        (["apptainer-command", "--workdir", "/calc"], "true"),
        (["slurm-command"], ""),
        (["slurm-command", "--ntasks", "0", "--", "true"], ""),
        (["slurm-command", "--cpus-per-task", "bad", "--", "true"], ""),
        (["slurm-command", "--mem", "-4G", "--", "true"], ""),
        (["slurm-command", "--time", "1:99", "--", "true"], ""),
        (["slurm-command", "--partition", "a\nb", "--", "true"], ""),
        (["slurm-command", "--", "true"], "false"),
        (["slurm-command"], "'unclosed"),
        (["apptainer-build", "--image", "a"], ""),
        (["apptainer-pull", "--image", "a"], ""),
        (
            [
                "apptainer-command",
                "--image",
                "a",
                "--workdir",
                "b",
                "--env",
                "bad",
                "--",
                "true",
            ],
            "",
        ),
    ],
)
def test_invalid_cli(arguments: list[str], stdin: str) -> None:
    result = invoke(*arguments, stdin=stdin)
    assert result.returncode == 2
    assert not result.stdout
    assert "error:" in result.stderr


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ntasks": 0},
        {"cpus_per_task": -1},
        {"cpus_per_task": True},
        {"mem": "garbage"},
        {"time": "-1"},
        {"qos": ""},
    ],
)
def test_invalid_python_resources(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        slurm_command(argv=["true"], **kwargs)  # ty: ignore[invalid-argument-type]


def test_no_side_effects(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unexpected external operation")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(Path, "exists", forbidden)
    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    image = str(tmp_path / "missing.sif")
    apptainer_command(argv=["missing"], image=image, workdir=str(tmp_path / "missing"))
    apptainer_build(image=image, definition="missing.def")
    apptainer_pull(image=image, uri="docker://missing")
    slurm_command(argv=["missing"])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "arguments",
    [(), ("--help",), ("apptainer-command", "--help"), ("slurm-command", "--help")],
)
def test_help(arguments: tuple[str, ...]) -> None:
    result = invoke(*arguments)
    assert result.returncode == 0
    assert "Examples:" in result.stdout


@pytest.mark.parametrize("engine", ["XTB", "ORCA", "CP2K", "CREST", "CENSO"])
def test_repository_container_defaults(
    engine: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from engine_cli import core
    from engines.core import command_builders

    inputs = {"input_file": tmp_path / "input"}
    if engine == "CP2K":
        inputs.update(
            basis_file=tmp_path / "basis", potential_file=tmp_path / "potential"
        )
    if engine == "CENSO":
        inputs["config_file"] = tmp_path / "config"
    builder = getattr(command_builders, f"{engine}CommandBuilder")(**inputs)
    monkeypatch.chdir(tmp_path)
    expected = Path(core.__file__).resolve().parents[1] / "containers" / builder.IMAGE
    monkeypatch.setattr(Path, "is_file", lambda path: path == expected)
    assert core.resolve_container_image(builder=builder, engine_name=engine) == expected


def test_container_override_and_missing_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from engine_cli import core
    from engines.core.command_builders import XTBCommandBuilder

    builder = XTBCommandBuilder(input_file=tmp_path / "input")
    monkeypatch.chdir(tmp_path)
    image = tmp_path / "custom.sif"
    image.touch()
    assert (
        core.resolve_container_image(
            builder=builder, engine_name="xTB", image=Path("custom.sif")
        )
        == image
    )
    monkeypatch.setattr(Path, "is_file", lambda path: False)
    with pytest.raises(ValueError) as error:
        core.resolve_container_image(builder=builder, engine_name="xTB")
    message = str(error.value)
    assert "xTB container image not found:\n  containers/xtb.sif" in message
    assert "apptainer build --fakeroot containers/xtb.sif containers/xtb.def" in message
    assert "sudo apptainer build containers/xtb.sif containers/xtb.def" in message
    assert "containers/README.md" in message
    with pytest.raises(ValueError, match="custom.sif"):
        core.resolve_container_image(builder=builder, engine_name="xTB", image=image)
