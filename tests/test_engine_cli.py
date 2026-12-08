"""Exercise printed scripts without scientific software or a scheduler."""

import subprocess
import sys

import pytest


def invoke(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "engine_cli", *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("slurm", [False, True])
@pytest.mark.parametrize("container", [False, True])
def test_scripts(slurm: bool, container: bool) -> None:
    flags = ["--slurm"] if slurm else ["--local"]
    if container:
        flags += ["--apptainer", "--image", "missing image.sif"]
    result = invoke("command", *flags, "--", "missing-engine", "input file")
    assert result.returncode == 0, result.stderr
    assert ("#SBATCH" in result.stdout) == slurm
    assert ("apptainer exec" in result.stdout) == container
    subprocess.run(["bash", "-n"], input=result.stdout, text=True, check=True)


def test_arguments_and_exit_status() -> None:
    value = "spaces ' quotes $HOME ; $(false)"
    script = invoke("command", "--", "printf", "%s", value).stdout
    result = subprocess.run(
        ["bash"], input=script, capture_output=True, text=True, check=False
    )
    assert result.stdout == value
    script = invoke("command", "--", "bash", "-c", "exit 7").stdout
    assert (
        subprocess.run(["bash"], input=script, text=True, check=False).returncode == 7
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ("command",),
        ("command", "--apptainer", "--", "true"),
        ("command", "--mem", "4G", "--", "true"),
        ("setup",),
        ("setup", "--image", "a.sif"),
        ("command", "--slurm", "--ntasks", "0", "--", "true"),
    ],
)
def test_invalid(arguments: tuple[str, ...]) -> None:
    result = invoke(*arguments)
    assert result.returncode != 0
    assert not result.stdout


def test_setup_order() -> None:
    result = invoke(
        "setup",
        "--module-init",
        "/modules.sh",
        "--module",
        "compiler",
        "--venv",
        "/env",
        "--definition",
        "engine.def",
        "--image",
        "engine.sif",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.index("source /modules.sh") < result.stdout.index(
        "module load"
    )
    assert result.stdout.index("bin/activate") < result.stdout.index("apptainer build")


@pytest.mark.parametrize(
    "arguments", [(), ("--help",), ("command", "--help"), ("setup", "--help")]
)
def test_help_examples(arguments: tuple[str, ...]) -> None:
    result = invoke(*arguments)
    assert result.returncode == 0
    assert "python -m engine_cli" in result.stdout
    assert "Examples" in result.stdout
    assert "__main__.py" not in result.stdout


def test_missing_command_shows_relevant_help() -> None:
    result = invoke("command")
    assert result.returncode == 2
    assert "--apptainer" in result.stderr
    assert "Examples" in result.stderr
    assert "-- pw.x -in input.in" in result.stderr
    assert not result.stdout
