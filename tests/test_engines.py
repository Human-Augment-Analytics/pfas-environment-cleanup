"""Native xTB commands and composition without scientific or scheduler software."""

import ast
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from engine_cli import apptainer_command, slurm_command
from engines.xtb import XTBAdapter

SPECIAL = "geometry ' quoted $HOME ; $(false).xyz"
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("optimize", [False, True])
def test_native_command(optimize: bool) -> None:
    assert XTBAdapter.get_command(
        input_file=SPECIAL, charge=-2, multiplicity=3, cpus=4, optimize=optimize
    ) == [
        "xtb",
        SPECIAL,
        "--opt" if optimize else "--sp",
        "--gfn",
        "2",
        "--parallel",
        "4",
        "--chrg",
        "-2",
        "--uhf",
        "2",
    ]


def test_defaults_and_environment() -> None:
    assert XTBAdapter.get_command(input_file="geometry.xyz") == [
        "xtb",
        "geometry.xyz",
        "--sp",
        "--gfn",
        "2",
        "--parallel",
        "1",
        "--chrg",
        "0",
        "--uhf",
        "0",
    ]
    assert XTBAdapter.get_environment(cpus=4) == {
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cpus": 0},
        {"cpus": True},
        {"multiplicity": 0},
        {"multiplicity": 1.5},
        {"charge": True},
        {"input_file": ""},
        {"input_file": "--help"},
        {"input_file": "bad\0.xyz"},
    ],
)
def test_invalid_command(kwargs: dict[str, object]) -> None:
    options = {"input_file": "geometry.xyz", **kwargs}
    with pytest.raises(ValueError):
        XTBAdapter.get_command(**options)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("cpus", [0, -1, True])
def test_invalid_environment(cpus: int) -> None:
    with pytest.raises(ValueError):
        XTBAdapter.get_environment(cpus=cpus)


@pytest.mark.parametrize("optimize", [False, True])
def test_cli_equivalence(optimize: bool) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "engines",
            "xtb",
            "--input-file",
            SPECIAL,
            "--charge",
            "-1",
            "--multiplicity",
            "2",
            "--cpus",
            "4",
            *(["--optimize"] if optimize else []),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    expected = XTBAdapter.get_command(
        input_file=SPECIAL, charge=-1, multiplicity=2, cpus=4, optimize=optimize
    )
    assert result.stdout == shlex.join(expected) + "\n"
    assert shlex.split(result.stdout) == expected


def test_real_pipeline() -> None:
    native = [
        sys.executable,
        "-m",
        "engines",
        "xtb",
        "--input-file",
        SPECIAL,
        "--cpus",
        "4",
    ]
    env = XTBAdapter.get_environment(cpus=4)
    container = [
        sys.executable,
        "-m",
        "engine_cli",
        "apptainer-command",
        "--image",
        "xtb space.sif",
        "--workdir",
        "/calc space",
    ]
    for name, value in env.items():
        container.extend(["--env", f"{name}={value}"])
    scheduler = [
        sys.executable,
        "-m",
        "engine_cli",
        "slurm-command",
        "--cpus-per-task",
        "4",
        "--mem",
        "8G",
    ]
    result = subprocess.run(
        [
            "bash",
            "-o",
            "pipefail",
            "-c",
            " | ".join(shlex.join(argv) for argv in (native, container, scheduler)),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    expected = apptainer_command(
        argv=XTBAdapter.get_command(input_file=SPECIAL, cpus=4),
        image="xtb space.sif",
        workdir="/calc space",
        env=env,
    )
    assert shlex.split(result.stdout) == slurm_command(
        argv=expected, cpus_per_task=4, mem="8G"
    )
    assert shlex.split(shlex.split(result.stdout)[-1]) == expected


@pytest.mark.parametrize("flags", [[], ["--help"], ["xtb", "--help"]])
def test_help(flags: list[str]) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "engines", *flags],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "Examples:" in result.stdout


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--input-file", "a", "--cpus", "0"],
        ["--input-file", "a", "--multiplicity", "bad"],
    ],
)
def test_cli_errors(flags: list[str]) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "engines", "xtb", *flags],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "python -m engines" in result.stderr
    if not flags:
        assert "python -m engines xtb" in result.stderr
    assert not result.stdout


def test_no_side_effects(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unexpected external operation")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(Path, "write_text", forbidden)
    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    XTBAdapter.get_command(input_file=str(tmp_path / "missing.xyz"))
    XTBAdapter.get_environment(cpus=4)
    assert list(tmp_path.iterdir()) == []


def test_package_dependencies() -> None:
    for package, forbidden in (
        ("engines", ("dashboard", "engine_cli")),
        ("engine_cli", ("dashboard", "engines")),
    ):
        for path in (ROOT / package).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    assert (node.module or "").split(".")[0] not in forbidden
                elif isinstance(node, ast.Import):
                    assert all(
                        alias.name.split(".")[0] not in forbidden
                        for alias in node.names
                    )


def test_imports_without_dashboard() -> None:
    script = """
import sys
class BlockDashboard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'dashboard' or fullname.startswith('dashboard.'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockDashboard())
from engines.xtb import XTBAdapter
from engine_cli import apptainer_command, slurm_command
assert XTBAdapter.get_command(input_file='missing.xyz')[0] == 'xtb'
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True)
