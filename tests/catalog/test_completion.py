"""Exercise the registered Bash completion function and read-only callbacks."""

import argparse
import os
import subprocess
from pathlib import Path

import pytest

from pfas.app import completion
from pfas.core import geometries, workspace

ROOT = Path(__file__).resolve().parents[2]
BASH_COMPLETION = """
source .venv/bin/activate
eval "$(register-python-argcomplete ./pf_cli)"
COMP_LINE="$1"
COMP_POINT=${#COMP_LINE}
COMP_TYPE=9
_python_argcomplete ./pf_cli
printf '%s\\n' "${COMPREPLY[@]}"
"""


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("./pf_cli ca", "catalog"),
        ("./pf_cli catalog ", "init"),
        ("./pf_cli rdkit --rel", "--relaxation"),
        ("./pf_cli rdkit --relaxation m", "mmff"),
        ("./pf_cli containers build x", "xtb"),
        ("./pf_cli containers build --a", "--all"),
        ("./pf_cli containers build --command", "--command-only"),
    ],
)
def test_registered_bash_completion(line: str, expected: str) -> None:
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", BASH_COMPLETION, "bash", line],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert expected in result.stdout.split()
    assert not result.stderr


def test_catalog_completion_is_read_only(tmp_path: Path) -> None:
    workspace.initialize(workspace=tmp_path)
    with workspace.connect(workspace=tmp_path) as db:
        candidate = str(db.execute("SELECT id FROM candidates LIMIT 1").fetchone()[0])
        molecule = str(db.execute("SELECT id FROM molecules LIMIT 1").fetchone()[0])
    before = (tmp_path / workspace.DATABASE_FILE).read_bytes()
    args = argparse.Namespace(workspace=tmp_path)
    assert candidate in completion.candidate_ids(candidate, args)
    assert f"molecule:{molecule}" in completion.molecular_selectors("molecule:", args)
    completion.geometry_ids("", args)
    assert (tmp_path / workspace.DATABASE_FILE).read_bytes() == before


@pytest.mark.parametrize("initialized", [False, True])
def test_missing_or_uninitialized_workspace(tmp_path: Path, initialized: bool) -> None:
    path = tmp_path / "workspace"
    if initialized:
        path.mkdir()
        (path / workspace.DATABASE_FILE).touch()
    args = argparse.Namespace(workspace=path)
    before = list(tmp_path.rglob("*"))
    assert completion.candidate_ids("", args) == []
    assert completion.geometry_ids("", args) == []
    assert completion.molecular_selectors("", args) == []
    assert list(tmp_path.rglob("*")) == before


def test_environment_workspace_in_bash(tmp_path: Path) -> None:
    workspace.initialize(workspace=tmp_path)
    with workspace.connect(workspace=tmp_path) as db:
        identifier = str(db.execute("SELECT id FROM candidates LIMIT 1").fetchone()[0])
    result = subprocess.run(
        [
            "bash",
            "-c",
            BASH_COMPLETION,
            "bash",
            f"./pf_cli candidates show {identifier}",
        ],
        cwd=ROOT,
        env=os.environ | {workspace.WORKSPACE_ENV: str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert identifier in result.stdout.split()


def test_geometry_completion_in_bash(tmp_path: Path) -> None:
    workspace.initialize(workspace=tmp_path, seed=False)
    xyz = tmp_path / "water.xyz"
    xyz.write_text("3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n")
    geometry = geometries.add(
        workspace=tmp_path, xyz=xyz, system="test", provenance={"source": "test"}
    )
    identifier = str(geometry["id"])
    line = f"./pf_cli --workspace {tmp_path} geometries show {identifier[:8]}"
    result = subprocess.run(
        ["bash", "-c", BASH_COMPLETION, "bash", line],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert identifier in result.stdout.split()


def test_alias_completion_in_bash() -> None:
    script = BASH_COMPLETION.replace(
        "register-python-argcomplete ./pf_cli",
        "register-python-argcomplete --external-argcomplete-script ./pf_cli pf",
    ).replace(
        "_python_argcomplete ./pf_cli",
        '[[ $(complete -p pf) =~ -F\\ ([^ ]+) ]]\n"${BASH_REMATCH[1]}" pf',
    )
    result = subprocess.run(
        ["bash", "-c", script, "bash", "pf catalog i"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "init" in result.stdout.split()
