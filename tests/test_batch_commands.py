"""Command serialization preserves the environment without shell aliases."""

import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from pfas.core import commands


def test_roundtrip_workspace_and_shell_arguments(tmp_path: Path) -> None:
    arguments = ["operation", "space ; $HOME ' quote", ""]
    command = commands.cli_command(
        arguments=arguments, workspace=tmp_path / "my workspace"
    )
    assert shlex.split(command) == [
        sys.executable,
        str(Path(commands.__file__).resolve().parents[2] / "pf_cli"),
        "--workspace",
        str(tmp_path / "my workspace"),
        *arguments,
    ]
    assert len(command.splitlines()) == 1


def test_command_executes_from_another_directory(tmp_path: Path) -> None:
    command = commands.cli_command(arguments=["containers", "build", "--help"])
    result = subprocess.run(
        shlex.split(command), cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert "--all" in result.stdout and "--command-only" in result.stdout


@pytest.mark.parametrize("argument", ["line\nbreak", "line\rbreak"])
def test_reject_multiline_arguments(argument: str) -> None:
    with pytest.raises(ValueError, match="line breaks"):
        commands.cli_command(arguments=[argument])
