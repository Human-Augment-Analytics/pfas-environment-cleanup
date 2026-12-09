"""Construct independently executable PFAS commands for POSIX shells."""

import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

LAUNCHER_NAME = "pf_cli"


def cli_command(*, arguments: Sequence[str], workspace: Path | None = None) -> str:
    # Keep the venv interpreter path: resolving its symlink would lose the venv.
    launcher = Path(__file__).resolve().parents[2] / LAUNCHER_NAME
    argv = [str(Path(sys.executable).absolute()), str(launcher)]
    if workspace is not None:
        argv.extend(["--workspace", str(workspace.expanduser().resolve())])
    argv.extend(arguments)
    if any("\n" in argument or "\r" in argument for argument in argv):
        raise ValueError("Batch command arguments must not contain line breaks")
    return shlex.join(argv)
