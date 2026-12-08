"""Observer failures must never leave local jobs or output pipes alive."""

import subprocess
import sys
from pathlib import Path
from threading import Event

import pytest

from dashboard.core import execution, models
from dashboard.core.jobs.processes import execute


@pytest.mark.parametrize("failure", ["start", "usage"])
def test_observer_failure_cleans_up_process_and_pipes(
    tmp_path: Path, failure: str
) -> None:
    captured: list[subprocess.Popen[bytes]] = []

    def started(process: subprocess.Popen[bytes]) -> None:
        captured.append(process)
        if failure == "start":
            raise RuntimeError("observer failed")

    def usage(value: models.MemoryUsage) -> None:
        if failure == "usage":
            raise RuntimeError("observer failed")

    # The process must outlive its observer unless execute performs cleanup.
    command = [sys.executable, "-c", "import time; time.sleep(10)"]
    with pytest.raises(RuntimeError, match="observer failed"):
        execute(command, tmp_path, Event(), on_start=started, on_usage=usage)
    process = captured[0]
    assert process.poll() is not None
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed


def test_slurm_render_runs_an_arbitrary_command(tmp_path: Path) -> None:
    """Render a generic job without starting it, then run its script as Bash."""

    from dashboard.core.backends import slurm
    from dashboard.core.backends.specs import CommandSpec, RunnableJob

    job = RunnableJob(
        CommandSpec("/bin/printf", ("%s\n", "Argument with spaces")), tmp_path
    )
    script = slurm.render((job,))
    assert not (tmp_path / execution.STDOUT_LOG_FILE).exists()
    subprocess.run(["bash", "-c", script], check=True, timeout=5)
    assert (
        tmp_path / execution.STDOUT_LOG_FILE
    ).read_text() == "Argument with spaces\n"
