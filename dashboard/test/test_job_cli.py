"""CLI → HTTP → reviewed queue → fixture science, without frontend assets."""

import io
import json
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dashboard.app import cli, server
from dashboard.core import api_client, config, execution
from dashboard.core.chemistry import engines
from dashboard.core.jobs.tasks import Manager
from engine_cli import core, metadata

WATER = "3\nwater\nO 0 0 0\nH 0.76 0 0.5\nH -0.76 0 0.5\n"
CANDIDATE = {"id": "fixture", "cid": "962", "smiles": "O", "fields": {}}


@pytest.fixture
def backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    executable = tmp_path / "orca"
    executable.write_text(
        "#!/bin/sh\ncat <<'OUTPUT'\nProgram Version 6.0.1\n"
        "SCF CONVERGED AFTER 3 CYCLES\nFINAL SINGLE POINT ENERGY -76.1\n"
        "ORCA TERMINATED NORMALLY\nOUTPUT\n"
    )
    executable.chmod(0o755)
    runtime = tmp_path / "runtime.toml"
    runtime.write_text(
        f"[local.orca]\nexecutable = '{executable}'\nversion = 'configured-only'\nsmoke_evidence = 'fixture'\n"
    )
    monkeypatch.setenv(engines.RUNTIME_CONFIG_ENV, str(runtime))
    monkeypatch.setattr(server.candidate_data, "load", lambda: [CANDIDATE])
    application = server.create_app(
        config.Config(artifacts=tmp_path / "jobs", execution="local")
    )
    with TestClient(application) as client:
        yield client


def action() -> dict:
    return {
        "kind": "chemistry",
        "candidate": "fixture",
        "chemistry": {
            "engine": "orca",
            "operation": "single_point",
            "xyz": WATER,
            "charge": 0,
            "multiplicity": 1,
        },
    }


@pytest.mark.timeout(15)
def test_complete_cli_review_lifecycle(
    backend: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def through_http(
        self: api_client.Client, *, path: str, body: dict | None = None
    ) -> object:
        response = (
            backend.post("/api/" + path, json=body)
            if body is not None
            else backend.get("/api/" + path)
        )
        if response.status_code >= 400:
            raise ValueError(response.text)
        return response.json()

    monkeypatch.setattr(api_client.Client, "request", through_http)
    request = tmp_path / "request.json"
    review = tmp_path / "reviewed.json"
    request.write_text(json.dumps(action()))
    assert (
        cli.main_from_argv(argv=["jobs", "submit", "--request", str(request), "--json"])
        == 1
    )
    assert capsys.readouterr().out == ""
    assert (
        cli.main_from_argv(
            argv=[
                "jobs",
                "preview",
                "--request",
                str(request),
                "--save-review",
                str(review),
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(review.read_text())
    assert report["preview"]["chemistry"]["native_argv"] == ["orca", "input.in"]
    assert (
        cli.main_from_argv(argv=["jobs", "submit", "--request", str(review), "--json"])
        == 0
    )
    job_id = json.loads(capsys.readouterr().out)["id"]
    for _ in range(200):
        state = backend.get(f"/api/tasks/{job_id}").json()
        if state["status"] not in ("queued", "running"):
            break
        time.sleep(0.01)
    assert state["status"] == "succeeded", state
    for command in ("show", "logs", "results", "replay", "retry"):
        assert cli.main_from_argv(argv=["jobs", command, job_id, "--json"]) == 0
        value = json.loads(capsys.readouterr().out)
        if command == "results":
            assert value["scientific_result"]["accepted"]
        if command == "replay":
            assert "sha256sum" in value["replay"]
            assert value["execution_observation"]["version"] == "6.0.1"
            assert (
                value["manifest"]["software_environment"]["execution_observation"]
                is None
            )
        if command == "retry":
            assert value["request"]["preview_id"] != report["request"]["preview_id"]
    assert cli.main_from_argv(argv=["jobs", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["tasks"][0]["id"] == job_id
    assert len(backend.app.state.manager.store.tasks()) == 1
    backend.app.state.manager.configure({"paused": True})
    review.write_text(
        json.dumps(value)
    )  # The last inspected operation was a fresh retry preview.
    assert (
        cli.main_from_argv(argv=["jobs", "submit", "--request", str(review), "--json"])
        == 0
    )
    retry_id = json.loads(capsys.readouterr().out)["id"]
    assert cli.main_from_argv(argv=["jobs", "cancel", retry_id, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) is None
    assert backend.get(f"/api/tasks/{retry_id}").json()["status"] == "canceled"


def test_queue_owner_blocks_before_recovery(backend: TestClient) -> None:
    manager = backend.app.state.manager
    with pytest.raises(ValueError, match="already owns"):
        Manager(manager.config, manager.candidates)
    assert manager.thread.is_alive()


def test_stdin_and_api_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(action())))

    def unavailable(
        self: api_client.Client, *, path: str, body: dict | None = None
    ) -> object:
        raise ValueError("backend unavailable")

    monkeypatch.setattr(api_client.Client, "request", unavailable)
    assert cli.main_from_argv(argv=["jobs", "preview", "--request", "-", "--json"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "backend unavailable" in captured.err


def test_backend_only_never_invokes_node(monkeypatch: pytest.MonkeyPatch) -> None:
    from dashboard.core import main

    calls: list[bool] = []
    monkeypatch.setattr(
        main.subprocess, "run", lambda *args, **kwargs: pytest.fail("npm invoked")
    )
    monkeypatch.setattr(main, "serve", lambda *args: calls.append(True))
    main.main(action="serve")
    assert calls == [True]


def test_single_node_cleanenv_and_overrides(tmp_path: Path) -> None:
    command = core.build_command(
        argv=["program"],
        workdir=tmp_path,
        apptainer=core.ApptainerArgs(image=tmp_path / "engine.sif"),
        sbatch=core.SbatchArgs(),
    )
    assert "--nodes=1" in command
    assert "--cleanenv" in command[-1]
    assert "--cleanenv" not in core.build_command(
        argv=["program"],
        workdir=tmp_path,
        apptainer=core.ApptainerArgs(image=tmp_path / "engine.sif", cleanenv=False),
    )
    assert "--cleanenv" not in core.apptainer_command(
        argv=["program"], image="a", workdir="b"
    )
    assert "--nodes=2" in core.sbatch_command(argv=["program"], nodes=2)
    with pytest.raises(ValueError):
        core.sbatch_command(argv=["program"], nodes=0)


def test_observer_whitelist_and_shell_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from engines.core import command_builders

    script = tmp_path / metadata.OBSERVATION_SCRIPT_FILE
    script.write_text(metadata.OBSERVATION_SCRIPT)
    monkeypatch.setenv("SECRET_TOKEN", "never-record-me")
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    result = subprocess.run(
        [
            "bash",
            str(script),
            metadata.OBSERVATION_FILE,
            "/bin/printf",
            "%s",
            "literal $(false)",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout == "literal $(false)"
    observed = metadata.read_observations(directory=tmp_path)
    assert observed["environment"]["OMP_NUM_THREADS"] == "3"
    assert "never-record-me" not in json.dumps(observed)
    assert observed["executable_sha256"]
    with pytest.raises(ValueError, match="PATH"):
        command_builders.CRESTCommandBuilder(
            input_file=tmp_path / "input", xtb_executable="/different/xtb"
        )


@pytest.mark.timeout(30)
def test_real_backend_and_cli_transport(tmp_path: Path) -> None:
    """Exercise loopback HTTP and real CLI processes; science remains a shell fixture."""
    import os
    import socket
    import subprocess
    import sys

    from dashboard.core import candidates

    executable = tmp_path / "fixture-orca"
    executable.write_text(
        "#!/bin/sh\necho 'SCF CONVERGED AFTER 3 CYCLES'\necho 'FINAL SINGLE POINT ENERGY -76.1'\necho 'ORCA TERMINATED NORMALLY'\n"
    )
    executable.chmod(0o755)
    runtime = tmp_path / "runtime.toml"
    runtime.write_text(
        f"[local.orca]\nexecutable = '{executable}'\nversion = 'fixture'\nsmoke_evidence = 'fixture'\n"
    )
    request = tmp_path / "request.json"
    request.write_text(json.dumps(action() | {"candidate": candidates.load()[0]["id"]}))
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    environment = os.environ | {
        config.ARTIFACTS_ENV: str(tmp_path / "jobs"),
        execution.EXECUTION_ENV: "local",
        engines.RUNTIME_CONFIG_ENV: str(runtime),
    }
    output = tmp_path / "backend.log"
    with output.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "dashboard", "serve", "--port", str(port)],
            env=environment,
            stdout=log,
            stderr=log,
        )
        try:
            client = api_client.Client(url=f"http://127.0.0.1:{port}", timeout=1)
            for _ in range(200):
                try:
                    client.request(path="jobs")
                    break
                except ValueError:
                    if process.poll() is not None:
                        pytest.fail(output.read_text())
                    time.sleep(0.025)
            review = tmp_path / "review.json"
            preview = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "dashboard",
                    "jobs",
                    "preview",
                    "--request",
                    str(request),
                    "--save-review",
                    str(review),
                    "--api-url",
                    client.url,
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert preview.returncode == 0, preview.stderr + output.read_text()
            assert json.loads(preview.stdout)["request"]["preview_id"]
            submit = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "dashboard",
                    "jobs",
                    "submit",
                    "--request",
                    str(review),
                    "--api-url",
                    client.url,
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert submit.returncode == 0, submit.stderr
            job_id = json.loads(submit.stdout)["id"]
            for _ in range(200):
                result = client.request(path=f"tasks/{job_id}/results")
                if result["status"] not in ("queued", "running"):
                    break
                time.sleep(0.01)
            assert result["scientific_result"]["accepted"], result
            assert client.request(path=f"tasks/{job_id}/recipe")[
                "execution_observation"
            ]["executable_sha256"]
        finally:
            process.terminate()
            process.wait(timeout=5)
