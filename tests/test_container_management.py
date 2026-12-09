"""Container management uses fixtures and fake subprocesses, never real builds."""

import fcntl
import json
import shlex
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from pfas.app import cli
from pfas.core import commands, containers


@pytest.fixture
def container(tmp_path: Path) -> containers.Container:
    directory = tmp_path / "containers"
    directory.mkdir()
    (directory / "install.sh").write_text("install engine\n")
    definition = directory / "xtb.def"
    definition.write_text(
        "Bootstrap: docker\nFrom: ubuntu:24.04\n%files\n    containers/install.sh /opt/install.sh\n%post\n    true\n"
    )
    return containers.Container(root=tmp_path, definition=definition)


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> Mock:
    def execute(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "build" in argv:
            Path(argv[-2]).write_bytes(b"new working image")
        return subprocess.CompletedProcess(argv, 0, stdout="test version", stderr="")

    run = Mock(side_effect=execute)
    monkeypatch.setattr(containers.subprocess, "run", run)
    return run


def test_discovery(container: containers.Container) -> None:
    container.definition.with_name("chemistry.def").write_text("legacy")
    container.definition.with_name("orca.def").write_text("orca")
    discovered = containers.discover(root=container.root)
    assert [item.engine for item in discovered] == ["orca", "xtb"]
    assert discovered[1].image == container.root / "containers/xtb.sif"
    assert discovered[1].record.name == "xtb.build.json"


def test_hashes_only_referenced_inputs(container: containers.Container) -> None:
    original = containers.input_hashes(container=container)
    (container.root / "unrelated").write_text("ignore me")
    assert containers.input_hashes(container=container) == original
    (container.root / "containers/install.sh").write_text("changed")
    assert containers.input_hashes(container=container) != original


def test_recursive_hash_is_deterministic(tmp_path: Path) -> None:
    directory = tmp_path / "licensed"
    directory.mkdir()
    (directory / "b").write_text("two")
    (directory / "a").write_text("one")
    original = containers.hash_path(directory)
    (directory / "a").unlink()
    (directory / "a").write_text("one")
    assert containers.hash_path(directory) == original
    (directory / "empty").mkdir()
    assert containers.hash_path(directory) != original
    (directory / "empty").rmdir()
    (directory / "b").rename(directory / "c")
    assert containers.hash_path(directory) != original


def test_directory_dependency_and_symlinks(container: containers.Container) -> None:
    directory = container.root / "licensed"
    directory.mkdir()
    (directory / "orca").write_text("engine")
    (directory / "link").symlink_to("orca")
    container.definition.write_text("%files\n licensed/ /opt/orca/\n")
    original = containers.input_hashes(container=container)
    (directory / "orca").write_text("new engine")
    assert containers.input_hashes(container=container) != original
    (directory / "loop").symlink_to(directory, target_is_directory=True)
    with pytest.raises(ValueError, match="Cyclic"):
        containers.input_hashes(container=container)


def test_missing_and_unverified(container: containers.Container, runtime: Mock) -> None:
    assert containers.status(container=container).status == containers.MISSING
    container.image.write_bytes(b"existing")
    runtime.return_value = subprocess.CompletedProcess(
        [], 0, stdout=container.definition.read_text()
    )
    runtime.side_effect = None
    state = containers.status(container=container)
    assert state.status == containers.UNVERIFIED
    assert "matches" in state.reason and "dependencies unverified" in state.reason
    runtime.assert_called_with(
        ["apptainer", "inspect", "--deffile", str(container.image)],
        cwd=container.root,
        capture_output=True,
        text=True,
        timeout=containers.PROBE_TIMEOUT,
        check=False,
    )
    (container.root / "containers/install.sh").unlink()
    assert (
        containers.status(container=container).status == containers.MISSING_DEPENDENCY
    )


def test_success_metadata_and_current_skip(
    container: containers.Container, runtime: Mock
) -> None:
    assert containers.build(container=container) == containers.BUILD_SUCCEEDED
    record = json.loads(container.record.read_text())
    assert (
        record["definition_sha256"]
        == containers.input_hashes(container=container)["definition_sha256"]
    )
    assert set(record["dependencies"]) == {"containers/install.sh"}
    assert record["sif_sha256"] == containers.metadata.file_sha256(path=container.image)
    assert record["command"][-1] == str(container.definition)
    assert record["command"][-2] != str(container.image)
    assert record["built_at"] and record["apptainer_version"]
    assert "git_commit" in record and "git_dirty" in record
    assert containers.status(container=container).status == containers.CURRENT
    runtime.reset_mock()
    assert containers.build(container=container) == containers.BUILD_SKIPPED
    runtime.assert_not_called()
    container.image.write_bytes(b"tampered")
    assert containers.status(container=container).reason == "Image hash changed"


def test_input_changes_make_outdated(
    container: containers.Container, runtime: Mock
) -> None:
    containers.build(container=container)
    (container.root / "containers/install.sh").write_text("changed")
    assert containers.status(container=container).status == containers.OUTDATED
    containers.build(container=container)
    container.definition.write_text(container.definition.read_text() + "# change\n")
    assert containers.status(container=container).status == containers.OUTDATED


@pytest.mark.parametrize("record", ["broken", "[]", "{}", '{"built_at": "today"}'])
def test_invalid_metadata_is_unverified(
    container: containers.Container, record: str
) -> None:
    container.image.write_bytes(b"existing")
    container.record.write_text(record)
    assert containers.status(container=container).status == containers.UNVERIFIED


def test_build_commands(container: containers.Container) -> None:
    normal = containers.build_command(container=container, sudo=False)
    assert normal == [
        "apptainer",
        "build",
        "--fakeroot",
        str(container.image),
        str(container.definition),
    ]
    assert containers.build_command(container=container, sudo=True) == [
        "sudo",
        "--non-interactive",
        "apptainer",
        "build",
        str(container.image),
        str(container.definition),
    ]


def test_failed_build_preserves_previous(
    container: containers.Container, runtime: Mock
) -> None:
    containers.build(container=container)
    previous_image, previous_record = (
        container.image.read_bytes(),
        container.record.read_bytes(),
    )
    runtime.side_effect = subprocess.CalledProcessError(1, "apptainer")
    results = containers.build_many(
        containers=[container], sudo=False, force=True, workers=1
    )
    assert results[0].outcome == containers.BUILD_FAILED
    assert container.image.read_bytes() == previous_image
    assert container.record.read_bytes() == previous_record
    assert not list(container.image.parent.glob(".xtb-*/"))


def test_changed_inputs_during_build_preserve_image(
    container: containers.Container, runtime: Mock
) -> None:
    containers.build(container=container)
    previous = container.image.read_bytes(), container.record.read_bytes()
    execute = runtime.side_effect

    def change_inputs(
        argv: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        result = execute(argv, **kwargs)
        if "build" in argv:
            container.definition.write_text(
                container.definition.read_text() + "# race\n"
            )
        return result

    runtime.side_effect = change_inputs
    with pytest.raises(ValueError, match="changed during build"):
        containers.build(container=container, force=True)
    assert (container.image.read_bytes(), container.record.read_bytes()) == previous


def test_same_image_lock(container: containers.Container, runtime: Mock) -> None:
    with container.image.with_suffix(".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(containers.build, container=container)
            with pytest.raises(ValueError, match="already running"):
                future.result()
    runtime.assert_not_called()


def test_parallel_failure_is_independent(
    container: containers.Container, runtime: Mock
) -> None:
    other = containers.Container(
        root=container.root, definition=container.definition.with_name("orca.def")
    )
    other.definition.write_text("Bootstrap: docker\nFrom: ubuntu:24.04\n")
    barrier = threading.Barrier(2)
    execute = runtime.side_effect

    def concurrent(
        argv: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if "build" in argv:
            barrier.wait(timeout=1)
            if argv[-1] == str(other.definition):
                raise subprocess.CalledProcessError(1, argv)
        return execute(argv, **kwargs)

    runtime.side_effect = concurrent
    results = containers.build_many(
        containers=[container, other], sudo=False, force=False, workers=2
    )
    assert [result.outcome for result in results] == [
        containers.BUILD_SUCCEEDED,
        containers.BUILD_FAILED,
    ]
    assert container.image.exists() and not other.record.exists()


@pytest.mark.parametrize("workers", [0, -1, containers.MAX_WORKERS + 1])
def test_worker_bounds(workers: int) -> None:
    with pytest.raises(ValueError, match="workers"):
        containers.build_many(containers=[], sudo=False, force=False, workers=workers)


@pytest.fixture
def cli_root(container: containers.Container, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(containers, "repository_root", lambda: container.root)
    return container.root


def test_status_cli_json_and_table(
    cli_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main_from_argv(argv=["containers", "status"]) == 0
    assert "Missing" in capsys.readouterr().out
    for argv in (
        ["containers", "status", "--json"],
        ["--json", "containers", "status"],
    ):
        assert cli.main_from_argv(argv=argv) == 0
        report = json.loads(capsys.readouterr().out)
        assert report[0]["engine"] == "xtb" and report[0]["size"] is None


def test_command_only_has_no_execution(
    cli_root: Path, capsys: pytest.CaptureFixture[str], runtime: Mock
) -> None:
    assert (
        cli.main_from_argv(
            argv=["containers", "build", "xtb", "--sudo", "--command-only"]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert shlex.split(output) == [
        sys.executable,
        str(Path(commands.__file__).resolve().parents[2] / "pf_cli"),
        "containers",
        "build",
        "xtb",
        "--sudo",
    ]
    runtime.assert_not_called()
    assert not list((cli_root / "containers").glob("*.build.*"))


def test_bulk_skips_unverified_and_current(
    cli_root: Path,
    container: containers.Container,
    runtime: Mock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    container.image.write_bytes(b"unverified")
    assert cli.main_from_argv(argv=["containers", "build", "--outdated"]) == 0
    output = capsys.readouterr()
    assert "Unverified xtb" in output.err
    assert "0 built" in output.out
    assert not any("build" in call.args[0] for call in runtime.call_args_list)
    assert cli.main_from_argv(argv=["containers", "build", "xtb"]) == 1
    assert "--force" in capsys.readouterr().out
    assert (
        cli.main_from_argv(argv=["containers", "build", "xtb", "--force", "--json"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["failed"] == 0
    runtime.reset_mock()
    assert (
        cli.main_from_argv(argv=["containers", "build", "xtb", "--command-only"]) == 0
    )
    assert capsys.readouterr().out == ""
    runtime.assert_not_called()
    assert (
        cli.main_from_argv(argv=["containers", "build", "--outdated", "--force"]) == 0
    )
    assert "0 built" in capsys.readouterr().out


def test_missing_dependency_prevents_build(
    cli_root: Path,
    container: containers.Container,
    runtime: Mock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (cli_root / "containers/install.sh").unlink()
    assert cli.main_from_argv(argv=["containers", "build", "--outdated"]) == 1
    assert "Missing build dependency" in capsys.readouterr().out
    runtime.assert_not_called()


def test_launcher_and_parser_import() -> None:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            str(root / ".venv/bin/python"),
            str(root / "pf_cli"),
            "containers",
            "build",
            "--help",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--command-only" in result.stdout and "--workers" in result.stdout


def test_unverified_does_not_hash_large_inputs(
    container: containers.Container, runtime: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    container.image.write_bytes(b"old")
    hashing = Mock(side_effect=AssertionError("Unverified inputs need no full hash"))
    monkeypatch.setattr(containers, "input_hashes", hashing)
    assert containers.status(container=container).status == containers.UNVERIFIED
    hashing.assert_not_called()


def test_dependency_permission_changes_invalidate(
    container: containers.Container,
) -> None:
    dependency = container.root / "containers/install.sh"
    dependency.chmod(0o644)
    original = containers.input_hashes(container=container)
    dependency.chmod(0o755)
    assert containers.input_hashes(container=container) != original


@pytest.mark.parametrize(
    "version,exit_code,valid",
    [
        ("CP2K version 2024.1", 0, True),
        ("CP2K version 2024.2", 0, False),
        ("CP2K version 2024.1", 1, False),
    ],
)
def test_cp2k_definition_test_executes_and_checks_version(
    tmp_path: Path, version: str, exit_code: int, valid: bool
) -> None:
    definition = (
        Path(__file__).resolve().parents[1] / "containers/cp2k.def"
    ).read_text()
    assert "'cp2k=2024.1=openblas_nompi_*'" in definition
    binary_directory = tmp_path / "bin"
    binary_directory.mkdir()
    executable = binary_directory / "cp2k.ssmp"
    executable.write_text(f"#!/bin/sh\nprintf '%s\\n' '{version}'\nexit {exit_code}\n")
    executable.chmod(0o755)
    (binary_directory / "cp2k").symlink_to("cp2k.ssmp")
    data_directory = tmp_path / "share/cp2k/data"
    data_directory.mkdir(parents=True)
    for name in ("BASIS_MOLOPT", "GTH_POTENTIALS"):
        (data_directory / name).write_text("fixture data")
    test_script = definition.split("%test\n", 1)[1].replace(
        "/opt/engine", str(tmp_path)
    )
    result = subprocess.run(
        ["/bin/sh", "-c", test_script], capture_output=True, text=True, check=False
    )
    assert (result.returncode == 0) is valid
    (data_directory / "BASIS_MOLOPT").unlink()
    result = subprocess.run(
        ["/bin/sh", "-c", test_script], capture_output=True, text=True, check=False
    )
    assert result.returncode != 0


@pytest.mark.parametrize("selection", ["--all", "--outdated"])
def test_batch_commands_are_individual_and_preserve_options(
    cli_root: Path, capsys: pytest.CaptureFixture[str], runtime: Mock, selection: str
) -> None:
    (cli_root / "containers/orca.def").write_text("Bootstrap: docker\n")
    assert (
        cli.main_from_argv(
            argv=["containers", "build", selection, "--force", "--sudo", "--command-only"]
        )
        == 0
    )
    output = capsys.readouterr()
    commands = [shlex.split(line) for line in output.out.splitlines()]
    assert [command[-3:] for command in commands] == [
        ["orca", "--sudo", "--force"],
        ["xtb", "--sudo", "--force"],
    ]
    assert all(
        "--all" not in command
        and "--outdated" not in command
        and "--command-only" not in command
        for command in commands
    )
    assert "Build xtb" in output.err
    runtime.assert_not_called()


@pytest.mark.parametrize("selection", [[], ["xtb", "--all"], ["--all", "--outdated"]])
def test_invalid_batch_selection(
    cli_root: Path, selection: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        cli.main_from_argv(argv=["containers", "build", *selection, "--command-only"])
        == 1
    )
    output = capsys.readouterr()
    assert output.out == "" and "Supply one" in output.err


def test_sudo_authentication_failure_does_not_build(
    container: containers.Container, runtime: Mock
) -> None:
    runtime.side_effect = None
    runtime.return_value = subprocess.CompletedProcess(
        [], 1, stdout="", stderr="password required"
    )
    results = containers.build_many(
        containers=[container], sudo=True, force=False, workers=1
    )
    assert results[0].outcome == containers.BUILD_FAILED
    assert "sudo -v" in results[0].reason
    assert runtime.call_count == 1
    assert runtime.call_args.args[0] == ["sudo", "--non-interactive", "--validate"]
    assert not container.image.exists()


@pytest.mark.timeout(15)
def test_generated_command_preserves_lifecycle_in_an_independent_process(
    container: containers.Container, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os
    import shutil

    source = Path(commands.__file__).resolve().parents[2]
    # Isolate all build products while using the actual CLI implementation.
    shutil.copytree(
        source / "pfas",
        tmp_path / "pfas",
        ignore=shutil.ignore_patterns("data", "__pycache__"),
    )
    shutil.copyfile(source / "pf_cli", tmp_path / "pf_cli")
    for package in ("dashboard", "engines", "engine_cli", "qespresso_pipeline"):
        (tmp_path / package).symlink_to(source / package, target_is_directory=True)
    monkeypatch.setattr(commands, "__file__", str(tmp_path / "pfas/core/commands.py"))
    executable_directory = tmp_path / "bin"
    executable_directory.mkdir()
    apptainer = executable_directory / "apptainer"
    apptainer.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "if sys.argv[1] == 'build': pathlib.Path(sys.argv[-2]).write_bytes(b'fixture image')\n"
        "else: print('fixture version')\n"
    )
    apptainer.chmod(0o755)
    command = commands.cli_command(arguments=["containers", "build", "xtb"])
    environment = os.environ | {
        "PATH": str(executable_directory) + os.pathsep + os.environ["PATH"]
    }
    for outcome in (containers.BUILD_SUCCEEDED, containers.BUILD_SKIPPED):
        result = subprocess.run(
            ["sh", "-c", command],
            cwd="/tmp",
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        assert outcome in result.stdout
    record = json.loads(container.record.read_text())
    assert record["sif_sha256"] == containers.metadata.file_sha256(path=container.image)
    assert record["command"][0] == "apptainer"
    assert record["command"][-2] != str(container.image)
    assert container.image.with_suffix(".build.lock").exists()
