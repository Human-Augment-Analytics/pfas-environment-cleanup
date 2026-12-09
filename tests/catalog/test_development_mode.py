"""Development calculations must not reach any persistence or cache operation."""

import json
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

import pytest

from pfas.app import cli
from pfas.core import (
    complexes,
    embedding,
    migration,
    optimization,
    scientific,
    workspace,
)


def forbidden(*args: object, **kwargs: object) -> NoReturn:
    pytest.fail("Development execution reached persistence or computational cache")


@pytest.fixture
def catalog(tmp_path: Path) -> Path:
    workspace.initialize(workspace=tmp_path)
    migration.migrate(workspace=tmp_path)
    return tmp_path


@pytest.fixture
def xtb_fixture(tmp_path: Path) -> Path:
    executable = tmp_path / "xtb-fixture"
    executable.write_text(
        """#!/bin/sh
if [ "$1" = "--version" ]; then echo 'xtb version 6.7.1'; exit 0; fi
pwd > """
        + str(tmp_path / "execution-directory")
        + """
cp geometry.xyz xtbopt.xyz
printf '| TOTAL ENERGY -5.0 Eh\nconvergence criteria satisfied\nGEOMETRY OPTIMIZATION CONVERGED\nnormal termination of xtb\n'
"""
    )
    executable.chmod(0o755)
    return executable


@pytest.mark.parametrize("dirty", [False, True])
def test_no_writes_or_cache_across_operations(
    catalog: Path,
    xtb_fixture: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    dirty: bool,
) -> None:
    host = embedding.generate(workspace=catalog, value="O")
    guest = embedding.generate(workspace=catalog, value="N")
    combined = complexes.combine_geometries(
        workspace=catalog,
        host=str(host["geometry_id"]),
        guest=str(guest["geometry_id"]),
    )
    # Seed every computational cache before forbidding cache access.
    optimization.optimize(workspace=catalog, data=host, executable=str(xtb_fixture))
    complexes.extract_fragments(
        workspace=catalog, geometry_id=str(combined["geometry_id"])
    )
    before = (catalog / workspace.DATABASE_FILE).read_bytes()
    run_directories = set((catalog / optimization.RUN_DIRECTORY).iterdir())
    monkeypatch.setattr(
        scientific.metadata,
        "repository_state",
        lambda **kwargs: {"revision": "e" * 40, "dirty": dirty},
    )
    for module, name in (
        (scientific, "resolve"),
        (scientific, "insert_geometry"),
        (scientific, "start_job"),
        (scientific, "cached_geometry"),
        (scientific, "cached_job"),
        (embedding, "_cached_geometry"),
        (embedding, "_persist"),
        (optimization, "register_input"),
    ):
        monkeypatch.setattr(module, name, forbidden)
    real_connect = workspace.connect

    def read_only(*, workspace: Path, write: bool = False) -> object:
        if write:
            forbidden()
        return real_connect(workspace=workspace)

    monkeypatch.setattr(workspace, "connect", read_only)
    monkeypatch.setattr(optimization, "_optimization_arguments", forbidden)
    options = {"force": dirty, "no_save": not dirty}
    molecular = embedding.generate(workspace=catalog, value="CCO", **options)
    candidate = embedding.generate(workspace=catalog, value="500", **options)
    assert not {"molecule_id", "geometry_id", "candidate_id"} & candidate.keys()
    pair = complexes.combine_geometries(
        workspace=catalog,
        host=str(host["geometry_id"]),
        guest=str(guest["geometry_id"]),
        **options,
    )
    parts = complexes.extract_fragments(
        workspace=catalog, geometry_id=str(combined["geometry_id"]), **options
    )
    optimized = optimization.optimize(
        workspace=catalog, data=molecular, executable=str(xtb_fixture), **options
    )
    optimized_pair = optimization.optimize(
        workspace=catalog, data=pair, executable=str(xtb_fixture), **options
    )
    for data in [molecular, pair, *parts, optimized, optimized_pair]:
        assert {"smiles", "xyz", "charge", "multiplicity"} <= data.keys()
        assert (
            not {"molecule_id", "geometry_id", "job_id", "secondary_molecule_id"}
            & data.keys()
        )
        optimization.validate_input(data=data)
    directory = Path((catalog / "execution-directory").read_text().strip())
    assert not directory.exists()
    assert set((catalog / optimization.RUN_DIRECTORY).iterdir()) == run_directories
    assert (catalog / workspace.DATABASE_FILE).read_bytes() == before
    assert "nonpersistent development mode" in capsys.readouterr().err
    assert scientific.get_geometry(
        workspace=catalog, geometry_id=str(host["geometry_id"])
    )["xyz"]


def test_no_save_batch_never_persists(
    catalog: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = (catalog / workspace.DATABASE_FILE).read_bytes()
    monkeypatch.setattr(embedding, "_persist", forbidden)
    monkeypatch.setattr(embedding, "_cached_geometry", forbidden)
    result = embedding.generate_batch(
        workspace=catalog, candidate_ids=["500", "501"], no_save=True, workers=2
    )
    assert result["cache_hits"] == 0 and result["completed"] == 2
    assert len(result["geometries"]) == 2
    assert all("geometry_id" not in item for item in result["geometries"])
    assert (catalog / workspace.DATABASE_FILE).read_bytes() == before


def test_clean_force_persists_and_no_save_does_not(catalog: Path) -> None:
    initial = embedding.generate(workspace=catalog, value="CCO")
    forced = embedding.generate(workspace=catalog, value="CCO", force=True)
    assert initial["geometry_id"] != forced["geometry_id"]
    before = (catalog / workspace.DATABASE_FILE).read_bytes()
    unsaved = embedding.generate(
        workspace=catalog, value="CCO", force=True, no_save=True
    )
    assert "geometry_id" not in unsaved and unsaved["xyz"] == forced["xyz"]
    assert (catalog / workspace.DATABASE_FILE).read_bytes() == before


def test_engine_cleanup_on_failure_and_no_catalog_needed(
    tmp_path: Path, xtb_fixture: Path
) -> None:
    missing = tmp_path / "absent-workspace"
    data = embedding.generate(workspace=missing, value="CCO", no_save=True)
    xtb_fixture.write_text(
        xtb_fixture.read_text().replace(
            "GEOMETRY OPTIMIZATION CONVERGED", "not converged"
        )
    )
    failed = optimization.optimize(
        workspace=missing, data=data, executable=str(xtb_fixture), no_save=True
    )
    assert "error" in failed and "working_directory" not in failed
    directory = Path((tmp_path / "execution-directory").read_text().strip())
    assert not directory.exists() and not missing.exists()


def test_dirty_no_save_still_requires_force(
    catalog: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        scientific.metadata,
        "repository_state",
        lambda **kwargs: {"revision": "e" * 40, "dirty": True},
    )
    with pytest.raises(ValueError, match="--force"):
        embedding.generate(workspace=catalog, value="CCO", no_save=True)


def test_cli_no_save_and_dirty_pipe(
    catalog: Path, xtb_fixture: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prefix = ["--workspace", str(catalog)]
    assert cli.main_from_argv(argv=prefix + ["rdkit", "CCO", "--no-save"]) == 0
    assert "geometry_id" not in json.loads(capsys.readouterr().out)
    before = (catalog / workspace.DATABASE_FILE).read_bytes()
    process_prefix = [sys.executable, "-m", "pfas", *prefix]
    with subprocess.Popen(
        process_prefix + ["rdkit", "CCO", "--force", "--no-save"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as producer:
        calculated = subprocess.run(
            process_prefix
            + [
                "xtb",
                "--optimize",
                "--force",
                "--no-save",
                "--executable",
                str(xtb_fixture),
            ],
            stdin=producer.stdout,
            capture_output=True,
            text=True,
            check=True,
        )
    assert producer.returncode == 0
    assert "geometry_id" not in json.loads(calculated.stdout)
    assert (catalog / workspace.DATABASE_FILE).read_bytes() == before


def test_temporary_cleanup_on_execution_exception(
    tmp_path: Path, xtb_fixture: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = embedding.generate(workspace=tmp_path / "missing", value="O", no_save=True)
    directories: list[Path] = []

    def timed_out(
        *, directory: Path, command: list[str], timeout: int
    ) -> dict[str, object]:
        directories.append(directory)
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(optimization, "_execute", timed_out)
    with pytest.raises(subprocess.TimeoutExpired):
        optimization.optimize(
            workspace=tmp_path / "missing",
            data=data,
            executable=str(xtb_fixture),
            no_save=True,
        )
    assert directories and all(not directory.exists() for directory in directories)
