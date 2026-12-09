"""Git execution policy, cache stability, and concise query output."""

import json
import subprocess
from pathlib import Path

import pytest

from engine_cli import metadata
from pfas.app import cli
from pfas.core import (
    complexes,
    embedding,
    migration,
    optimization,
    rdkit_geometry,
    scientific,
    workspace,
)


def test_git_commands_observe_full_sha_and_untracked_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(tmp_path), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    # Restore the real Git observer for this integration test.
    monkeypatch.undo()
    observer = metadata.repository_state
    state = observer(repository=tmp_path)
    assert state == {"revision": git("rev-parse", "HEAD"), "dirty": False}
    assert len(state["revision"]) == 40
    (tmp_path / "untracked").write_text("change")
    assert observer(repository=tmp_path)["dirty"] is True


def test_dirty_guard_and_cache_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace.initialize(workspace=tmp_path)
    migration.migrate(workspace=tmp_path)
    monkeypatch.setattr(
        scientific.metadata,
        "repository_state",
        lambda **kwargs: {"revision": "b" * 40, "dirty": True},
    )
    for operation in (
        lambda: embedding.generate(workspace=tmp_path, value="CCO"),
        lambda: embedding.generate_batch(workspace=tmp_path, candidate_ids=["500"]),
        lambda: optimization.optimize(workspace=tmp_path, data={}),
        lambda: complexes.combine_geometries(
            workspace=tmp_path, host="missing", guest="missing"
        ),
        lambda: complexes.extract_fragments(workspace=tmp_path, geometry_id="missing"),
    ):
        with pytest.raises(ValueError, match="--force"):
            operation()
    forced = embedding.generate(workspace=tmp_path, value="CCO", force=True)
    assert "exact source reproducibility is not guaranteed" in capsys.readouterr().err
    assert not {"geometry_id", "molecule_id", "candidate_id"} & forced.keys()
    with workspace.connect(workspace=tmp_path) as db:
        assert db.execute("SELECT count(*) FROM geometries").fetchone()[0] == 0
    monkeypatch.setattr(
        scientific.metadata,
        "repository_state",
        lambda **kwargs: {"revision": "c" * 40, "dirty": False},
    )
    clean = embedding.generate(workspace=tmp_path, value="CCO")
    with workspace.connect(workspace=tmp_path) as db:
        stored = json.loads(
            db.execute(
                "SELECT parameters_json FROM geometries WHERE id=?",
                (clean["geometry_id"],),
            ).fetchone()[0]
        )
    assert stored["git_commit"] == "c" * 40 and stored["git_dirty"] is False
    assert (
        not {"implementation", "request", "parameters", "program", "version"}
        & stored.keys()
    )
    monkeypatch.setattr(
        scientific.metadata,
        "repository_state",
        lambda **kwargs: {"revision": "d" * 40, "dirty": False},
    )
    assert embedding.generate(workspace=tmp_path, value="CCO") == clean


def test_listing_modes(tmp_path: Path) -> None:
    workspace.initialize(workspace=tmp_path)
    migration.migrate(workspace=tmp_path)
    data = embedding.generate(workspace=tmp_path, value="500")
    basic = scientific.list_geometries(workspace=tmp_path, candidate_id="500")[0]
    assert basic["geometry_id"] == data["geometry_id"]
    assert {
        "smiles",
        "molecule_id",
        "created_by",
        "program_version",
        "charge",
        "multiplicity",
        "created_at",
    } <= basic.keys()
    assert "xyz" not in basic and "parameters" not in basic
    assert all(value is not None for value in basic.values())
    verbose = scientific.list_geometries(
        workspace=tmp_path, candidate_id="500", verbose=True
    )[0]
    assert "parameters" in verbose and "xyz" not in verbose
    assert (
        scientific.list_geometries(workspace=tmp_path, candidate_id="500", xyz=True)[0][
            "xyz"
        ]
        == data["xyz"]
    )


def test_unknown_git_refuses_even_with_force(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        scientific.metadata,
        "repository_state",
        lambda **kwargs: {"revision": None, "dirty": None},
    )
    with pytest.raises(ValueError, match="Cannot determine Git"):
        scientific.execution_policy(force=True)


def test_cli_listing_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    workspace.initialize(workspace=tmp_path)
    migration.migrate(workspace=tmp_path)
    data = embedding.generate(workspace=tmp_path, value="500")
    args = ["--workspace", str(tmp_path), "geometries", "list", "500"]
    assert cli.main_from_argv(argv=args) == 0
    concise = json.loads(capsys.readouterr().out)[0]
    assert "xyz" not in concise and "parameters" not in concise
    assert cli.main_from_argv(argv=args + ["--verbose", "--xyz"]) == 0
    full = json.loads(capsys.readouterr().out)[0]
    assert full["xyz"] == data["xyz"]
    assert full["parameters"]["protocol_version"] == 1


def test_protocol_change_invalidates_old_and_new_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace.initialize(workspace=tmp_path)
    migration.migrate(workspace=tmp_path)
    first = embedding.generate(workspace=tmp_path, value="CCO")
    legacy = rdkit_geometry.effective_arguments(
        smiles="CCO", seed=42, charge=None, multiplicity=None
    )
    legacy.pop("protocol_version")
    with workspace.connect(workspace=tmp_path, write=True) as db:
        scientific.insert_geometry(
            db=db,
            molecule_id=int(str(first["molecule_id"])),
            xyz=str(first["xyz"]),
            created_by="rdkit",
            parameters=legacy,
        )
    monkeypatch.setattr(
        rdkit_geometry, "PROTOCOL_VERSION", rdkit_geometry.PROTOCOL_VERSION + 1
    )
    changed = embedding.generate(workspace=tmp_path, value="CCO")
    assert changed["geometry_id"] != first["geometry_id"]
    with workspace.connect(workspace=tmp_path) as db:
        assert db.execute("SELECT count(*) FROM geometries").fetchone()[0] == 3
