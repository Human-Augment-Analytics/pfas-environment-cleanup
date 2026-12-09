"""Parser and JSON stream contracts for independent molecular operations."""

import io
import json
from pathlib import Path

import pytest

from pfas.app import cli
from pfas.core import embedding, migration, rdkit_geometry, workspace


@pytest.fixture
def catalog(tmp_path: Path) -> Path:
    workspace.initialize(workspace=tmp_path)
    migration.migrate(workspace=tmp_path)
    return tmp_path


def test_cli_single_and_multiple_conformers(
    catalog: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prefix = ["--workspace", str(catalog)]
    assert cli.main_from_argv(argv=prefix + ["rdkit", "CCO"]) == 0
    assert isinstance(json.loads(capsys.readouterr().out), dict)
    assert (
        cli.main_from_argv(
            argv=prefix
            + [
                "rdkit",
                "CCCC",
                "--conformers",
                "5",
                "--keep",
                "2",
                "--relaxation",
                "none",
            ]
        )
        == 0
    )
    rows = json.loads(capsys.readouterr().out)
    assert isinstance(rows, list) and rows
    assert (
        cli.main_from_argv(
            argv=prefix + ["geometries", "validate", rows[0]["geometry_id"]]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["valid"]


def test_cli_docking_array_protonation_and_orca_input(
    catalog: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = ["--workspace", str(catalog)]
    host = embedding.generate(workspace=catalog, value="[NH4+]")
    guest = embedding.generate(workspace=catalog, value="CC(=O)[O-]")
    assert (
        cli.main_from_argv(
            argv=prefix
            + [
                "combine",
                "--host",
                host["geometry_id"],
                "--guest",
                guest["geometry_id"],
                "--method",
                "docking",
                "--max-poses",
                "2",
            ]
        )
        == 0
    )
    poses = json.loads(capsys.readouterr().out)
    assert len(poses) == 2
    assert (
        cli.main_from_argv(
            argv=prefix
            + ["molecules", "validate", f"molecule:{guest['molecule_id']}", "--ph", "7"]
        )
        == 0
    )
    assert not json.loads(capsys.readouterr().out)["requires_change"]
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(poses)))
    assert (
        cli.main_from_argv(
            argv=prefix
            + [
                "orca-input",
                "--single-point",
                "--method",
                "wB97M-V",
                "--basis",
                "def2-TZVPD",
                "--solvation",
                "smd",
                "--solvent",
                "water",
            ]
        )
        == 0
    )
    decks = json.loads(capsys.readouterr().out)
    assert len(decks) == 2 and all("smd true" in deck["input_text"] for deck in decks)


def test_cli_xtb_array_dispatch_and_failure_exit(
    catalog: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from pfas.core import optimization

    received = []

    def optimize(**kwargs: object) -> dict[str, object]:
        received.append(kwargs)
        return (
            {"error": "rejected pose"}
            if len(received) == 2
            else {"geometry_id": "accepted"}
        )

    monkeypatch.setattr(optimization, "optimize", optimize)
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(
            json.dumps(
                [
                    rdkit_geometry.smiles_to_geometry(smiles="O"),
                    rdkit_geometry.smiles_to_geometry(smiles="N"),
                ]
            )
        ),
    )
    assert (
        cli.main_from_argv(
            argv=[
                "--workspace",
                str(catalog),
                "xtb",
                "--optimize",
                "--solvation",
                "alpb",
                "--solvent",
                "water",
                "--opt-level",
                "tight",
            ]
        )
        == 1
    )
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 2 and rows[0]["geometry_id"] == "accepted"
    assert all(
        item["solvation"] == "alpb" and item["opt_level"] == "tight"
        for item in received
    )
