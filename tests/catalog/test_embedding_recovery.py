"""Bounded fallback ordering, provenance, cache compatibility and terminal output."""

from pathlib import Path

import pytest
from rdkit import Chem

from pfas.app import scientific as terminal
from pfas.core import embedding, migration, rdkit_geometry, scientific, workspace


def test_fallback_order_and_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    original = rdkit_geometry.rdDistGeom.EmbedMolecule
    attempts: list[tuple[int, bool, int]] = []

    def embed(molecule: Chem.Mol, parameters: object) -> int:
        attempts.append(
            (
                parameters.randomSeed,
                parameters.useRandomCoords,
                parameters.maxIterations,
            )
        )
        if len(attempts) < 6:
            return -1
        return original(molecule, parameters)

    monkeypatch.setattr(rdkit_geometry.rdDistGeom, "EmbedMolecule", embed)
    result = rdkit_geometry.embed_worker("CCO", 42)
    assert "error" not in result
    assert attempts == [
        (42, False, 0),
        (43, False, 0),
        (59, False, 0),
        (143, False, 0),
        (42, True, 0),
        (42, True, 1000),
    ]
    provenance = result["provenance"]
    assert provenance["seed"] == 42
    assert provenance["parameters"]["useRandomCoords"] == "true"
    assert provenance["parameters"]["maxIterations"] == "1000"


def test_first_success_stops_and_exhaustion_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert rdkit_geometry.embed_worker("CCO", 42)["provenance"]["seed"] == 42
    monkeypatch.setattr(rdkit_geometry.rdDistGeom, "EmbedMolecule", lambda *args: -1)
    monkeypatch.setattr(rdkit_geometry.shutil, "which", lambda name: None)
    result = rdkit_geometry.embed_worker("CCO", 42)
    assert "Embedding attempts exhausted" in result["error"]
    assert "failure_counts" in result["error"]
    assert "Open Babel unavailable" in result["error"]


def test_legacy_source_hash_is_compatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace.initialize(workspace=tmp_path)
    migration.migrate(workspace=tmp_path)
    first = embedding.generate(workspace=tmp_path, value="CCO")
    # Simulate a historical record with the original protocol and source identity.
    arguments = rdkit_geometry.effective_arguments(
        smiles="CCO",
        seed=42,
        charge=None,
        multiplicity=None,
    )
    arguments.pop("protocol_version")
    arguments["implementation"] = {"old": "hash"}
    with workspace.connect(workspace=tmp_path, write=True) as db:
        identifier = scientific.insert_geometry(
            db=db,
            molecule_id=first["molecule_id"],
            xyz=first["xyz"],
            created_by="rdkit",
            parameters=arguments,
        )
    monkeypatch.setattr(
        rdkit_geometry, "embed_worker", lambda *args: pytest.fail("cache missed")
    )
    assert (
        embedding.generate(workspace=tmp_path, value="CCO")["geometry_id"] == identifier
    )


def test_noninteractive_progress_is_throttled(
    capsys: pytest.CaptureFixture[str],
) -> None:
    reporter = terminal.BatchProgress()
    summary = {
        "elapsed_seconds": 0,
        "completed": 0,
        "cache_hits": 0,
        "unique_molecules": 100,
        "successful_geometries": 0,
        "failed": 0,
        "failures": [{"error": "details stay in JSON"}],
    }
    for count in range(101):
        reporter(summary | {"completed": count, "elapsed_seconds": count / 100})
    captured = capsys.readouterr()
    assert captured.out == ""
    assert len(captured.err.splitlines()) == 2
    assert "RDKit: 100/100" in captured.err
    assert "details stay in JSON" not in captured.err


def test_openbabel_identity_validation() -> None:
    original = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    changed = Chem.AddHs(Chem.MolFromSmiles("COC"))
    with pytest.raises(ValueError, match="identity"):
        rdkit_geometry._verify_identity(original=original, molecule=changed)


def test_saved_fallback_provenance_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace.initialize(workspace=tmp_path)
    migration.migrate(workspace=tmp_path)
    original = rdkit_geometry.rdDistGeom.EmbedMolecule

    def embed(molecule: Chem.Mol, parameters: object) -> int:
        if parameters.randomSeed == 42:
            return -1
        return original(molecule, parameters)

    monkeypatch.setattr(rdkit_geometry.rdDistGeom, "EmbedMolecule", embed)
    first = embedding.generate(workspace=tmp_path, value="CCO")
    with workspace.connect(workspace=tmp_path) as db:
        import json

        stored = json.loads(
            db.execute(
                "SELECT parameters_json FROM geometries WHERE id=?",
                (first["geometry_id"],),
            ).fetchone()[0]
        )
    assert stored["seed"] == 43
    assert "request" not in stored
    assert stored["input_hash"] == scientific.computation_hash(
        rdkit_geometry.effective_arguments(
            smiles="CCO", seed=42, charge=None, multiplicity=None
        )
    )
    assert stored["git_dirty"] is False
    monkeypatch.setattr(
        rdkit_geometry, "embed_worker", lambda *args: pytest.fail("cache missed")
    )
    assert embedding.generate(workspace=tmp_path, value="CCO") == first


def test_interactive_progress_reuses_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    reporter = terminal.BatchProgress()
    summary = {
        "elapsed_seconds": 0,
        "completed": 0,
        "cache_hits": 0,
        "unique_molecules": 2,
        "successful_geometries": 0,
        "failed": 0,
    }
    reporter(summary)
    reporter(summary | {"completed": 2, "elapsed_seconds": 1})
    output = capsys.readouterr().err
    assert output.count("\r") == 2
    assert output.count("\n") == 1
