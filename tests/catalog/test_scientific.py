"""Real RDKit and SQLite integration; xTB execution uses inexpensive native fixtures."""

import io
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from pfas.app import cli
from pfas.core import (
    embedding,
    geometries,
    migration,
    optimization,
    rdkit_geometry,
    scientific,
    workspace,
)


@pytest.fixture
def catalog(tmp_path: Path) -> Path:
    root = tmp_path / "catalog"
    workspace.initialize(workspace=root)
    migration.migrate(workspace=root)
    return root


def test_migration_preserves_evidence_and_duplicate_geometry_ids(
    tmp_path: Path,
) -> None:
    root = tmp_path / "legacy"
    workspace.initialize(workspace=root)
    source = tmp_path / "water.xyz"
    source.write_text("3\noriginal evidence\nO 0 0 0\nH 0 0 1\nH 1 0 0\n")
    identifiers = [
        str(
            geometries.add(
                workspace=root,
                xyz=source,
                system="test",
                molecule_id=1,
                provenance={"test": True},
            )["id"]
        )
        for _ in range(2)
    ]
    with workspace.connect(workspace=root, write=True) as db:
        db.execute(
            """INSERT INTO calculations VALUES
            ('legacy-calculation',?,NULL,'xtb','optimization',0,1,'{}','legacy-spec','original-time')""",
            (identifiers[0],),
        )
        db.execute("""INSERT INTO execution_attempts VALUES
            ('legacy-attempt','legacy-calculation','failed','[]','{}','{}','original-time','finish-time')""")
        db.execute(
            """INSERT INTO results VALUES
            ('legacy-attempt',0,0,NULL,NULL,?,NULL,'{"error":"preserved failure"}')""",
            (identifiers[1],),
        )
    with sqlite3.connect(root / workspace.DATABASE_FILE) as original:
        before = list(original.iterdump())
    migration.migrate(workspace=root)
    with sqlite3.connect(root / migration.BACKUP_FILE) as backup:
        assert list(backup.iterdump()) == before
    assert migration.migrate(workspace=root)["migration"] == "already applied"
    for identifier in identifiers:
        assert (
            geometries.export(workspace=root, identifier=identifier)
            == source.read_bytes()
        )
    with workspace.connect(workspace=root) as db:
        assert db.execute("SELECT count(*) FROM candidates").fetchone()[0] == 1000
        assert db.execute("SELECT count(*) FROM geometries").fetchone()[0] == 2
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert (
            db.execute(
                "SELECT status FROM execution_attempts WHERE id='legacy-attempt'"
            ).fetchone()[0]
            == "failed"
        )
        assert json.loads(
            db.execute(
                "SELECT details_json FROM results WHERE attempt_id='legacy-attempt'"
            ).fetchone()[0]
        ) == {"error": "preserved failure"}


def test_embedding_charge_radical_and_validation() -> None:
    assert rdkit_geometry.smiles_to_geometry(smiles="[NH4+]")["charge"] == 1
    assert rdkit_geometry.smiles_to_geometry(smiles="[CH3]")["multiplicity"] is None
    assert rdkit_geometry.smiles_to_geometry(smiles="[Fe+2]")["multiplicity"] is None
    with pytest.raises(ValueError, match="Invalid SMILES"):
        rdkit_geometry.smiles_to_geometry(smiles="not smiles")


def test_cache_seed_force_failures_and_inline_storage(catalog: Path) -> None:
    first = embedding.generate(workspace=catalog, value="CCO")
    assert embedding.generate(workspace=catalog, value="CCO") == first
    changed = embedding.generate(workspace=catalog, value="CCO", seed=43)
    forced = embedding.generate(workspace=catalog, value="CCO", force=True)
    assert changed["geometry_id"] != first["geometry_id"]
    assert forced["geometry_id"] != first["geometry_id"]
    assert forced["xyz"] == first["xyz"]
    failure = embedding.generate(workspace=catalog, value="invalid")
    assert "error" in failure
    retry = embedding.generate(workspace=catalog, value="invalid")
    assert "error" in retry
    with workspace.connect(workspace=catalog) as db:
        row = db.execute(
            "SELECT xyz,xyz_hash,xyz_sha256 FROM geometries WHERE id=?",
            (first["geometry_id"],),
        ).fetchone()
        assert row[0] == first["xyz"]
        assert row[1] == scientific.digest(row[0])
        assert row[2] is None
        assert db.execute("SELECT count(*) FROM artifacts").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0


def test_state_override_does_not_mutate_defaults(catalog: Path) -> None:
    unresolved = embedding.generate(workspace=catalog, value="[CH3]")
    assert unresolved["multiplicity"] is None
    resolved = embedding.generate(workspace=catalog, value="[CH3]", multiplicity=2)
    assert resolved["multiplicity"] == 2
    with workspace.connect(workspace=catalog) as db:
        assert (
            db.execute(
                "SELECT multiplicity FROM molecules WHERE smiles='[CH3]'"
            ).fetchone()[0]
            is None
        )
    with pytest.raises(ValueError, match="Resolved"):
        optimization.validate_input(data=unresolved)


def test_parallel_resume_and_shared_identity(catalog: Path) -> None:
    with workspace.connect(workspace=catalog, write=True) as db:
        db.execute(
            "UPDATE candidates SET molecule_id=(SELECT molecule_id FROM candidates WHERE id='501') WHERE id='502'"
        )
    summary = embedding.generate_batch(
        workspace=catalog, workers=2, candidate_ids=["501", "502", "503"]
    )
    assert summary["total_candidates"] == 3
    assert summary["unique_molecules"] == 2
    assert summary["successful_geometries"] == 2
    resumed = embedding.generate_batch(
        workspace=catalog, workers=2, candidate_ids=["501", "502", "503"]
    )
    assert resumed["cache_hits"] == 2
    assert resumed["completed"] == 0
    assert embedding.status(workspace=catalog)["with_initial_geometry"] == 3


def test_identity_rejection_and_database_constraints(catalog: Path) -> None:
    data = embedding.generate(workspace=catalog, value="CCO")
    for modified in (
        {"molecule_id": 1},
        {"geometry_id": "unknown"},
        {"candidate_id": "500"},
        {"xyz": str(data["xyz"]).replace("0.047804", "0.147804")},
    ):
        with pytest.raises(ValueError):
            optimization.register_input(workspace=catalog, data=data | modified)
    with (
        workspace.connect(workspace=catalog, write=True) as db,
        pytest.raises(sqlite3.IntegrityError, match="identity"),
    ):
        scientific.start_job(
            db=db,
            molecule_id=1,
            input_geometry_id=str(data["geometry_id"]),
            arguments={"program": "test", "version": "1", "operation": "test"},
        )


def test_xtb_success_failure_and_cache(catalog: Path, tmp_path: Path) -> None:
    data = embedding.generate(workspace=catalog, value="CCO")
    executable = tmp_path / "xtb-fixture"
    executable.write_text("""#!/bin/sh
if [ "$1" = "--version" ]; then echo 'xtb version 6.7.1'; exit 0; fi
cp geometry.xyz xtbopt.xyz
printf '\\n' >> xtbopt.xyz
printf '| TOTAL ENERGY -5.0 Eh\\nconvergence criteria satisfied\\nGEOMETRY OPTIMIZATION CONVERGED\\nnormal termination of xtb\\n'
""")
    executable.chmod(0o755)
    optimized = optimization.optimize(
        workspace=catalog, data=data, executable=str(executable)
    )
    assert optimized["geometry_id"] != data["geometry_id"]
    assert (
        optimization.optimize(workspace=catalog, data=data, executable=str(executable))
        == optimized
    )
    assert (
        geometries.export(
            workspace=catalog, identifier=str(data["geometry_id"])
        ).decode()
        == data["xyz"]
    )
    prefix = [sys.executable, "-m", "pfas", "--workspace", str(catalog)]
    with subprocess.Popen(
        prefix + ["geometries", "get", "--geometry-id", str(data["geometry_id"])],
        stdout=subprocess.PIPE,
        text=True,
    ) as producer:
        piped = subprocess.run(
            prefix + ["xtb", "--optimize", "--force", "--executable", str(executable)],
            stdin=producer.stdout,
            capture_output=True,
            text=True,
            check=True,
        )
    assert producer.returncode == 0
    assert json.loads(piped.stdout)["xyz"] == optimized["xyz"]
    executable.write_text(
        executable.read_text().replace(
            "GEOMETRY OPTIMIZATION CONVERGED", "not converged"
        )
    )
    failed = optimization.optimize(
        workspace=catalog, data=data, executable=str(executable)
    )
    assert "error" in failed
    assert (Path(str(failed["working_directory"])) / "stdout.log").is_file()
    with workspace.connect(workspace=catalog) as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM geometries").fetchone()[0] == 2


@pytest.mark.parametrize("runtime", ["native", "apptainer"])
@pytest.mark.parametrize("no_save", [False, True])
def test_xtb_missing_executable_stops_before_version_and_execution(
    catalog: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    runtime: str,
    no_save: bool,
) -> None:
    data = embedding.generate(workspace=catalog, value="O")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(data)))

    def forbidden(**kwargs: object) -> None:
        pytest.fail("Unavailable engine reached version probing or execution")

    monkeypatch.setattr(optimization.execution, "get_version", forbidden)
    monkeypatch.setattr(optimization, "_execute", forbidden)
    before = (catalog / workspace.DATABASE_FILE).read_bytes()
    arguments = [
        "--workspace",
        str(catalog),
        "xtb",
        "--optimize",
        "--executable",
        str(tmp_path / "missing-xtb"),
        "--runtime",
        runtime,
    ]
    if no_save:
        arguments.append("--no-save")
    if runtime == "apptainer":
        # A host executable must not establish availability inside the image.
        arguments[arguments.index("--executable") + 1] = sys.executable
        image = tmp_path / "fixture.sif"
        image.touch()
        launcher = tmp_path / "apptainer-fixture"
        launcher.write_text(
            "#!/bin/sh\necho 'container executable missing' >&2\nexit 127\n"
        )
        launcher.chmod(0o755)
        arguments.extend(
            ["--image", str(image), "--container-executable", str(launcher)]
        )
    assert cli.main_from_argv(argv=arguments) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert (
        "executable not found on PATH"
        if runtime == "native"
        else "unavailable in the apptainer runtime"
    ) in captured.err
    assert "--executable " in captured.err
    assert "RuntimeWarning" not in captured.err
    assert not (catalog / optimization.RUN_DIRECTORY).exists()
    assert (catalog / workspace.DATABASE_FILE).read_bytes() == before


@pytest.mark.parametrize("no_save", [False, True])
def test_xtb_nonzero_exit_skips_scientific_validation(
    catalog: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_save: bool,
) -> None:
    data = embedding.generate(workspace=catalog, value="O")
    executable = tmp_path / "failed-xtb"
    executable.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then echo "xtb version 6.7.1"; exit 0; fi\n'
        "echo 'calculation failed' >&2\nexit 42\n"
    )
    executable.chmod(0o755)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Failed process reached scientific output validation")

    monkeypatch.setattr(optimization.xtb, "parse", forbidden)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(data)))
    arguments = [
        "--workspace",
        str(catalog),
        "xtb",
        "--optimize",
        "--executable",
        str(executable),
    ]
    if no_save:
        arguments.append("--no-save")
    assert cli.main_from_argv(argv=arguments) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["error"] == "xTB exited with status 42: calculation failed"
    if not no_save:
        assert (Path(result["working_directory"]) / optimization.STDERR_FILE).is_file()


def test_cli_results_and_invalid_options(
    catalog: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prefix = ["--workspace", str(catalog)]
    assert cli.main_from_argv(argv=prefix + ["rdkit", "CCO"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["smiles"] == "CCO"
    assert (
        cli.main_from_argv(
            argv=prefix + ["geometries", "get", "--geometry-id", data["geometry_id"]]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["xyz"] == data["xyz"]
    for arguments in (
        ["rdkit", "CCO", "--all"],
        ["rdkit", "--all", "--charge", "1"],
        ["rdkit", "CCO", "--workers", "2"],
        ["rdkit", "status", "--seed", "1"],
        ["rdkit", "--all", "--workers", "0"],
    ):
        assert cli.main_from_argv(argv=prefix + arguments) == 1
        assert capsys.readouterr().out == ""


def test_batch_failures_unresolved_and_retry(
    catalog: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with workspace.connect(workspace=catalog, write=True) as db:
        for candidate, smiles in (("501", "[CH3]"), ("502", "invalid"), ("503", "CCO")):
            db.execute(
                "UPDATE molecules SET smiles=? WHERE id=(SELECT molecule_id FROM candidates WHERE id=?)",
                (smiles, candidate),
            )
    first = embedding.generate_batch(
        workspace=catalog, workers=2, candidate_ids=["501", "502", "503"]
    )
    assert first["successful_geometries"] == 2
    assert first["unresolved_states"] == 1
    assert first["failed"] == 1
    resumed = embedding.generate_batch(
        workspace=catalog, workers=2, candidate_ids=["501", "502", "503"]
    )
    assert resumed["cache_hits"] == 2
    assert resumed["completed"] == 1
    assert resumed["failed"] == 1

    with workspace.connect(workspace=catalog, write=True) as db:
        db.execute("DELETE FROM candidates WHERE id NOT IN ('501','502','503')")
    assert (
        cli.main_from_argv(
            argv=["--workspace", str(catalog), "rdkit", "--all", "--workers", "2"]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["failed"] == 1


def test_candidate_500_preparation_only(catalog: Path) -> None:
    data = embedding.generate(workspace=catalog, value="500")
    molecule_id, geometry_id, molecular = optimization.register_input(
        workspace=catalog, data=data
    )
    assert data["candidate_id"] == "500"
    assert molecule_id == 502
    assert geometry_id == data["geometry_id"]
    assert molecular["xyz"].splitlines()[0] == "126"


def test_manual_geometry_is_inline_and_immutable(catalog: Path, tmp_path: Path) -> None:
    source = tmp_path / "water.xyz"
    source.write_bytes(b"3\r\nexact evidence\r\nO 0 0 0\r\nH 0 0 1\r\nH 1 0 0\r\n")
    record = geometries.add(
        workspace=catalog,
        xyz=source,
        system="reference",
        provenance={"source": "test"},
        molecule_id=int(
            str(embedding.generate(workspace=catalog, value="O")["molecule_id"])
        ),
    )
    assert (
        geometries.export(workspace=catalog, identifier=str(record["id"]))
        == source.read_bytes()
    )
    assert record["xyz_sha256"] is None
    assert workspace.verify(workspace=catalog)["artifacts_verified"] == 1
    with workspace.connect(workspace=catalog, write=True) as db:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            db.execute(
                "UPDATE geometries SET xyz=? WHERE id=?", ("corrupted", record["id"])
            )
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            db.execute("DELETE FROM geometries WHERE id=?", (record["id"],))
    assert workspace.verify(workspace=catalog)["integrity"] == "ok"


def test_interim_v3_migration_preserves_job_history(tmp_path: Path) -> None:
    workspace.initialize(workspace=tmp_path)
    with sqlite3.connect(tmp_path / workspace.DATABASE_FILE) as db:
        db.execute("BEGIN IMMEDIATE")
        migration._upgrade_v2(db=db, workspace=tmp_path)
        db.execute("PRAGMA user_version=3")
        xyz = "3\ninterim evidence\nO 0 0 0\nH 0 0 1\nH 1 0 0\n"
        db.execute(
            """INSERT INTO geometries
            (id,molecule_id,system_label,original_filename,periodicity_json,provenance_json,created_at,xyz,xyz_hash)
            VALUES ('interim',1,'test','inline.xyz','[false,false,false]','{}','original-time',?,?)""",
            (xyz, scientific.digest(xyz)),
        )
        db.execute("""INSERT INTO jobs(molecule_id,output_geometry_id,program,program_version,operation,
            arguments_json,input_hash,status,started_at)
            VALUES (1,'interim','rdkit','original-version','embedding','{"seed":42,"charge":0,"multiplicity":1}',
                    'original-hash','succeeded','original-time')""")
    migration.migrate(workspace=tmp_path)
    with workspace.connect(workspace=tmp_path) as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1
        geometry = db.execute("SELECT * FROM geometries WHERE id='interim'").fetchone()
        assert geometry["created_by"] == "rdkit"
        assert geometry["program_version"] == "original-version"
        assert geometry["xyz"] == xyz
        assert json.loads(geometry["parameters_json"])["seed"] == 42
    assert (tmp_path / "catalog.v3.backup.sqlite").is_file()


def test_xtb_default_missing_image_fails_before_probe(
    catalog: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = embedding.generate(workspace=catalog, value="O")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(data)))
    monkeypatch.chdir(tmp_path)
    original = Path.is_file

    def is_file(path: Path) -> bool:
        return False if path.name == "xtb.sif" else original(path)

    def forbidden(**kwargs: object) -> None:
        pytest.fail("Missing image reached an engine probe")

    monkeypatch.setattr(Path, "is_file", is_file)
    monkeypatch.setattr(optimization.execution, "is_available", forbidden)
    assert (
        cli.main_from_argv(
            argv=[
                "--workspace",
                str(catalog),
                "xtb",
                "--optimize",
                "--runtime",
                "apptainer",
                "--no-save",
            ]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert not captured.out
    assert "xTB container image not found:\n  containers/xtb.sif" in captured.err
    assert not (catalog / optimization.RUN_DIRECTORY).exists()
