"""Catalog fixtures are dataset records, never invented scientific results."""

import csv
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from dashboard.core import candidates as dashboard
from pfas.app import cli
from pfas.core import candidates, legacy, workspace

SOURCE = Path("shivani_ml_models/cluster_centers.csv")


@pytest.fixture
def catalog(tmp_path: Path) -> Path:
    target = tmp_path / "workspace"
    workspace.initialize(workspace=target)
    return target


def test_full_seed_preserves_every_source_field(catalog: Path) -> None:
    with SOURCE.open(newline="") as stream:
        original = list(csv.DictReader(stream))
    assert len(original) == 1000
    with workspace.connect(workspace=catalog) as db:
        stored = db.execute(
            "SELECT source_row_json FROM candidates ORDER BY rowid"
        ).fetchall()
        assert [json.loads(row[0]) for row in stored] == original
        source = db.execute("SELECT * FROM data_sources").fetchone()
        assert source["artifact_sha256"] == workspace.hash_file(path=SOURCE)
        assert source["revision"] == "db84bb75c63ede7f95fbafe18c321051ad18bfce"
        assert source["imported_at"]
        reference = db.execute(
            "SELECT * FROM reference_molecules WHERE id='tfa'"
        ).fetchone()
        assert reference
        assert not db.execute("SELECT 1 FROM candidates WHERE id='tfa'").fetchone()


def test_idempotence_and_conflict_rollback(catalog: Path, tmp_path: Path) -> None:
    assert candidates.import_candidates(workspace=catalog, path=SOURCE)[
        "already_imported"
    ]
    changed = tmp_path / "changed.csv"
    changed.write_text(
        "cluster,n_points,medoid_CID,medoid_SMILES\nnew,1,1,C\n500,2,2,N\n"
    )
    with pytest.raises(ValueError, match="identity conflict: 500"):
        candidates.import_candidates(workspace=catalog, path=changed)
    with workspace.connect(workspace=catalog) as db:
        assert db.execute("SELECT count(*) FROM candidates").fetchone()[0] == 1000
        assert db.execute("SELECT count(*) FROM data_sources").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM artifacts").fetchone()[0] == 1
        assert not db.execute(
            "SELECT 1 FROM molecules WHERE pubchem_cid='1'"
        ).fetchone()


def test_queries_never_read_csv(catalog: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original_open = Path.open

    def no_csv(
        self: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> object:
        if self.suffix == ".csv":
            raise AssertionError("Runtime CSV read")
        return original_open(self, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(Path, "open", no_csv)
    monkeypatch.setenv(workspace.WORKSPACE_ENV, str(catalog))
    assert len(dashboard.load()) == 1000
    for identifier in ("500", "501"):
        record = candidates.inventory(workspace=catalog, identifier=identifier)
        assert record["id"] == identifier
        assert record["results"] == []
        assert record["calculations"] == []
        assert record["artifacts"]


def test_constraints_and_rollback(catalog: Path) -> None:
    with (
        pytest.raises(sqlite3.IntegrityError),
        workspace.connect(workspace=catalog, write=True) as db,
    ):
        db.execute("INSERT INTO molecules(pubchem_cid,smiles) VALUES ('new','C')")
        db.execute("INSERT INTO reference_molecules VALUES ('bad', -1, '{}')")
    with workspace.connect(workspace=catalog) as db:
        assert not db.execute(
            "SELECT 1 FROM molecules WHERE pubchem_cid='new'"
        ).fetchone()


def test_artifact_dedup_and_corruption(catalog: Path, tmp_path: Path) -> None:
    file = tmp_path / "input.in"
    file.write_bytes(b"synthetic input\n")
    with workspace.connect(workspace=catalog, write=True) as db:
        first = workspace.put_artifact(db=db, workspace=catalog, source=file)
        second = workspace.put_artifact(db=db, workspace=catalog, source=file)
        assert first == second
        assert db.execute("SELECT count(*) FROM artifacts").fetchone()[0] == 2
    assert workspace.verify(workspace=catalog)["artifacts_verified"] == 2
    artifact = workspace.artifact_path(workspace=catalog, sha=first)
    artifact.chmod(0o644)
    artifact.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity failure"):
        workspace.verify(workspace=catalog)


def test_relocation(catalog: Path, tmp_path: Path) -> None:
    relocated = tmp_path / "moved"
    catalog.rename(relocated)
    assert workspace.verify(workspace=relocated)["integrity"] == "ok"
    assert candidates.inventory(workspace=relocated, identifier="500")["id"] == "500"


def test_init_never_overwrites(catalog: Path) -> None:
    before = workspace.hash_file(path=catalog / workspace.DATABASE_FILE)
    with pytest.raises(FileExistsError):
        workspace.initialize(workspace=catalog)
    assert workspace.hash_file(path=catalog / workspace.DATABASE_FILE) == before


def test_cli_stdin_is_server_independent(catalog: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pfas",
            "--workspace",
            str(catalog),
            "candidates",
            "show",
            "--ids-from",
            "-",
        ],
        input="500\n501\n",
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stderr == ""
    assert [record["candidate_id"] for record in json.loads(completed.stdout)] == [
        "500",
        "501",
    ]
    imported = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pfas.core import candidates; import sys; assert 'fastapi' not in sys.modules; assert 'dashboard' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert imported.returncode == 0, imported.stderr


def test_cli_missing_candidate_and_conflicting_input(
    catalog: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        cli.main_from_argv(
            argv=["--workspace", str(catalog), "candidates", "show", "missing"]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Unknown candidate" in captured.err
    assert (
        cli.main_from_argv(
            argv=[
                "--workspace",
                str(catalog),
                "candidates",
                "show",
                "500",
                "--ids-from",
                "-",
            ]
        )
        == 1
    )


def test_explicit_missing_workspace_never_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing"
    monkeypatch.setenv(workspace.WORKSPACE_ENV, str(missing))
    assert workspace.read_workspace() == missing
    with pytest.raises(sqlite3.OperationalError):
        candidates.list_candidates(workspace=missing)


def test_legacy_report_is_non_destructive(tmp_path: Path) -> None:
    database = tmp_path / "tasks.sqlite"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE tasks(id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        db.execute("CREATE TABLE artifacts(id TEXT PRIMARY KEY, path TEXT NOT NULL)")
        db.execute(
            "INSERT INTO tasks VALUES ('original', ?)",
            (json.dumps({"status": "running", "candidate": "500"}),),
        )
    before = workspace.hash_file(path=database)
    report = legacy.report(database=database)
    assert report["dry_run"] is True
    assert report["task_states"] == {"running": 1}
    assert workspace.hash_file(path=database) == before
