"""Explicit, backed-up v2/v3 → v4 scientific catalog migration."""

import sqlite3
from pathlib import Path

from pfas.core import workspace as storage

VERSION = storage.INLINE_SCHEMA_VERSION
BACKUP_FILE = "catalog.v2.backup.sqlite"


def migrate(*, workspace: Path) -> dict[str, str | int]:
    workspace = workspace.resolve()
    path = workspace / storage.DATABASE_FILE
    with sqlite3.connect(path.as_uri() + "?mode=rw", uri=True) as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == VERSION:
            return {"schema_version": VERSION, "migration": "already applied"}
        if version not in (2, 3, 4):
            raise ValueError("Migration requires catalog schema v2, v3 or v4")
        backup = workspace / (
            BACKUP_FILE if version == 2 else f"catalog.v{version}.backup.sqlite"
        )
        with backup.open("xb"):
            pass
        with sqlite3.connect(backup) as destination:
            db.backup(destination)
        _upgrade(db=db, workspace=workspace, version=version)
    return {"schema_version": VERSION, "backup": str(backup)}


def _upgrade(*, db: sqlite3.Connection, workspace: Path, version: int) -> None:
    # Rebuild in place with FK enforcement disabled only for the table swap.
    db.execute("PRAGMA foreign_keys=OFF")
    try:
        db.execute("BEGIN IMMEDIATE")
        if version == 2:
            _upgrade_v2(db=db, workspace=workspace)
        if version < 4:
            _apply_sql(db=db, filename="geometry_provenance.sql")
            _import_geometry_provenance(db=db)
            _apply_sql(db=db, filename="geometry_constraints.sql")
        _apply_sql(db=db, filename="molecular_lineage.sql")
        if db.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("Migration foreign-key validation failed")
        db.execute(f"PRAGMA user_version={VERSION}")
        db.commit()
    except BaseException:
        db.rollback()
        raise


def _inline_evidence(*, db: sqlite3.Connection, workspace: Path) -> None:
    for identifier, sha in db.execute(
        "SELECT id, xyz_sha256 FROM geometries"
    ).fetchall():
        path = storage.artifact_path(workspace=workspace, sha=sha)
        if storage.hash_file(path=path) != sha:
            raise ValueError(f"Corrupt geometry evidence: {identifier}")
        db.execute(
            "UPDATE geometries SET xyz=?, xyz_hash=? WHERE id=?",
            (path.read_bytes().decode("utf-8"), sha, identifier),
        )


def _allow_unknown_cid(*, db: sqlite3.Connection) -> None:
    sql = db.execute("SELECT sql FROM sqlite_master WHERE name='molecules'").fetchone()[
        0
    ]
    sql = sql.replace("CREATE TABLE molecules", "CREATE TABLE molecules_new", 1)
    sql = sql.replace("pubchem_cid TEXT NOT NULL", "pubchem_cid TEXT")
    db.execute(sql)
    db.execute("INSERT INTO molecules_new SELECT * FROM molecules")
    db.execute("DROP TABLE molecules")
    db.execute("ALTER TABLE molecules_new RENAME TO molecules")


def _upgrade_v2(*, db: sqlite3.Connection, workspace: Path) -> None:
    db.execute("ALTER TABLE molecules ADD COLUMN charge INTEGER")
    db.execute(
        "ALTER TABLE molecules ADD COLUMN multiplicity INTEGER CHECK(multiplicity > 0)"
    )
    _allow_unknown_cid(db=db)
    db.execute("CREATE UNIQUE INDEX molecules_smiles ON molecules(smiles)")
    sql = db.execute(
        "SELECT sql FROM sqlite_master WHERE name='geometries'"
    ).fetchone()[0]
    sql = sql.replace("CREATE TABLE geometries", "CREATE TABLE geometries_new", 1)
    sql = sql.replace("xyz_sha256 TEXT NOT NULL", "xyz_sha256 TEXT")
    db.execute(sql)
    db.execute("INSERT INTO geometries_new SELECT * FROM geometries")
    db.execute("DROP TABLE geometries")
    db.execute("ALTER TABLE geometries_new RENAME TO geometries")
    db.execute("ALTER TABLE geometries ADD COLUMN xyz TEXT")
    db.execute("ALTER TABLE geometries ADD COLUMN xyz_hash TEXT")
    _inline_evidence(db=db, workspace=workspace)
    _apply_sql(db=db, filename="jobs_v3.sql")


def _apply_sql(*, db: sqlite3.Connection, filename: str) -> None:
    for statement in (
        Path(__file__).with_name(filename).read_text().split("-- statement\n")
    ):
        if statement.strip():
            db.execute(statement)


def _import_geometry_provenance(*, db: sqlite3.Connection) -> None:
    # Retain historical jobs unchanged; their first producing record supplies a
    # basic geometry description. New preparation operations never create jobs.
    db.execute("""UPDATE geometries SET
        created_by=coalesce((SELECT program FROM jobs WHERE output_geometry_id=geometries.id AND status='succeeded' ORDER BY id LIMIT 1),'manual'),
        program_version=(SELECT program_version FROM jobs WHERE output_geometry_id=geometries.id AND status='succeeded' ORDER BY id LIMIT 1),
        parameters_json=coalesce((SELECT arguments_json FROM jobs WHERE output_geometry_id=geometries.id AND status='succeeded' ORDER BY id LIMIT 1),provenance_json),
        parent_geometry_id=coalesce(parent_geometry_id,(SELECT input_geometry_id FROM jobs WHERE output_geometry_id=geometries.id AND status='succeeded' ORDER BY id LIMIT 1))""")
