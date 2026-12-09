"""Candidate import and scientific inventory, independent of HTTP and job managers."""

import csv
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from pfas.core import workspace as storage

type JSON = None | bool | int | float | str | list[JSON] | dict[str, JSON]
REQUIRED_COLUMNS = frozenset({"cluster", "n_points", "medoid_CID", "medoid_SMILES"})
REFERENCE_ID = "tfa"
REFERENCE_CID = "8442"
REFERENCE_SMILES = "O=C(O)C(F)(F)F"
REFERENCE_FIELDS = {"name": "Neutral trifluoroacetic acid", "formula": "C2HF3O2"}


def encode(*, value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def records(
    *, db: sqlite3.Connection, sql: str, args: tuple[str, ...] = ()
) -> list[dict[str, JSON]]:
    return [
        {
            key.removesuffix("_json"): json.loads(row[key])
            if key.endswith("_json") and row[key] is not None
            else row[key]
            for key in row.keys()  # noqa: SIM118 - sqlite3.Row iterates values
        }
        for row in db.execute(sql, args)
    ]


def import_candidates(
    *, workspace: Path, path: Path, revision: str | None = None
) -> dict[str, JSON]:
    with storage.connect(workspace=workspace, write=True) as db:
        sha = storage.put_artifact(db=db, workspace=workspace, source=path)
        if db.execute("SELECT 1 FROM data_sources WHERE id=?", (sha,)).fetchone():
            return {"source_id": sha, "imported": 0, "already_imported": True}
        db.execute(
            "INSERT INTO data_sources VALUES (?, ?, ?, ?, ?)",
            (sha, path.name, sha, revision, datetime.now(UTC).isoformat()),
        )
        archived = storage.artifact_path(workspace=workspace, sha=sha)
        with archived.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            if not REQUIRED_COLUMNS.issubset(columns) or len(columns) != len(
                set(columns)
            ):
                raise ValueError("Missing or duplicate candidate source columns")
            count = 0
            for row in reader:
                _import_row(db=db, row=row, source_id=sha)
                count += 1
        return {"source_id": sha, "imported": count, "already_imported": False}


def _import_row(*, db: sqlite3.Connection, row: dict[str, str], source_id: str) -> None:
    if (
        None in row
        or None in row.values()
        or not all(row[key].strip() for key in REQUIRED_COLUMNS)
    ):
        raise ValueError("Invalid candidate source row")
    identifier, cid, smiles = (
        row[key] for key in ("cluster", "medoid_CID", "medoid_SMILES")
    )
    if (
        identifier == REFERENCE_ID
        or db.execute("SELECT 1 FROM candidates WHERE id=?", (identifier,)).fetchone()
    ):
        raise ValueError(
            f"Candidate identity conflict: {identifier}; existing data was not replaced"
        )
    db.execute(
        "INSERT OR IGNORE INTO molecules(pubchem_cid, smiles) VALUES (?, ?)",
        (cid, smiles),
    )
    inline_schema = (
        db.execute("PRAGMA user_version").fetchone()[0] == storage.INLINE_SCHEMA_VERSION
    )
    molecule_query = (
        "SELECT id FROM molecules WHERE smiles=?"
        if inline_schema
        else "SELECT id FROM molecules WHERE pubchem_cid=? AND smiles=?"
    )
    molecule_id = db.execute(
        molecule_query, (smiles,) if inline_schema else (cid, smiles)
    ).fetchone()[0]
    features = {key: value for key, value in row.items() if key not in REQUIRED_COLUMNS}
    db.execute(
        "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?)",
        (
            identifier,
            molecule_id,
            source_id,
            int(row["n_points"]),
            encode(value=features),
            encode(value=row),
        ),
    )


def list_candidates(*, workspace: Path) -> list[dict[str, JSON]]:
    with storage.connect(workspace=workspace) as db:
        return records(
            db=db,
            sql="""SELECT c.id, m.pubchem_cid, m.smiles, c.cluster_size
            FROM candidates c JOIN molecules m ON m.id=c.molecule_id ORDER BY c.rowid""",
        )


def candidate(*, db: sqlite3.Connection, identifier: str) -> dict[str, JSON]:
    found = records(
        db=db,
        sql="""SELECT c.*, m.pubchem_cid, m.smiles FROM candidates c
        JOIN molecules m ON m.id=c.molecule_id WHERE c.id=?""",
        args=(identifier,),
    )
    if not found:
        raise ValueError(f"Unknown candidate: {identifier}")
    return found[0]


def inventory(*, workspace: Path, identifier: str) -> dict[str, JSON]:
    with storage.connect(workspace=workspace) as db:
        origin = candidate(db=db, identifier=identifier)
        geometries = records(
            db=db,
            sql="""SELECT * FROM geometries WHERE candidate_id=? OR molecule_id=
                (SELECT molecule_id FROM candidates WHERE id=?) ORDER BY created_at, id""",
            args=(identifier, identifier),
        )
        ensembles = records(
            db=db,
            sql="SELECT * FROM ensembles WHERE candidate_id=? ORDER BY created_at, id",
            args=(identifier,),
        )
        calculations = records(
            db=db,
            sql="""SELECT c.* FROM calculations c
            LEFT JOIN geometries g ON g.id=c.geometry_id LEFT JOIN ensembles e ON e.id=c.ensemble_id
            WHERE g.candidate_id=? OR e.candidate_id=? ORDER BY c.created_at, c.id""",
            args=(identifier, identifier),
        )
        attempts, results = _execution_inventory(db=db, identifier=identifier)
        sources = records(
            db=db,
            sql="SELECT * FROM data_sources WHERE id=?",
            args=(str(origin["source_id"]),),
        )
        result: dict[str, JSON] = origin | {
            "history_scope": "catalog_only; existing managed-job history has not been imported",
            "data_source": sources[0],
            "geometries": list(geometries),
            "ensembles": list(ensembles),
            "calculations": list(calculations),
            "attempts": list(attempts),
            "results": list(results),
            "artifacts": list(_artifacts(db=db, identifier=identifier)),
        }
        if (
            db.execute("PRAGMA user_version").fetchone()[0]
            == storage.INLINE_SCHEMA_VERSION
        ):
            result["jobs"] = list(
                records(
                    db=db,
                    sql="""SELECT * FROM jobs WHERE molecule_id=
                (SELECT molecule_id FROM candidates WHERE id=?) ORDER BY id""",
                    args=(identifier,),
                )
            )
            molecule = db.execute(
                "SELECT charge,multiplicity FROM molecules WHERE id=?",
                (origin["molecule_id"],),
            ).fetchone()
            result.update(
                charge=molecule["charge"], multiplicity=molecule["multiplicity"]
            )
        return result


def _execution_inventory(
    *, db: sqlite3.Connection, identifier: str
) -> tuple[list[dict[str, JSON]], list[dict[str, JSON]]]:
    subject = """FROM execution_attempts a JOIN calculations c ON c.id=a.calculation_id
        LEFT JOIN geometries g ON g.id=c.geometry_id LEFT JOIN ensembles e ON e.id=c.ensemble_id"""
    condition = (
        " WHERE g.candidate_id=? OR e.candidate_id=? ORDER BY a.created_at, a.id"
    )
    attempts = records(
        db=db, sql="SELECT a.* " + subject + condition, args=(identifier, identifier)
    )
    results = records(
        db=db,
        sql="SELECT r.*, a.calculation_id "
        + subject
        + " JOIN results r ON r.attempt_id=a.id"
        + condition,
        args=(identifier, identifier),
    )
    return attempts, results


def _artifacts(*, db: sqlite3.Connection, identifier: str) -> list[dict[str, JSON]]:
    return records(
        db=db,
        sql="""WITH subject_calculations AS (
        SELECT c.id FROM calculations c LEFT JOIN geometries g ON g.id=c.geometry_id
        LEFT JOIN ensembles e ON e.id=c.ensemble_id WHERE g.candidate_id=? OR e.candidate_id=?
    ), links AS (
        SELECT d.artifact_sha256 AS sha, d.name AS name, 'dataset' AS role FROM data_sources d
        JOIN candidates c ON c.source_id=d.id WHERE c.id=?
        UNION SELECT xyz_sha256, id, 'geometry' FROM geometries WHERE candidate_id=?
        UNION SELECT artifact_sha256, name, 'input' FROM calculation_inputs
        WHERE calculation_id IN (SELECT id FROM subject_calculations)
        UNION SELECT t.artifact_sha256, t.name, 'output' FROM attempt_artifacts t
        JOIN execution_attempts a ON a.id=t.attempt_id WHERE a.calculation_id IN (SELECT id FROM subject_calculations)
    ) SELECT a.*, links.name, links.role FROM artifacts a JOIN links ON a.sha256=links.sha
    ORDER BY links.role, links.name""",
        args=(identifier, identifier, identifier, identifier),
    )


def dashboard_candidates(*, workspace: Path) -> list[dict[str, str | dict[str, str]]]:
    """Compatibility shape; source rows remain strings, including cluster averages."""
    with storage.connect(workspace=workspace) as db:
        rows = db.execute("""SELECT c.id, c.source_row_json, m.pubchem_cid, m.smiles
            FROM candidates c JOIN molecules m ON m.id=c.molecule_id ORDER BY c.rowid""")
        return [
            {
                "id": row[0],
                "fields": json.loads(row[1]),
                "cid": row[2],
                "smiles": row[3],
            }
            for row in rows
        ]
