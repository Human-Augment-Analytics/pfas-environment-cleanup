"""Inline molecular geometries and append-only scientific job evidence."""

import getpass
import hashlib
import json
import sqlite3
import sys
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import NotRequired, TypedDict

from engine_cli import metadata
from pfas.core import candidates, coordinates
from pfas.core import workspace as storage

DEFAULT_XTB_TIMEOUT = 3600

SUCCESS = "succeeded"
FAILED = "failed"
RUNNING = "running"


class MolecularData(TypedDict):
    smiles: str
    xyz: str
    charge: int | None
    multiplicity: int | None
    secondary_smiles: NotRequired[str]
    fragment_boundary: NotRequired[int]


def now() -> str:
    return datetime.now(UTC).isoformat()


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def computation_hash(arguments: dict[str, object]) -> str:
    return digest(
        candidates.encode(
            value={
                key: value
                for key, value in arguments.items()
                if key not in ("git_commit", "git_dirty", "implementation")
            }
        )
    )


@dataclass(frozen=True, kw_only=True)
class ExecutionPolicy:
    git_commit: str
    git_dirty: bool
    save: bool
    bypass_cache: bool

    def provenance(self) -> dict[str, object]:
        return {"git_commit": self.git_commit, "git_dirty": self.git_dirty}


def execution_policy(*, force: bool = False, no_save: bool = False) -> ExecutionPolicy:
    """Resolve policy before any computational registration, cache lookup or execution."""
    state = metadata.repository_state(repository=Path(__file__).parents[2])
    revision, dirty = state["revision"], state["dirty"]
    if not isinstance(revision, str) or type(dirty) is not bool:
        raise ValueError("Cannot determine Git commit and working tree status")
    if dirty and not force:
        raise ValueError("Git working tree is dirty; supply --force to execute")
    save = not (dirty or no_save)
    if not save:
        reason = (
            "dirty Git tree; exact source reproducibility is not guaranteed; "
            if dirty
            else ""
        )
        print(
            f"Warning: nonpersistent development mode; {reason}no database writes or cache reuse.",
            file=sys.stderr,
        )
    return ExecutionPolicy(
        git_commit=revision, git_dirty=dirty, save=save, bypass_cache=force or not save
    )


def require_current(*, workspace: Path) -> None:
    with storage.connect(workspace=workspace) as db:
        if (
            db.execute("PRAGMA user_version").fetchone()[0]
            != storage.INLINE_SCHEMA_VERSION
        ):
            raise ValueError(
                "Run python -m pfas catalog migrate before scientific writes"
            )


def resolve(*, db: sqlite3.Connection, value: str) -> tuple[int, str, str | None]:
    if value.startswith("molecule:"):
        row = db.execute(
            "SELECT id,smiles FROM molecules WHERE id=?", (int(value.split(":")[1]),)
        ).fetchone()
        if row is None:
            raise ValueError("Unknown molecular species")
        return row[0], row[1], None
    if value.isdecimal():
        row = db.execute(
            "SELECT m.id,m.smiles FROM candidates c JOIN molecules m ON m.id=c.molecule_id WHERE c.id=?",
            (value,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown cluster candidate: {value}")
        return row[0], row[1], value
    db.execute(
        "INSERT OR IGNORE INTO molecules(pubchem_cid,smiles) VALUES (NULL,?)", (value,)
    )
    row = db.execute(
        "SELECT id,smiles FROM molecules WHERE smiles=?", (value,)
    ).fetchone()
    return row[0], row[1], None


def insert_geometry(
    *,
    db: sqlite3.Connection,
    molecule_id: int,
    xyz: str,
    created_by: str = "manual",
    program_version: str | None = None,
    parameters: dict[str, object] | None = None,
    parent_geometry_id: str | None = None,
    secondary_molecule_id: int | None = None,
    secondary_parent_geometry_id: str | None = None,
    fragment_boundary: int | None = None,
) -> str:
    frames = coordinates.ensemble(xyz)
    if len(frames) != 1:
        raise ValueError("A molecular geometry requires exactly one XYZ frame")
    validate_boundary(
        atom_count=len(frames[0].elements),
        secondary_molecule_id=secondary_molecule_id,
        fragment_boundary=fragment_boundary,
    )
    identifier = uuid.uuid4().hex
    db.execute(
        """INSERT INTO geometries
        (id,molecule_id,secondary_molecule_id,fragment_boundary,system_label,original_filename,
         periodicity_json,provenance_json,created_at,xyz,xyz_hash,created_by,program_version,
         parameters_json,parent_geometry_id,secondary_parent_geometry_id)
        VALUES (?,?,?,?,'molecule','inline.xyz','[false,false,false]','{}',?,?,?,?,?,?,?,?)""",
        (
            identifier,
            molecule_id,
            secondary_molecule_id,
            fragment_boundary,
            now(),
            xyz,
            digest(xyz),
            created_by,
            program_version,
            candidates.encode(value=parameters or {}),
            parent_geometry_id,
            secondary_parent_geometry_id,
        ),
    )
    return identifier


def validate_boundary(
    *, atom_count: int, secondary_molecule_id: int | None, fragment_boundary: int | None
) -> None:
    if (secondary_molecule_id is None) != (fragment_boundary is None):
        raise ValueError(
            "A complex requires both secondary molecule and fragment boundary"
        )
    if fragment_boundary is not None and (
        type(fragment_boundary) is not int or not 0 < fragment_boundary < atom_count
    ):
        raise ValueError(
            "Fragment boundary must separate two nonempty ordered components"
        )


def cached_geometry(
    *, db: sqlite3.Connection, arguments: dict[str, object]
) -> sqlite3.Row | None:
    return db.execute(
        """SELECT * FROM geometries WHERE created_by=?
        AND json_extract(parameters_json,'$.input_hash')=?
        AND coalesce(json_extract(parameters_json,'$.git_dirty'),0)=0 ORDER BY rowid DESC LIMIT 1""",
        (arguments["program"], computation_hash(arguments)),
    ).fetchone()


def geometry_record(*, db: sqlite3.Connection, geometry_id: str) -> dict[str, object]:
    row = db.execute(
        """SELECT g.*,m.smiles,m.charge,m.multiplicity,s.smiles AS secondary_smiles
        FROM geometries g JOIN molecules m ON m.id=g.molecule_id
        LEFT JOIN molecules s ON s.id=g.secondary_molecule_id WHERE g.id=?""",
        (geometry_id,),
    ).fetchone()
    if row is None:
        raise ValueError(
            "Unknown geometry or unresolved identity; use geometries export for raw evidence"
        )
    parameters = json.loads(row["parameters_json"] or "{}")
    result: dict[str, object] = {
        "geometry_id": row["id"],
        "molecule_id": row["molecule_id"],
        "smiles": row["smiles"],
        "xyz": row["xyz"],
        "charge": parameters.get("charge", row["charge"]),
        "multiplicity": parameters.get("multiplicity", row["multiplicity"]),
        "created_by": row["created_by"],
        "parent_geometry_id": row["parent_geometry_id"],
        "parameters": parameters,
    }
    if row["secondary_molecule_id"] is not None:
        result.update(
            secondary_molecule_id=row["secondary_molecule_id"],
            secondary_smiles=row["secondary_smiles"],
            fragment_boundary=row["fragment_boundary"],
            secondary_parent_geometry_id=row["secondary_parent_geometry_id"],
        )
    if "component_states" in parameters:
        result["component_states"] = parameters["component_states"]
    return result


def start_job(
    *,
    db: sqlite3.Connection,
    molecule_id: int,
    arguments: dict[str, object],
    input_geometry_id: str | None = None,
    executable: str | None = None,
    argv: list[str] | None = None,
    environment: dict[str, str] | None = None,
) -> int:
    state = metadata.repository_state(repository=Path(__file__).parents[2])
    cursor = db.execute(
        """INSERT INTO jobs
        (molecule_id,input_geometry_id,program,program_version,operation,arguments_json,input_hash,
         executable,argv_json,environment_json,git_commit,git_dirty,status,username,started_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            molecule_id,
            input_geometry_id,
            arguments["program"],
            arguments["version"],
            arguments["operation"],
            candidates.encode(value=arguments),
            computation_hash(arguments),
            executable,
            candidates.encode(value=argv),
            candidates.encode(value=environment),
            state["revision"],
            state["dirty"],
            RUNNING,
            getpass.getuser(),
            now(),
        ),
    )
    assert cursor.lastrowid is not None
    return cursor.lastrowid


def finish_job(
    *,
    db: sqlite3.Connection,
    job_id: int,
    outputs: dict[str, object],
    geometry_id: str | None = None,
    status: str = SUCCESS,
) -> None:
    db.execute(
        "UPDATE jobs SET output_geometry_id=?,outputs_json=?,status=?,finished_at=? WHERE id=?",
        (geometry_id, candidates.encode(value=outputs), status, now(), job_id),
    )


def cached_job(
    *, db: sqlite3.Connection, arguments: dict[str, object]
) -> sqlite3.Row | None:
    return db.execute(
        """SELECT * FROM jobs WHERE input_hash=? AND status=?
        AND output_geometry_id IS NOT NULL ORDER BY id DESC LIMIT 1""",
        (computation_hash(arguments), SUCCESS),
    ).fetchone()


def molecular_record(*, db: sqlite3.Connection, job: sqlite3.Row) -> dict[str, object]:
    row = db.execute(
        "SELECT g.*,m.smiles FROM geometries g JOIN molecules m ON m.id=g.molecule_id WHERE g.id=?",
        (job["output_geometry_id"],),
    ).fetchone()
    arguments = json.loads(job["arguments_json"])
    return {
        "molecule_id": row["molecule_id"],
        "geometry_id": row["id"],
        "smiles": row["smiles"],
        "xyz": row["xyz"],
        "charge": arguments["charge"],
        "multiplicity": arguments["multiplicity"],
        "job_id": job["id"],
    }


def get_geometry(
    *,
    workspace: Path,
    candidate_id: str | None = None,
    geometry_id: str | None = None,
    method: str = "rdkit",
) -> dict[str, object]:
    with storage.connect(workspace=workspace) as db:
        if geometry_id is None:
            row = db.execute(
                """SELECT g.id FROM geometries g JOIN candidates c ON c.molecule_id=g.molecule_id
                WHERE c.id=? AND g.created_by=? AND g.secondary_molecule_id IS NULL
                ORDER BY g.rowid DESC LIMIT 1""",
                (candidate_id, method),
            ).fetchone()
            if row is None:
                raise ValueError("No matching prepared geometry")
            geometry_id = row["id"]
        result = geometry_record(db=db, geometry_id=geometry_id)
        if candidate_id:
            result["candidate_id"] = candidate_id
        return result


def list_geometries(
    *, workspace: Path, candidate_id: str, verbose: bool = False, xyz: bool = False
) -> list[dict[str, object]]:
    with storage.connect(workspace=workspace) as db:
        rows = db.execute(
            """SELECT g.id FROM geometries g JOIN candidates c ON c.molecule_id=g.molecule_id
            WHERE c.id=? ORDER BY g.created_at,g.id""",
            (candidate_id,),
        ).fetchall()
        result = []
        for row in rows:
            record = geometry_record(db=db, geometry_id=row["id"])
            details = candidates.records(
                db=db, sql="SELECT * FROM geometries WHERE id=?", args=(row["id"],)
            )[0]
            record.update(
                program_version=details["program_version"],
                created_at=details["created_at"],
            )
            if verbose:
                record = dict(details) | record
            else:
                record.pop("component_states", None)
                record.pop("parameters", None)
            if not xyz:
                record.pop("xyz", None)
            result.append(
                {
                    key: value
                    for key, value in record.items()
                    if verbose or value is not None
                }
            )
        return result
