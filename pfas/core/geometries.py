"""Ordered geometry evidence and conformer ensembles, without electronic state."""

import hashlib
import math
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pfas.core import candidates, coordinates
from pfas.core import workspace as storage


def _geometry(*, db: sqlite3.Connection, identifier: str) -> dict[str, candidates.JSON]:
    found = candidates.records(
        db=db, sql="SELECT * FROM geometries WHERE id=?", args=(identifier,)
    )
    if not found:
        raise ValueError(f"Unknown geometry: {identifier}")
    return found[0]


def show(*, workspace: Path, identifier: str) -> dict[str, candidates.JSON]:
    with storage.connect(workspace=workspace) as db:
        return _geometry(db=db, identifier=identifier)


def export(*, workspace: Path, identifier: str) -> bytes:
    record = show(workspace=workspace, identifier=identifier)
    if record.get("xyz") is not None:
        content = str(record["xyz"]).encode()
        if hashlib.sha256(content).hexdigest() != record["xyz_hash"]:
            raise ValueError("Corrupt inline geometry")
        return content
    sha = str(record["xyz_sha256"])
    path = storage.artifact_path(workspace=workspace, sha=sha)
    if storage.hash_file(path=path) != sha:
        raise ValueError(f"Corrupt geometry artifact: {sha}")
    return path.read_bytes()


def validate_cell(*, cell: list[list[float]] | None, periodicity: list[bool]) -> None:
    if (
        not isinstance(periodicity, list)
        or len(periodicity) != 3
        or any(type(value) is not bool for value in periodicity)
    ):
        raise ValueError("Periodicity requires three booleans")
    if cell is None:
        if any(periodicity):
            raise ValueError("Periodic geometry requires lattice vectors in angstrom")
        return
    if (
        not isinstance(cell, list)
        or len(cell) != 3
        or any(
            not isinstance(vector, list)
            or len(vector) != 3
            or any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in vector
            )
            for vector in cell
        )
    ):
        raise ValueError("Cell requires three finite Cartesian vectors in angstrom")
    first, second, third = cell
    determinant = sum(
        first[index]
        * (
            second[(index + 1) % 3] * third[(index + 2) % 3]
            - second[(index + 2) % 3] * third[(index + 1) % 3]
        )
        for index in range(3)
    )
    if determinant == 0 or not math.isfinite(determinant):
        raise ValueError("Cell vectors must be linearly independent")


def add(
    *,
    workspace: Path,
    xyz: Path,
    system: str,
    provenance: dict[str, candidates.JSON],
    candidate_id: str | None = None,
    molecule_id: int | None = None,
    parent: str | None = None,
    cell: list[list[float]] | None = None,
    periodicity: list[bool] | None = None,
) -> dict[str, candidates.JSON]:
    """Validate evidence then insert one row atomically.

    The explicit SQL column/value mapping stays together for review; separating
    it would duplicate this operation's geometry parameters in a forwarding API.
    """
    if not system.strip() or not isinstance(provenance, dict) or not provenance:
        raise ValueError("Explicit system label and provenance are required")
    periodicity = [False, False, False] if periodicity is None else periodicity
    validate_cell(cell=cell, periodicity=periodicity)
    with storage.connect(workspace=workspace, write=True) as db:
        inline = (
            db.execute("PRAGMA user_version").fetchone()[0]
            == storage.INLINE_SCHEMA_VERSION
        )
        if inline and molecule_id is None:
            if candidate_id is None:
                raise ValueError(
                    "New manual geometries require --molecule or --candidate identity"
                )
            molecule_id = int(
                str(candidates.candidate(db=db, identifier=candidate_id)["molecule_id"])
            )
        content = xyz.read_bytes().decode("utf-8")
        sha = (
            None
            if inline
            else storage.put_artifact(db=db, workspace=workspace, source=xyz)
        )
        frames = coordinates.ensemble(content)
        if len(frames) != 1:
            raise ValueError(
                "Import individual geometries separately, then create an ordered ensemble"
            )
        # A parent is explicit lineage, with the same context and ordered atoms.
        if parent:
            _validate_parent(
                db=db,
                workspace=workspace,
                parent=parent,
                candidate_id=candidate_id,
                molecule_id=molecule_id,
                elements=frames[0].elements,
            )
        # Preserve original XYZ bytes; coordinates and electronic state stay distinct.
        identifier = uuid.uuid4().hex
        inline_columns = ",xyz,xyz_hash,parameters_json" if inline else ""
        inline_values = ",?,?,?" if inline else ""
        db.execute(
            f"""INSERT INTO geometries(id,molecule_id,candidate_id,system_label,xyz_sha256,original_filename,parent_geometry_id,cell_json,periodicity_json,provenance_json,created_at{inline_columns})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?{inline_values})""",
            (
                identifier,
                molecule_id,
                candidate_id,
                system,
                sha,
                xyz.name,
                parent,
                candidates.encode(value=cell) if cell is not None else None,
                candidates.encode(value=periodicity),
                candidates.encode(value=provenance),
                datetime.now(UTC).isoformat(),
            )
            + (
                (
                    content,
                    hashlib.sha256(content.encode()).hexdigest(),
                    candidates.encode(value=provenance),
                )
                if inline
                else ()
            ),
        )
        return _geometry(db=db, identifier=identifier)


def _validate_parent(
    *,
    db: sqlite3.Connection,
    workspace: Path,
    parent: str,
    candidate_id: str | None,
    molecule_id: int | None,
    elements: tuple[str, ...],
) -> None:
    old = _geometry(db=db, identifier=parent)
    old_frames = coordinates.ensemble(
        export(workspace=workspace, identifier=parent).decode()
    )
    if (
        old["candidate_id"] != candidate_id
        or old["molecule_id"] != molecule_id
        or old_frames[0].elements != elements
    ):
        raise ValueError("Parent context and ordered atoms must match")


def ensemble(*, workspace: Path, identifier: str) -> dict[str, candidates.JSON]:
    with storage.connect(workspace=workspace) as db:
        found = candidates.records(
            db=db, sql="SELECT * FROM ensembles WHERE id=?", args=(identifier,)
        )
        if not found:
            raise ValueError(f"Unknown ensemble: {identifier}")
        members = candidates.records(
            db=db,
            sql="SELECT position, geometry_id FROM ensemble_members WHERE ensemble_id=? ORDER BY position",
            args=(identifier,),
        )
        result: dict[str, candidates.JSON] = found[0] | {"members": list(members)}
        return result


def add_ensemble(
    *, workspace: Path, geometry_ids: list[str], provenance: dict[str, candidates.JSON]
) -> dict[str, candidates.JSON]:
    if (
        len(geometry_ids) < 2
        or len(set(geometry_ids)) != len(geometry_ids)
        or not isinstance(provenance, dict)
        or not provenance
    ):
        raise ValueError(
            "An ensemble requires at least two distinct geometries and provenance"
        )
    with storage.connect(workspace=workspace, write=True) as db:
        members = [
            _geometry(db=db, identifier=identifier) for identifier in geometry_ids
        ]
        _validate_members(
            workspace=workspace, geometry_ids=geometry_ids, members=members
        )
        first = members[0]
        # Store positions explicitly; SQLite row order cannot represent conformer order.
        identifier = uuid.uuid4().hex
        db.execute(
            "INSERT INTO ensembles VALUES (?, ?, ?, ?, ?)",
            (
                identifier,
                first["candidate_id"],
                first["system_label"],
                candidates.encode(value=provenance),
                datetime.now(UTC).isoformat(),
            ),
        )
        db.executemany(
            "INSERT INTO ensemble_members VALUES (?, ?, ?)",
            [
                (identifier, position, geometry)
                for position, geometry in enumerate(geometry_ids)
            ],
        )
    return ensemble(workspace=workspace, identifier=identifier)


def _validate_members(
    *,
    workspace: Path,
    geometry_ids: list[str],
    members: list[dict[str, candidates.JSON]],
) -> None:
    first = members[0]
    context_keys = ("candidate_id", "molecule_id", "cell", "periodicity")
    atoms = [
        coordinates.ensemble(
            export(workspace=workspace, identifier=identifier).decode()
        )[0].elements
        for identifier in geometry_ids
    ]
    if any(
        any(member[key] != first[key] for key in context_keys) for member in members
    ) or any(ordered != atoms[0] for ordered in atoms):
        raise ValueError(
            "Ensemble members must share identity context, cell and ordered atoms"
        )
