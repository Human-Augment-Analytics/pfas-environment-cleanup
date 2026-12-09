"""Catalog boundary for engine-independent noncovalent pose validation."""

import sqlite3
from pathlib import Path
from typing import cast

from pfas.core import pose_geometry, scientific
from pfas.core import workspace as storage


def reference(*, db: sqlite3.Connection, record: dict[str, object]) -> str:
    """Trace optimized geometry ancestry to the original component coordinates."""
    current = record
    visited: set[str] = set()
    while current.get("parent_geometry_id"):
        identifier = str(current["parent_geometry_id"])
        if identifier in visited:
            raise ValueError("Cyclic geometry lineage")
        visited.add(identifier)
        parent = scientific.geometry_record(db=db, geometry_id=identifier)
        if "secondary_molecule_id" not in current and "secondary_molecule_id" in parent:
            # An extracted fragment starts a new isolated-coordinate reference.
            return str(current["xyz"])
        secondary = current.get("secondary_parent_geometry_id")
        if secondary:
            guest = scientific.geometry_record(db=db, geometry_id=str(secondary))
            hs, hp = pose_geometry.read(str(parent["xyz"]))
            gs, gp = pose_geometry.read(str(guest["xyz"]))
            import numpy as np

            # Separate references artificially to avoid counting interfragment bonds.
            gp = gp - gp.mean(axis=0) + hp.max(axis=0) + 100.0
            return pose_geometry.write(hs + gs, np.vstack((hp, gp)))
        current = parent
    return str(current["xyz"])


def validate_geometry(
    *,
    workspace: Path,
    identifier: str,
    config: pose_geometry.ValidationConfig | None = None,
) -> dict[str, object]:
    with storage.connect(workspace=workspace) as db:
        record = scientific.geometry_record(db=db, geometry_id=identifier)
        original = reference(db=db, record=record)
    return pose_geometry.validate_pose(
        xyz=str(record["xyz"]),
        reference_xyz=original,
        boundary=cast(int | None, record.get("fragment_boundary")),
        config=config,
        smiles=str(record["smiles"]),
        secondary_smiles=cast(str | None, record.get("secondary_smiles")),
    ) | {"geometry_id": identifier}
