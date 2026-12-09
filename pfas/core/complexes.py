"""Two-component exterior placement and ordered fragment validation."""

import math
from pathlib import Path
from typing import cast

import numpy as np

from dashboard.core.chemistry import interaction
from pfas.core import coordinates, scientific
from pfas.core import workspace as storage
from qespresso_pipeline import molecular_placement

DEFAULT_GAP = molecular_placement.MOLECULAR_STARTING_GAP
PLACEMENT_METHOD = "exterior-z-extent"
PROTOCOL_VERSION = 1


def fragments(
    *, xyz: str, boundary: int
) -> tuple[coordinates.Geometry, coordinates.Geometry]:
    frames = coordinates.ensemble(xyz)
    if (
        len(frames) != 1
        or type(boundary) is not int
        or not 0 < boundary < len(frames[0].elements)
    ):
        raise ValueError(
            "Fragment boundary must partition one XYZ into two nonempty components"
        )
    host = interaction.fragment(frames[0], list(range(1, boundary + 1)), "host")
    guest = interaction.fragment(
        frames[0], list(range(boundary + 1, len(frames[0].elements) + 1)), "guest"
    )
    return host, guest


def combine(*, host_xyz: str, guest_xyz: str, gap: float = DEFAULT_GAP) -> str:
    if not math.isfinite(gap) or gap <= 0:
        raise ValueError("gap must be finite and positive")
    host, guest = coordinates.ensemble(host_xyz), coordinates.ensemble(guest_xyz)
    if len(host) != 1 or len(guest) != 1:
        raise ValueError("Combine requires two individual XYZ frames")
    positions = molecular_placement.place_molecular_pair(
        np.array(
            [coordinates.atom(line)[1] for line in host[0].coordinates.splitlines()]
        ),
        np.array(
            [coordinates.atom(line)[1] for line in guest[0].coordinates.splitlines()]
        ),
        gap,
    )
    elements = host[0].elements + guest[0].elements
    rows = [
        " ".join((element, *(format(value, ".17g") for value in point)))
        for element, point in zip(
            elements, cast(list[list[float]], positions.tolist()), strict=True
        )
    ]
    xyz = f"{len(rows)}\nExterior two-molecule starting pose\n" + "\n".join(rows) + "\n"
    primary, secondary = fragments(xyz=xyz, boundary=len(host[0].elements))
    interaction.validate_fragment_spacing(primary, secondary)
    return xyz


def combine_geometries(
    *,
    workspace: Path,
    host: str,
    guest: str,
    gap: float = DEFAULT_GAP,
    charge: int | None = None,
    multiplicity: int | None = None,
    force: bool = False,
    no_save: bool = False,
) -> dict[str, object]:
    policy = scientific.execution_policy(force=force, no_save=no_save)
    scientific.require_current(workspace=workspace)
    if charge is not None and type(charge) is not int:
        raise ValueError("charge must be an integer")
    if multiplicity is not None and (type(multiplicity) is not int or multiplicity < 1):
        raise ValueError("multiplicity must be positive")
    with storage.connect(workspace=workspace) as db:
        primary = scientific.geometry_record(db=db, geometry_id=host)
        secondary = scientific.geometry_record(db=db, geometry_id=guest)
    if "secondary_molecule_id" in primary or "secondary_molecule_id" in secondary:
        raise ValueError(
            "Combining complexes is unsupported; supply two isolated molecules"
        )
    parameters = _combined_parameters(
        primary=primary,
        secondary=secondary,
        gap=gap,
        charge=charge,
        multiplicity=multiplicity,
    )
    parameters.update(policy.provenance())
    xyz = combine(
        host_xyz=str(primary["xyz"]), guest_xyz=str(secondary["xyz"]), gap=gap
    )
    if parameters["charge"] is not None and parameters["multiplicity"] is not None:
        coordinates.validate_spin(
            coordinates.ensemble(xyz)[0],
            cast(int, parameters["charge"]),
            cast(int, parameters["multiplicity"]),
        )
    if not policy.save:
        return {
            "smiles": primary["smiles"],
            "secondary_smiles": secondary["smiles"],
            "xyz": xyz,
            "fragment_boundary": len(
                coordinates.ensemble(str(primary["xyz"]))[0].elements
            ),
            "charge": parameters["charge"],
            "multiplicity": parameters["multiplicity"],
            "component_states": parameters["component_states"],
            "created_by": "combine",
        }
    with storage.connect(workspace=workspace, write=True) as db:
        cached = (
            None
            if policy.bypass_cache
            else scientific.cached_geometry(db=db, arguments=parameters)
        )
        if cached:
            return scientific.geometry_record(db=db, geometry_id=cached["id"])
        identifier = scientific.insert_geometry(
            db=db,
            molecule_id=cast(int, primary["molecule_id"]),
            secondary_molecule_id=cast(int, secondary["molecule_id"]),
            xyz=xyz,
            fragment_boundary=len(
                coordinates.ensemble(str(primary["xyz"]))[0].elements
            ),
            created_by="combine",
            parent_geometry_id=host,
            secondary_parent_geometry_id=guest,
            parameters=parameters
            | {"input_hash": scientific.computation_hash(parameters)},
        )
        return scientific.geometry_record(db=db, geometry_id=identifier)


def _combined_parameters(
    *,
    primary: dict[str, object],
    secondary: dict[str, object],
    gap: float,
    charge: int | None,
    multiplicity: int | None,
) -> dict[str, object]:
    states = [
        {key: item[key] for key in ("charge", "multiplicity")}
        for item in (primary, secondary)
    ]
    total = (
        sum(cast(int, state["charge"]) for state in states)
        if all(state["charge"] is not None for state in states)
        else None
    )
    spin = 1 if all(state["multiplicity"] == 1 for state in states) else None
    return {
        "program": "combine",
        "method": PLACEMENT_METHOD,
        "gap": gap,
        "parent_geometry_id": primary["geometry_id"],
        "secondary_parent_geometry_id": secondary["geometry_id"],
        "charge": total if charge is None else charge,
        "multiplicity": spin if multiplicity is None else multiplicity,
        "component_states": states,
        "protocol_version": PROTOCOL_VERSION,
    }


def extract_fragments(
    *, workspace: Path, geometry_id: str, force: bool = False, no_save: bool = False
) -> list[dict[str, object]]:
    """Preserve complex atom ordering and caller-assigned component states."""
    policy = scientific.execution_policy(force=force, no_save=no_save)
    scientific.require_current(workspace=workspace)
    with storage.connect(workspace=workspace, write=policy.save) as db:
        source = scientific.geometry_record(db=db, geometry_id=geometry_id)
        if "secondary_molecule_id" not in source:
            raise ValueError("Fragment extraction requires a two-component geometry")
        parts = fragments(
            xyz=str(source["xyz"]), boundary=cast(int, source["fragment_boundary"])
        )
        identities = (
            cast(int, source["molecule_id"]),
            cast(int, source["secondary_molecule_id"]),
        )
        states = source.get("component_states")
        result = []
        for position, (molecule_id, frame) in enumerate(
            zip(identities, parts, strict=True)
        ):
            state = (
                cast(list[dict[str, object]], states)[position]
                if states is not None
                else dict(
                    db.execute(
                        "SELECT charge,multiplicity FROM molecules WHERE id=?",
                        (molecule_id,),
                    ).fetchone()
                )
            )
            parameters = {
                "program": "extract",
                "parent_geometry_id": geometry_id,
                "fragment": position,
                "protocol_version": PROTOCOL_VERSION,
                **state,
                **policy.provenance(),
            }
            if not policy.save:
                smiles = db.execute(
                    "SELECT smiles FROM molecules WHERE id=?", (molecule_id,)
                ).fetchone()[0]
                result.append(
                    {
                        "smiles": smiles,
                        "xyz": frame.xyz,
                        **state,
                        "created_by": "extract",
                    }
                )
                continue
            cached = (
                None
                if policy.bypass_cache
                else scientific.cached_geometry(db=db, arguments=parameters)
            )
            identifier = (
                cached["id"]
                if cached
                else scientific.insert_geometry(
                    db=db,
                    molecule_id=molecule_id,
                    xyz=frame.xyz,
                    created_by="extract",
                    parent_geometry_id=geometry_id,
                    parameters=parameters
                    | {"input_hash": scientific.computation_hash(parameters)},
                )
            )
            result.append(scientific.geometry_record(db=db, geometry_id=identifier))
        return result
