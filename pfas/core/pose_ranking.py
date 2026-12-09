"""Rank chemically valid poses by comparable complex electronic energies."""

from pathlib import Path
from typing import cast

from dashboard.core.chemistry import interaction
from pfas.core import pose_validation, scientific
from pfas.core import workspace as storage

COMPARISON_FIELDS = (
    "program",
    "version",
    "method",
    "charge",
    "multiplicity",
    "runtime",
    "image_hash",
    "executable_hash",
    "native_argv",
    "environment",
    "ph",
)


def rank(*, workspace: Path, identifiers: list[str]) -> dict[str, object]:
    valid: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []
    signature: dict[str, object] | None = None
    for identifier in dict.fromkeys(identifiers):
        with storage.connect(workspace=workspace) as db:
            record = scientific.geometry_record(db=db, geometry_id=identifier)
        validity = pose_validation.validate_geometry(
            workspace=workspace, identifier=identifier
        )
        parameters = cast(dict[str, object], record["parameters"])
        if (
            not validity["valid"]
            or parameters.get("converged") is not True
            or parameters.get("energy_hartree") is None
        ):
            rejected.append(
                {
                    "geometry_id": identifier,
                    "validation": validity,
                    "reason": "Requires converged energy and chemically valid complex",
                }
            )
            continue
        if "secondary_molecule_id" not in record:
            raise ValueError("Pose ranking requires complex geometries")
        current = _signature(record=record, parameters=parameters)
        if signature is not None and current != signature:
            raise ValueError(
                "Cannot rank poses from different species or scientific protocols"
            )
        signature = current
        valid.append(record)
    ordered = sorted(
        valid,
        key=lambda r: _energy(r),
    )
    if ordered:
        minimum = _energy(ordered[0])
        for record in ordered:
            energy = _energy(record)
            record["relative_energy_kcal_mol"] = (
                energy - minimum
            ) * interaction.HARTREE_TO_KCAL_MOL
    return {
        "ranked": ordered,
        "rejected": rejected,
        "energy_definition": "Relative optimized-complex electronic energy; not a binding free energy",
    }


def _signature(
    *, record: dict[str, object], parameters: dict[str, object]
) -> dict[str, object]:
    return {key: parameters.get(key) for key in COMPARISON_FIELDS} | {
        key: record[key]
        for key in ("molecule_id", "secondary_molecule_id", "fragment_boundary")
    }


def _energy(record: dict[str, object]) -> float:
    import math

    value = cast(dict[str, object], record["parameters"])["energy_hartree"]
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Pose energy must be a finite Hartree value")
    return float(value)
