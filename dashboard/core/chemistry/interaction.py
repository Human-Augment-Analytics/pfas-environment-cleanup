"""Geometry, energy definitions, and read-only PF4 benchmark data."""

import csv
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from math import dist
from pathlib import Path

from dashboard.core import config, execution
from dashboard.core.chemistry import benchmark, engine_results, engines, xyz

EV_PER_HARTREE = 27.211386245988
EV = "eV"
HARTREE_TO_KCAL_MOL = 627.5094740631
SECONDS_PER_HOUR = 3600
REVIEW_SPREAD_KCAL_MOL = 5
LEGS = ("complex", "host", "guest")
MIN_FRAGMENT_DISTANCE_ANGSTROM = 0.5
PF4_ID = "historical-pf4-2026-12-01"
PF4_ROOT = config.ROOT / "experiments" / "pf4"
PF4_GEOMETRIES = PF4_ROOT / "geometries"
PF4_HOST_ATOMS = 147
PF4_TOTAL_ATOMS = 160
PF4_SOURCE = "experiments/pf4/STATUS-2026-12-01.md"
PF4_MEASUREMENTS = "experiments/pf4/measurements.csv"
PREDICTIVE_VALIDATION = "unvalidated"


@dataclass(frozen=True)
class Spin:
    charge: int
    multiplicity: int


def pf4_input() -> tuple[str, list[int], list[int], dict[str, Spin]]:
    return (
        (PF4_GEOMETRIES / "complex.xyz").read_text(),
        list(range(1, PF4_HOST_ATOMS + 1)),
        list(range(PF4_HOST_ATOMS + 1, PF4_TOTAL_ATOMS + 1)),
        dict(zip(LEGS, (Spin(-1, 1), Spin(0, 1), Spin(-1, 1)), strict=True)),
    )


def fragment(geometry: xyz.Geometry, indices: list[int], leg: str) -> xyz.Geometry:
    lines = geometry.coordinates.splitlines()
    coordinates = "\n".join(lines[index - 1] for index in sorted(indices))
    return xyz.ensemble(f"{len(indices)}\n{leg}\n{coordinates}\n")[0]


def split_complex(
    text: str,
    host: list[int],
    guest: list[int],
    spins: dict[str, Spin],
) -> dict[str, xyz.Geometry]:
    frames = xyz.ensemble(text)
    if len(frames) != 1:
        raise ValueError("Provide one complex XYZ")
    geometry = frames[0]
    if (
        not host
        or not guest
        or sorted(host + guest) != list(range(1, len(geometry.elements) + 1))
    ):
        raise ValueError(
            "Host and guest must partition all atoms using one-based indices"
        )
    if (
        set(spins) != set(LEGS)
        or spins["complex"].charge != spins["host"].charge + spins["guest"].charge
    ):
        raise ValueError("Supply all leg spins and conserve total charge")
    legs = {
        "complex": geometry,
        "host": fragment(geometry, host, "host"),
        "guest": fragment(geometry, guest, "guest"),
    }
    for leg, frame in legs.items():
        xyz.validate_spin(frame, spins[leg].charge, spins[leg].multiplicity)
    return legs


def validate_fragment_spacing(host: xyz.Geometry, guest: xyz.Geometry) -> None:
    """Reject overlapping fragments, narrowing comparisons by their x coordinates."""
    spacing = MIN_FRAGMENT_DISTANCE_ANGSTROM
    host_points = sorted(xyz.atom(line)[1] for line in host.coordinates.splitlines())
    host_x = [point[0] for point in host_points]
    for line in guest.coordinates.splitlines():
        _, point = xyz.atom(line)
        first = bisect_left(host_x, point[0] - spacing)
        last = bisect_right(host_x, point[0] + spacing)
        if any(dist(point, neighbor) < spacing for neighbor in host_points[first:last]):
            raise ValueError("Starting pose contains overlapping host and guest atoms")


def energy_kcal_mol(values: dict[str, float]) -> float:
    return (values["complex"] - values["host"] - values["guest"]) * HARTREE_TO_KCAL_MOL


def accepted_hartree(task: Mapping[str, object]) -> float | None:
    result = task.get("scientific_result")
    if (
        not isinstance(result, Mapping)
        or task.get("status") != execution.TaskStatus.SUCCEEDED
        or task.get("exit_code") != 0
        or result.get("accepted") is not True
        or result.get("converged") is not True
    ):
        return None
    try:
        energy = engine_results.finite_energy(result.get("energy"))
    except (ValueError, OverflowError):
        return None
    if result.get("energy_units") == engine_results.HARTREE:
        return energy
    if result.get("energy_units") == EV and energy is not None:
        return energy / EV_PER_HARTREE
    return None


def historical_rows(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return [
            {
                **row,
                "id": historical_id(row),
                "energy_eh": nullable_float(row["energy_eh"]),
                "wall_s": nullable_float(row["wall_s"]),
                "cpu_s": nullable_float(row["cpu_s"]),
                "peak_rss_kib": nullable_float(row["peak_rss_kib"]),
            }
            for row in csv.DictReader(stream)
        ]


def historical_id(row: dict[str, str]) -> str:
    identity = "|".join(row[field] for field in ("method", "leg", "job_id"))
    return f"{PF4_ID}-{engines.checksum(identity)[:16]}"


def nullable_float(value: str) -> float | None:
    return float(value) if value else None


def historical_triplets(rows: list[dict]) -> list[dict]:
    groups: dict[str, dict[str, dict]] = {}
    for row in rows:
        if row["status"] == "accepted" and row["energy_eh"] is not None:
            groups.setdefault(row["method"], {})[row["leg"]] = row
    return [
        historical_triplet(method, legs)
        for method, legs in groups.items()
        if set(LEGS) <= legs.keys()
    ]


def historical_triplet(method: str, legs: dict[str, dict]) -> dict:
    rows = [legs[leg] for leg in LEGS]
    return {
        "id": rows[0]["id"],
        "method": method,
        "energy_kcal_mol": energy_kcal_mol(
            {leg: legs[leg]["energy_eh"] for leg in LEGS}
        ),
        "wall_seconds": sum(row["wall_s"] for row in rows),
        "cpu_hours": sum(row["cpu_s"] for row in rows) / SECONDS_PER_HOUR,
        "peak_rss_kib": max(row["peak_rss_kib"] for row in rows),
        "memory_scope": rows[0]["measurement_scope"],
        "legs": rows,
    }


def geometry_identity(geometry: xyz.Geometry) -> str:
    return engines.checksum(geometry.coordinates)


def historical_geometries() -> dict[str, str]:
    return {
        leg: engines.checksum((PF4_GEOMETRIES / f"{leg}.xyz").read_text())
        for leg in LEGS
    }


def experimental_pf4() -> dict:
    data = next(item for item in benchmark.read_references() if item.guest == "PF4")
    return {
        "energy_kcal_mol": data.reference,
        "source": data.reference_source,
        "temperature_k": benchmark.TEMPERATURE_K,
        "uncertainty_kcal_mol": data.uncertainty,
    }


def pf4_reference() -> dict:
    rows = historical_rows(PF4_ROOT / "measurements.csv")
    triplets = historical_triplets(rows)
    energies = [item["energy_kcal_mol"] for item in triplets]
    costs = [item["cpu_hours"] for item in triplets]
    geometries = historical_geometries()
    return {
        "id": PF4_ID,
        "system": "PF4–β-cyclodextrin",
        "predictive_validation": PREDICTIVE_VALIDATION,
        "geometry_hash": geometry_identity(xyz.ensemble(pf4_input()[0])[0]),
        "geometry_hashes": geometries,
        "provenance": PF4_SOURCE,
        "measurements": PF4_MEASUREMENTS,
        "provenance_gaps": [
            "ORCA retry input hashes are missing from the historical PACE evidence.",
            "Historical process RSS and Slurm batch MaxRSS have different scopes.",
        ],
        "triplets": triplets,
        "attempts": rows,
        "spread_kcal_mol": max(energies) - min(energies),
        "cpu_cost_ratio": max(costs) / min(costs),
        "experimental": experimental_pf4(),
        "published": {
            "electronic_kcal_mol": -51.96,
            "binding_free_energy_kcal_mol": -4.84,
            "methodology": "Boltzmann-weighted species ensembles, r²SCAN-3c, aqueous SMD and GFN2/ALPB Hessian corrections at 298.15 K",
            "doi": "https://doi.org/10.1002/cplu.70228",
        },
    }
