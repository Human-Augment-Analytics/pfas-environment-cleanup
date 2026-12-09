"""Independently prepare ORCA native inputs using the existing scientific adapter."""

from pathlib import Path
from typing import cast

from dashboard.core.chemistry.engine_adapters import base, orca
from dashboard.core.chemistry.engine_models import Operation
from engines.core import command_builders
from pfas.core import coordinates, optimization, protonation, scientific


def prepare(
    *,
    data: dict[str, object],
    optimize: bool,
    method: str = "r2SCAN-3c",
    basis: str | None = None,
    solvation: str = "gas",
    solvent: str | None = None,
    ph: float | None = None,
) -> dict[str, object]:
    molecular = optimization.validate_input(data=data)
    protonation.require_aqueous_species(
        data=data, solvation=solvation, solvent=solvent, ph=ph
    )
    calculation = base.Calculation(
        operation=Operation.OPTIMIZATION if optimize else Operation.SINGLE_POINT,
        frames=tuple(coordinates.ensemble(molecular["xyz"])),
        charge=cast(int, molecular["charge"]),
        multiplicity=cast(int, molecular["multiplicity"]),
        cpus=1,
        method=method,
        basis=basis,
        solvation=solvation,
        solvent=solvent,
    )
    spec = orca.prepare(calculation)
    parameters: dict[str, object] = {
        "program": "orca",
        "method": method,
        "basis": basis,
        "solvation": solvation,
        "solvent": solvent,
        "ph": ph,
        "operation": calculation.operation,
        "charge": calculation.charge,
        "multiplicity": calculation.multiplicity,
        "input_text": spec.input_text,
        "protocol_version": 1,
    }
    return parameters | {
        "input_hash": scientific.computation_hash(parameters),
        "native_argv": command_builders.ORCACommandBuilder(
            input_file=Path("input.in")
        ).get_command(),
    }
