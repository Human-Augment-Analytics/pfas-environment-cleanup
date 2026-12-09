"""Single-conformer ETKDGv3 embedding, independently usable without a catalog."""

import json
from typing import NotRequired, TypedDict

from rdkit import Chem, rdBase
from rdkit.Chem import rdDistGeom

from pfas.core import coordinates, scientific

DEFAULT_SEED = 42
MAX_SEED = 2**31 - 1
METHOD = "ETKDGv3"
MAIN_GROUP_ATOMIC_NUMBERS = frozenset(
    {
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        31,
        32,
        33,
        34,
        35,
        36,
        49,
        50,
        51,
        52,
        53,
        54,
    }
)


class EmbeddingResult(TypedDict):
    data: NotRequired[scientific.MolecularData]
    error: NotRequired[str]


def electronic_state(*, smiles: str) -> tuple[int, int | None]:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    charge = Chem.GetFormalCharge(molecule)
    ambiguous = any(
        atom.GetNumRadicalElectrons()
        or atom.GetAtomicNum() not in MAIN_GROUP_ATOMIC_NUMBERS
        for atom in molecule.GetAtoms()
    )
    return charge, None if ambiguous else 1


def smiles_to_geometry(
    *, smiles: str, seed: int = DEFAULT_SEED
) -> scientific.MolecularData:
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SEED}")
    charge, multiplicity = electronic_state(smiles=smiles)
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    parameters = rdDistGeom.ETKDGv3()
    parameters.randomSeed = seed
    parameters.numThreads = 1
    if rdDistGeom.EmbedMolecule(molecule, parameters) != 0:
        raise ValueError("ETKDGv3 could not generate a conformer")
    xyz = Chem.MolToXYZBlock(molecule)
    geometry = coordinates.ensemble(xyz)[0]
    if multiplicity is not None:
        coordinates.validate_spin(geometry, charge, multiplicity)
    return {
        "smiles": smiles,
        "xyz": xyz,
        "charge": charge,
        "multiplicity": multiplicity,
    }


def embed_worker(smiles: str, seed: int) -> EmbeddingResult:
    try:
        return {"data": smiles_to_geometry(smiles=smiles, seed=seed)}
    except Exception as error:  # noqa: BLE001 - worker boundary must preserve failures
        # Worker failures are data; the single parent writer records every outcome.
        return {"error": f"{type(error).__name__}: {error}"}


def effective_arguments(
    *,
    smiles: str,
    seed: int,
    charge: int | None,
    multiplicity: int | None,
    implementation: dict[str, str],
) -> dict[str, object]:
    try:
        default_charge, default_spin = electronic_state(smiles=smiles)
    except ValueError:
        default_charge, default_spin = None, None
    parameters = rdDistGeom.ETKDGv3()
    parameters.randomSeed = seed
    parameters.numThreads = 1
    return {
        "program": "rdkit",
        "version": rdBase.rdkitVersion,
        "operation": "embedding",
        "smiles": smiles,
        "method": METHOD,
        "seed": seed,
        "numThreads": 1,
        "parameters": json.loads(rdDistGeom.EmbedParametersToJSON(parameters)),
        "charge": default_charge if charge is None else charge,
        "multiplicity": default_spin if multiplicity is None else multiplicity,
        "implementation": implementation,
    }
