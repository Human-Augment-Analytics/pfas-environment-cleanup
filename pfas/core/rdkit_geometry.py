"""Single-conformer ETKDGv3 embedding, independently usable without a catalog."""

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NotRequired, TypedDict

from rdkit import Chem, rdBase
from rdkit.Chem import rdDistGeom

from pfas.core import coordinates, scientific

DEFAULT_SEED = 42
MAX_SEED = 2**31 - 1
METHOD = "ETKDGv3"
LEGACY_PROTOCOL_VERSION = 1
PROTOCOL_VERSION = LEGACY_PROTOCOL_VERSION
ALTERNATIVE_SEED_OFFSETS = (1, 17, 101)
EMBED_TIMEOUT_SECONDS = 5
FALLBACK_MAX_ITERATIONS = 1000
OBABEL_TIMEOUT_SECONDS = 15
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
    provenance: NotRequired[dict[str, object]]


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
    data, _ = _embed(
        smiles=smiles,
        seed=seed,
        molecule=molecule,
        charge=charge,
        multiplicity=multiplicity,
    )
    return data


def _validated_data(
    *, smiles: str, molecule: Chem.Mol, charge: int, multiplicity: int | None
) -> scientific.MolecularData:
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


def _attempt_parameters(*, seed: int) -> list[rdDistGeom.EmbedParameters]:
    attempts = []
    seeds = [
        seed,
        *((seed + offset) % (MAX_SEED + 1) for offset in ALTERNATIVE_SEED_OFFSETS),
    ]
    for attempt_seed, random_coords, iterations in [
        *((value, False, 0) for value in seeds),
        (seed, True, 0),
        (seed, True, FALLBACK_MAX_ITERATIONS),
    ]:
        parameters = rdDistGeom.ETKDGv3()
        parameters.randomSeed = attempt_seed
        parameters.numThreads = 1
        parameters.useRandomCoords = random_coords
        parameters.maxIterations = iterations
        if hasattr(parameters, "timeout"):
            parameters.timeout = EMBED_TIMEOUT_SECONDS
        if hasattr(parameters, "trackFailures"):
            parameters.trackFailures = True
        attempts.append(parameters)
    return attempts


def _embed(
    *, smiles: str, seed: int, molecule: Chem.Mol, charge: int, multiplicity: int | None
) -> tuple[scientific.MolecularData, dict[str, object]]:
    failures = []
    for parameters in _attempt_parameters(seed=seed):
        settings = json.loads(rdDistGeom.EmbedParametersToJSON(parameters))
        try:
            if rdDistGeom.EmbedMolecule(molecule, parameters) == 0:
                data = _validated_data(
                    smiles=smiles,
                    molecule=molecule,
                    charge=charge,
                    multiplicity=multiplicity,
                )
                return data, {
                    "program": "rdkit",
                    "version": rdBase.rdkitVersion,
                    "method": METHOD,
                    "seed": parameters.randomSeed,
                    "parameters": {
                        key: value
                        for key, value in settings.items()
                        if key in ("useRandomCoords", "maxIterations")
                        and value not in ("false", "0", False, 0)
                    },
                }
            counts = (
                parameters.GetFailureCounts()
                if hasattr(parameters, "GetFailureCounts")
                else ()
            )
            names = rdDistGeom.EmbedFailureCauses.names
            diagnostics = {
                name: counts[int(value)]
                for name, value in names.items()
                if int(value) < len(counts) and counts[int(value)]
            }
            failures.append({"settings": settings, "failure_counts": diagnostics})
        except (ValueError, RuntimeError) as error:
            failures.append({"settings": settings, "error": str(error)})
    try:
        return _openbabel(
            smiles=smiles, original=molecule, charge=charge, multiplicity=multiplicity
        )
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
        failures.append({"method": "openbabel", "error": str(error)})
    raise ValueError("Embedding attempts exhausted: " + json.dumps(failures))


def _openbabel(
    *, smiles: str, original: Chem.Mol, charge: int, multiplicity: int | None
) -> tuple[scientific.MolecularData, dict[str, object]]:
    if shutil.which("obabel") is None:
        raise ValueError("Open Babel unavailable")
    # Reuse the existing plain gen3d command, with bounded, captured execution.
    from qespresso_pipeline.smiles_to_qe import _obabel_command

    with TemporaryDirectory(prefix="pfas-obabel-") as directory:
        output = Path(directory) / "geometry.mol"
        command = _obabel_command(smiles, output, None, False)
        subprocess.run(
            command, check=True, capture_output=True, timeout=OBABEL_TIMEOUT_SECONDS
        )
        molecule = Chem.MolFromMolFile(str(output), removeHs=False)
        if molecule is None:
            raise ValueError("Open Babel produced an invalid MOL file")
        _verify_identity(original=original, molecule=molecule)
        version = openbabel_version()
        data = _validated_data(
            smiles=smiles, molecule=molecule, charge=charge, multiplicity=multiplicity
        )
        return data, {
            "program": "openbabel",
            "version": version,
            "method": "gen3d",
            "seed": None,
            "parameters": {"gen3d": True, "conformer": False},
        }


def openbabel_version() -> str:
    return subprocess.run(
        ["obabel", "-V"],
        check=True,
        capture_output=True,
        text=True,
        timeout=OBABEL_TIMEOUT_SECONDS,
    ).stdout.strip()


def _verify_identity(*, original: Chem.Mol, molecule: Chem.Mol) -> None:
    if sorted(atom.GetAtomicNum() for atom in original.GetAtoms()) != sorted(
        atom.GetAtomicNum() for atom in molecule.GetAtoms()
    ):
        raise ValueError("Open Babel changed atomic composition")
    # Derive stereo from the produced coordinates, rather than trusting MOL tags.
    Chem.AssignStereochemistryFrom3D(molecule, replaceExistingTags=True)
    expected = Chem.MolToSmiles(Chem.RemoveHs(original), isomericSmiles=True)
    actual = Chem.MolToSmiles(Chem.RemoveHs(molecule), isomericSmiles=True)
    if actual != expected:
        raise ValueError("Open Babel changed molecular identity or stereochemistry")


def embed_worker(smiles: str, seed: int) -> EmbeddingResult:
    try:
        if type(seed) is not int or not 0 <= seed <= MAX_SEED:
            raise ValueError(f"seed must be between 0 and {MAX_SEED}")
        charge, multiplicity = electronic_state(smiles=smiles)
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        data, provenance = _embed(
            smiles=smiles,
            seed=seed,
            molecule=molecule,
            charge=charge,
            multiplicity=multiplicity,
        )
        return {"data": data, "provenance": provenance}
    except Exception as error:  # noqa: BLE001 - worker boundary preserves failures
        return {"error": f"{type(error).__name__}: {error}"}


def effective_arguments(
    *,
    smiles: str,
    seed: int,
    charge: int | None,
    multiplicity: int | None,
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
        "protocol_version": PROTOCOL_VERSION,
    }
