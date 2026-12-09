"""Noncovalent geometry heuristics adapted from nzh2534/tfa-eads.

See docs/molecular-methodology.md for the source revision and limitations.
"""

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from pfas.core import coordinates

Points = NDArray[np.float64]
COV = {
    "H": 0.31,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "Si": 1.11,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Br": 1.20,
    "I": 1.39,
    "Se": 1.20,
    "Na": 1.66,
    "K": 2.03,
    "Li": 1.28,
    "Mg": 1.41,
    "Ca": 1.76,
    "Zn": 1.22,
    "Cu": 1.32,
    "Fe": 1.32,
}
VDW = {
    "H": 1.20,
    "B": 1.92,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "Si": 2.10,
    "P": 1.80,
    "S": 1.80,
    "Cl": 1.75,
    "Br": 1.85,
    "I": 1.98,
    "Se": 1.90,
}
DEFAULT_COVALENT_RADIUS = 1.5
DEFAULT_VDW_RADIUS = 1.8
BOND_SCALE = 1.15
INITIAL_CLASH_SCALE = 0.65


@dataclass(frozen=True, kw_only=True)
class ValidationConfig:
    dissociation_cutoff: float = 4.0
    close_contact_scale: float = 0.78
    connectivity_scale: float = BOND_SCALE

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(v) or v <= 0
            for v in (
                self.dissociation_cutoff,
                self.close_contact_scale,
                self.connectivity_scale,
            )
        ):
            raise ValueError("Validation thresholds must be finite and positive")


def read(xyz: str) -> tuple[tuple[str, ...], Points]:
    frames = coordinates.ensemble(xyz)
    if len(frames) != 1:
        raise ValueError("Expected one XYZ frame")
    return frames[0].elements, np.array(
        [coordinates.atom(line)[1] for line in frames[0].coordinates.splitlines()]
    )


def write(symbols: tuple[str, ...], points: Points) -> str:
    rows = [
        " ".join((s, *(format(float(v), ".17g") for v in point)))
        for s, point in zip(
            symbols, cast(list[list[float]], points.tolist()), strict=True
        )
    ]
    return f"{len(rows)}\nMolecular pose\n" + "\n".join(rows) + "\n"


def bonds(
    symbols: tuple[str, ...], points: Points, scale: float = BOND_SCALE
) -> set[tuple[int, int]]:
    radii = np.array([COV.get(s, DEFAULT_COVALENT_RADIUS) for s in symbols])
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    first, second = np.where(
        np.triu(distances < scale * (radii[:, None] + radii[None, :]), k=1)
    )
    return set(zip(first.tolist(), second.tolist(), strict=True))


def ordered_molecule(*, smiles: str, xyz: str) -> Chem.Mol:
    """Map a full chemical graph onto XYZ via graph isomorphism, never counts.

    Distance-inferred adjacency must match the SMILES graph. Equivalent atom
    permutations use RDKit's deterministic first mapping. Bond orders, charges
    and stereochemistry are checked after coordinate attachment.
    """
    expected = Chem.MolFromSmiles(smiles)
    observed = Chem.MolFromXYZBlock(xyz)
    if expected is None or observed is None:
        raise ValueError("Cannot construct molecular graph from SMILES/XYZ")
    expected = Chem.AddHs(expected)
    rdDetermineBonds.DetermineConnectivity(observed, useVdw=True, covFactor=BOND_SCALE)
    return _map_graph(expected=expected, observed=observed)


def _map_graph(*, expected: Chem.Mol, observed: Chem.Mol) -> Chem.Mol:
    # Compare adjacency independently of bond order, which XYZ does not encode.
    query = Chem.RWMol(expected)
    for atom in query.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetIsAromatic(False)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in query.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    mapping = observed.GetSubstructMatch(query.GetMol())
    if (
        len(mapping) != observed.GetNumAtoms()
        or expected.GetNumBonds() != observed.GetNumBonds()
    ):
        raise ValueError("SMILES connectivity does not correspond to XYZ atom ordering")
    inverse = [mapping.index(i) for i in range(len(mapping))]
    result = Chem.RenumberAtoms(expected, inverse)
    result.RemoveAllConformers()
    result.AddConformer(observed.GetConformer(), assignId=True)
    _check_stereo(result=result)
    return result


def _check_stereo(*, result: Chem.Mol) -> None:
    inferred = Chem.Mol(result)
    Chem.AssignStereochemistryFrom3D(inferred, replaceExistingTags=True)
    # A specified stereocenter must agree; unspecified centers remain permissible.
    Chem.AssignStereochemistry(result, force=True, cleanIt=True)
    Chem.AssignStereochemistry(inferred, force=True, cleanIt=True)
    for original, actual in zip(result.GetAtoms(), inferred.GetAtoms(), strict=True):
        if original.HasProp("_CIPCode") and (
            not actual.HasProp("_CIPCode")
            or original.GetProp("_CIPCode") != actual.GetProp("_CIPCode")
        ):
            raise ValueError("XYZ stereochemistry disagrees with SMILES")
    for original, actual in zip(result.GetBonds(), inferred.GetBonds(), strict=True):
        if (
            original.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ)
            and original.GetStereo() != actual.GetStereo()
        ):
            raise ValueError("XYZ double-bond stereochemistry disagrees with SMILES")


def contact_distances(
    symbols: tuple[str, ...], points: Points, boundary: int
) -> tuple[Points, Points]:
    distances = np.linalg.norm(
        points[:boundary, None] - points[None, boundary:], axis=-1
    )
    radii = np.array([VDW.get(s, DEFAULT_VDW_RADIUS) for s in symbols])
    return distances, radii[:boundary, None] + radii[None, boundary:]


def validate_pose(
    *,
    xyz: str,
    reference_xyz: str,
    boundary: int | None = None,
    config: ValidationConfig | None = None,
    smiles: str | None = None,
    secondary_smiles: str | None = None,
) -> dict[str, object]:
    config = ValidationConfig() if config is None else config
    symbols, points = read(xyz)
    original_symbols, before = read(reference_xyz)
    if symbols != original_symbols:
        raise ValueError("Reference and result must have identical ordered elements")
    old = bonds(symbols, before, config.connectivity_scale)
    new = bonds(symbols, points, config.connectivity_scale)
    checks: dict[str, object] = {
        "connectivity": {
            "passed": old == new,
            "scale": config.connectivity_scale,
            "added_bonds": sorted(new - old),
            "removed_bonds": sorted(old - new),
            "changed_bond_distances": _changed_bond_distances(
                symbols, before, points, old ^ new, config.connectivity_scale
            ),
        }
    }
    reasons = [] if old == new else ["reacted_or_proton_transfer"]
    if boundary is not None:
        if type(boundary) is not int or not 0 < boundary < len(symbols):
            raise ValueError("Invalid fragment boundary")
        reasons.extend(_validate_contacts(symbols, points, boundary, config, checks))
    if smiles is not None:
        identity = _validate_identity(
            xyz=xyz, smiles=smiles, secondary_smiles=secondary_smiles, boundary=boundary
        )
        checks["molecular_identity"] = identity
        if not identity["passed"]:
            reasons.append("molecular_identity_mismatch")
    return {
        "valid": not reasons,
        "checks": checks,
        "rejection_reasons": reasons,
        "heuristic": "noncovalent binding; not universal chemical validity",
    }


def _validate_contacts(
    symbols: tuple[str, ...],
    points: Points,
    boundary: int,
    config: ValidationConfig,
    checks: dict[str, object],
) -> list[str]:
    distances, radii = contact_distances(symbols, points, boundary)
    minimum = float(distances.min())
    mask = (
        np.array([s != "H" for s in symbols[:boundary]])[:, None]
        & np.array([s != "H" for s in symbols[boundary:]])[None, :]
    )
    contacts = [
        {
            "host_atom": int(i),
            "guest_atom": int(j + boundary),
            "distance": float(distances[i, j]),
            "threshold": float(config.close_contact_scale * radii[i, j]),
        }
        for i, j in zip(
            *np.where(mask & (distances < config.close_contact_scale * radii)),
            strict=True,
        )
    ]
    dissociated = minimum > config.dissociation_cutoff
    checks.update(
        dissociation={
            "passed": not dissociated,
            "minimum_distance": minimum,
            "cutoff": config.dissociation_cutoff,
        },
        close_contacts={
            "passed": not contacts,
            "scale": config.close_contact_scale,
            "contacts": contacts,
        },
    )
    return (["dissociated"] if dissociated else []) + (
        ["close_contact"] if contacts else []
    )


def _changed_bond_distances(
    symbols: tuple[str, ...],
    before: Points,
    after: Points,
    changed: set[tuple[int, int]],
    scale: float,
) -> list[dict[str, object]]:
    return [
        {
            "atoms": [first, second],
            "before_distance": float(np.linalg.norm(before[first] - before[second])),
            "after_distance": float(np.linalg.norm(after[first] - after[second])),
            "threshold": scale
            * (
                COV.get(symbols[first], DEFAULT_COVALENT_RADIUS)
                + COV.get(symbols[second], DEFAULT_COVALENT_RADIUS)
            ),
        }
        for first, second in sorted(changed)
    ]


def _validate_identity(
    *, xyz: str, smiles: str, secondary_smiles: str | None, boundary: int | None
) -> dict[str, object]:
    symbols, points = read(xyz)
    components = [(smiles, xyz)]
    if boundary is not None:
        if secondary_smiles is None:
            return {"passed": False, "reason": "Missing secondary molecular identity"}
        components = [
            (smiles, write(symbols[:boundary], points[:boundary])),
            (secondary_smiles, write(symbols[boundary:], points[boundary:])),
        ]
    errors = []
    for index, (identity, coordinates_xyz) in enumerate(components):
        try:
            ordered_molecule(smiles=identity, xyz=coordinates_xyz)
        except ValueError as error:
            errors.append({"fragment": index, "reason": str(error)})
    return {"passed": not errors, "errors": errors}
