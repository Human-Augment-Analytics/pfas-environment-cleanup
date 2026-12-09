"""Approximate conservative pH-7 rules adapted from tfa-eads ingest.py.

Predictions are not pKa calculations. Existing species are never rewritten.
"""

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from rdkit import Chem

from pfas.core import rdkit_geometry, scientific
from pfas.core import workspace as storage

SUPPORTED_PH = 7.0
METHOD = "tfa-eads-conservative-rules"
METHOD_VERSION = "385ab9f0a1c400e425b7e7956de1a84b10c0721a:1"
AMBIGUOUS_PATTERNS = (
    ("aromatic nitrogen / borderline base", "[n,$([NX3]-c)]"),
    ("phenol", "[OX2H1]-c"),
    ("imide", "[NX3]([CX3]=O)[CX3]=O"),
    ("phosphate: higher ionization states unresolved", "[PX4](=O)"),
)

_DEPROTONATE = [
    # (label, SMARTS, index of the atom that loses H+, one-per-key-atom index or None)
    ("sulfonic/sulfate", "[OX2H1][SX4](=O)(=O)", 0, None),
    ("phosphate/phosphonate", "[OX2H1][PX4]=O", 0, 1),  # first acidic OH per P only
    ("carboxylic acid", "[OX2H1][CX3](=[OX1])[#6]", 0, None),
    ("sulfonylurea/acylsulfonamide", "[NX3H1]([SX4](=O)=O)[CX3]=O", 0, None),
]
_PROTONATE = [
    # aliphatic amine: N bonded only to sp3 carbons (and H)
    (
        "aliphatic amine",
        "[NX3;+0;!$(N~[!#6;!#1]);!$(N-[#6;!X4]);!$(N1CCOCC1)]",
        0,
        None,
    ),
    # guanidine / guanylhydrazone: protonate the imine N, one per central C
    (
        "guanidine",
        (
            "[NX2;+0;!$(N[CX3]=O);!$(N[SX4](=O)=O);!$(N-O)]=[CX3]"
            "([NX3;!$(N[CX3]=O);!$(N[SX4](=O)=O)])[NX3;!$(N[CX3]=O);!$(N[SX4](=O)=O)]"
        ),
        0,
        1,
    ),
    # acyclic amidine
    (
        "amidine",
        "[NX2;+0;!$(N~[!#6;!#1])]=[CX3;!R]([#6])[NX3;!$(N~[!#6;!#1]);!$(N[CX3]=O)]",
        0,
        1,
    ),
]


def _apply(
    mol: Chem.Mol, rules: Sequence[tuple[str, str, int, int | None]], delta: int
) -> tuple[Chem.Mol, list[str]]:
    patterns = {label: Chem.MolFromSmarts(pattern) for label, pattern, _, _ in rules}
    rw = Chem.RWMol(mol)
    changes, done_atoms, done_keys = [], set(), set()
    for label, _, idx, key_idx in rules:
        for match in rw.GetSubstructMatches(patterns[label]):
            a = match[idx]
            if a in done_atoms:
                continue
            if key_idx is not None:
                if match[key_idx] in done_keys:
                    continue
                done_keys.add(match[key_idx])
            atom = rw.GetAtomWithIdx(a)
            nh = atom.GetTotalNumHs()
            if delta < 0 and nh == 0:
                continue
            atom.SetFormalCharge(atom.GetFormalCharge() + (1 if delta > 0 else -1))
            atom.SetNumExplicitHs(nh + (1 if delta > 0 else -1))
            atom.SetNoImplicit(True)
            done_atoms.add(a)
            changes.append(label)
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    return m, changes


def protonate_rules(mol: Chem.Mol) -> tuple[Chem.Mol, list[str]]:
    mol, c1 = _apply(mol, _DEPROTONATE, -1)
    mol, c2 = _apply(mol, _PROTONATE, +1)
    from collections import Counter

    out = []
    for sign, changes in (("-H+", c1), ("+H+", c2)):
        for label, n in Counter(changes).items():
            out.append(f"{sign} {label}" + (f" x{n}" if n > 1 else ""))
    return mol, out


def predict(*, smiles: str, ph: float = SUPPORTED_PH) -> dict[str, object]:
    if ph != SUPPORTED_PH:
        raise ValueError(
            "The approximate rule method supports pH 7 only; arbitrary pH requires additional methodology"
        )
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return {
            "structurally_valid": False,
            "errors": ["invalid_smiles"],
            "requires_change": False,
        }
    unsupported = []
    if len(Chem.GetMolFrags(molecule)) != 1:
        unsupported.append(
            "multiple fragments; no counterions are removed automatically"
        )
    if any(
        a.GetAtomicNum() == 0
        or a.GetNumRadicalElectrons()
        or a.GetAtomicNum() not in rdkit_geometry.MAIN_GROUP_ATOMIC_NUMBERS
        for a in molecule.GetAtoms()
    ):
        unsupported.append("dummy atoms, radicals or metal states are unsupported")
    warnings = _ambiguities(molecule)
    derived, changes = (molecule, []) if unsupported else protonate_rules(molecule)
    return {
        "structurally_valid": not any(
            a.GetAtomicNum() == 0 for a in molecule.GetAtoms()
        ),
        "errors": [],
        "unsupported": unsupported,
        "warnings": warnings,
        "ambiguous": bool(warnings or unsupported),
        "approximate": True,
        "ph": ph,
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "original_smiles": smiles,
        "predicted_smiles": Chem.MolToSmiles(derived),
        "original_charge": Chem.GetFormalCharge(molecule),
        "predicted_charge": Chem.GetFormalCharge(derived),
        "changes": changes,
        "requires_change": bool(changes),
    }


def _ambiguities(molecule: Chem.Mol) -> list[str]:
    warnings = []
    for label, pattern in AMBIGUOUS_PATTERNS:
        query = Chem.MolFromSmarts(pattern)
        if query is not None and molecule.HasSubstructMatch(query):
            warnings.append(label)
    # Morpholine has a borderline pKa: upstream intentionally leaves it as drawn.
    if molecule.HasSubstructMatch(Chem.MolFromSmarts("N1CCOCC1")):
        warnings.append("morpholine: borderline base; manual selection recommended")
    return warnings


def lookup(*, db: sqlite3.Connection, identifier: str) -> sqlite3.Row:
    # Bare numeric identifiers retain the existing CLI candidate convention.
    if identifier.startswith("molecule:"):
        row = db.execute(
            "SELECT * FROM molecules WHERE id=?", (int(identifier.split(":")[1]),)
        ).fetchone()
    else:
        row = db.execute(
            "SELECT m.* FROM candidates c JOIN molecules m ON m.id=c.molecule_id WHERE c.id=?",
            (identifier,),
        ).fetchone()
    if row is None:
        raise ValueError(
            "Unknown molecule; use a candidate ID or molecule:ID for a derived species"
        )
    return row


def validate_molecule(
    *, workspace: Path, identifier: str, ph: float = SUPPORTED_PH
) -> dict[str, object]:
    with storage.connect(workspace=workspace) as db:
        original = lookup(db=db, identifier=identifier)
    result = predict(smiles=original["smiles"], ph=ph)
    if original["charge"] is not None and original["charge"] != result.get(
        "original_charge"
    ):
        cast(list[str], result["errors"]).append(
            "stored charge disagrees with molecular graph"
        )
        result["structurally_valid"] = False
    return result | {"molecule_id": original["id"]}


def derive(
    *,
    workspace: Path,
    identifier: str,
    ph: float = SUPPORTED_PH,
    force: bool = False,
    no_save: bool = False,
) -> dict[str, object]:
    policy = scientific.execution_policy(force=force, no_save=no_save)
    scientific.require_current(workspace=workspace)
    result = validate_molecule(workspace=workspace, identifier=identifier, ph=ph)
    if not result["structurally_valid"] or result.get("unsupported"):
        raise ValueError("Cannot protonate an invalid or unsupported molecular state")
    smiles = str(result["predicted_smiles"])
    charge, spin = rdkit_geometry.electronic_state(smiles=smiles)
    derived: dict[str, object] = {
        "smiles": smiles,
        "charge": charge,
        "multiplicity": spin,
        "protonation": result,
    }
    if not policy.save:
        return derived
    with storage.connect(workspace=workspace, write=True) as db:
        molecule_id = _existing_species(db=db, smiles=smiles, charge=charge, spin=spin)
        db.execute(
            """INSERT OR IGNORE INTO molecular_lineage
            (original_molecule_id,derived_molecule_id,target_ph,method,method_version,changes_json,created_at)
            VALUES (?,?,?,?,?,?,?)""",
            (
                result["molecule_id"],
                molecule_id,
                ph,
                METHOD,
                METHOD_VERSION,
                json.dumps(result["changes"]),
                scientific.now(),
            ),
        )
    return derived | {"molecule_id": molecule_id, "selector": f"molecule:{molecule_id}"}


def _existing_species(
    *, db: sqlite3.Connection, smiles: str, charge: int, spin: int | None
) -> int:
    # Canonical comparison reuses legacy, noncanonical SMILES without rewriting them.
    for row in db.execute("SELECT id,smiles,charge,multiplicity FROM molecules"):
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is not None and Chem.MolToSmiles(mol) == smiles:
            if row["charge"] not in (None, charge) or row["multiplicity"] not in (
                None,
                spin,
            ):
                raise ValueError("Existing species has incompatible electronic state")
            db.execute(
                "UPDATE molecules SET charge=coalesce(charge,?),multiplicity=coalesce(multiplicity,?) WHERE id=?",
                (charge, spin, row["id"]),
            )
            return row["id"]
    molecule_id, _, _ = scientific.resolve(db=db, value=smiles)
    db.execute(
        "UPDATE molecules SET charge=?,multiplicity=? WHERE id=?",
        (charge, spin, molecule_id),
    )
    return molecule_id


def require_aqueous_species(
    *, data: dict[str, object], solvation: str, solvent: str | None, ph: float | None
) -> None:
    if ph is None:
        return
    if solvation == "gas" or solvent is None or solvent.lower() not in ("water", "h2o"):
        raise ValueError("--ph requires explicit aqueous implicit solvation")
    for key in ("smiles", "secondary_smiles"):
        if key not in data:
            continue
        result = predict(smiles=str(data[key]), ph=ph)
        if (
            not result["structurally_valid"]
            or result.get("unsupported")
            or result["requires_change"]
        ):
            raise ValueError(
                f"Aqueous pH {ph:g} species check failed for {key}: {result.get('changes', result.get('errors'))}. "
                "Run pf_cli molecules validate ID --ph 7 and pf_cli molecules protonate ID --ph 7, "
                "then generate a geometry with rdkit molecule:DERIVED_ID (or explicitly selected SMILES)."
            )
