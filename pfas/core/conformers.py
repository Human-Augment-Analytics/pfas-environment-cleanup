"""ETKDG ensembles with optional force-field relaxation and geometric pruning."""

import math
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers, rdMolAlign

from pfas.core import rdkit_geometry, scientific
from pfas.core import workspace as storage

METHOD = "ETKDGv3-ensemble"
MAX_ITERATIONS = 2000


@dataclass(frozen=True, kw_only=True)
class ConformerConfig:
    count: int = 20
    keep: int = 10
    rmsd_prune: float = 0.5
    relaxation: str = "auto"
    seed: int = rdkit_geometry.DEFAULT_SEED

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 1 for v in (self.count, self.keep)):
            raise ValueError("Conformer count and keep must be positive integers")
        if not math.isfinite(self.rmsd_prune) or self.rmsd_prune < 0:
            raise ValueError("RMSD threshold must be finite and nonnegative")
        if self.relaxation not in ("none", "auto", "mmff", "uff"):
            raise ValueError("Relaxation must be none, auto, mmff or uff")
        if type(self.seed) is not int or not 0 <= self.seed <= rdkit_geometry.MAX_SEED:
            raise ValueError("Invalid conformer seed")


def generate(*, smiles: str, config: ConformerConfig) -> list[dict[str, object]]:
    charge, spin = rdkit_geometry.electronic_state(smiles=smiles)
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    parameters = rdDistGeom.ETKDGv3()
    parameters.randomSeed = config.seed
    parameters.numThreads = 1
    parameters.pruneRmsThresh = config.rmsd_prune
    identifiers = list(
        rdDistGeom.EmbedMultipleConfs(
            molecule, numConfs=config.count, params=parameters
        )
    )
    if not identifiers:
        parameters.useRandomCoords = True
        parameters.maxIterations = MAX_ITERATIONS
        identifiers = list(
            rdDistGeom.EmbedMultipleConfs(
                molecule, numConfs=config.count, params=parameters
            )
        )
    if not identifiers:
        raise ValueError("RDKit could not embed conformers")
    method, relaxed = _relax(molecule=molecule, method=config.relaxation)
    ranked = sorted(
        zip(identifiers, relaxed, strict=True),
        key=lambda item: float("inf") if item[1][1] is None else item[1][1],
    )
    return _select(
        molecule=molecule,
        ranked=ranked,
        config=config,
        smiles=smiles,
        charge=charge,
        spin=spin,
        method=method,
    )


def _relax(
    *, molecule: Chem.Mol, method: str
) -> tuple[str, list[tuple[int | None, float | None]]]:
    if method == "auto":
        method = (
            "mmff" if rdForceFieldHelpers.MMFFHasAllMoleculeParams(molecule) else "uff"
        )
    if method == "none":
        return method, [(None, None)] * molecule.GetNumConformers()
    if method == "mmff" and rdForceFieldHelpers.MMFFHasAllMoleculeParams(molecule):
        return method, list(
            rdForceFieldHelpers.MMFFOptimizeMoleculeConfs(
                molecule, numThreads=1, maxIters=MAX_ITERATIONS
            )
        )
    if method == "uff" and rdForceFieldHelpers.UFFHasAllMoleculeParams(molecule):
        return method, list(
            rdForceFieldHelpers.UFFOptimizeMoleculeConfs(
                molecule, numThreads=1, maxIters=MAX_ITERATIONS
            )
        )
    raise ValueError(
        f"{method} parameters unavailable; explicitly select --relaxation none"
    )


def _select(
    *,
    molecule: Chem.Mol,
    ranked: list[tuple[int, tuple[int | None, float | None]]],
    config: ConformerConfig,
    smiles: str,
    charge: int,
    spin: int | None,
    method: str,
) -> list[dict[str, object]]:
    kept: list[int] = []
    result: list[dict[str, object]] = []
    # Force-field relaxation can merge conformers; prune again by heavy-atom RMSD.
    heavy = Chem.RemoveHs(molecule)
    for identifier, (status, energy) in ranked:
        if any(
            rdMolAlign.GetBestRMS(
                Chem.Mol(heavy), heavy, prbId=identifier, refId=previous
            )
            < config.rmsd_prune
            for previous in kept
        ):
            continue
        kept.append(identifier)
        result.append(
            {
                "smiles": smiles,
                "xyz": Chem.MolToXYZBlock(molecule, confId=identifier),
                "charge": charge,
                "multiplicity": spin,
                "conformer": {
                    "index": identifier,
                    "force_field": method,
                    "energy_kcal_mol": energy,
                    "relaxation_converged": status == 0 if status is not None else None,
                },
            }
        )
        if len(result) == config.keep:
            break
    return result


def generate_geometries(
    *,
    workspace: Path,
    value: str,
    config: ConformerConfig,
    force: bool = False,
    no_save: bool = False,
) -> list[dict[str, object]]:
    from pfas.core import protonation

    policy = scientific.execution_policy(force=force, no_save=no_save)
    molecule_id = None
    if policy.save:
        scientific.require_current(workspace=workspace)
        with storage.connect(workspace=workspace, write=True) as db:
            molecule_id, smiles, _ = scientific.resolve(db=db, value=value)
    elif value.isdecimal() or value.startswith("molecule:"):
        with storage.connect(workspace=workspace) as db:
            smiles = protonation.lookup(db=db, identifier=value)["smiles"]
    else:
        smiles = value
    arguments = {
        "program": "rdkit",
        "version": rdBase.rdkitVersion,
        "method": METHOD,
        "smiles": smiles,
        "settings": asdict(config),
        "protocol_version": 1,
        **policy.provenance(),
    }
    if policy.save and not policy.bypass_cache:
        cached = _cached(workspace=workspace, arguments=arguments)
        if cached:
            return cached
    generated = generate(smiles=smiles, config=config)
    if not policy.save:
        return [
            row | {"created_by": "rdkit", "parameters": arguments} for row in generated
        ]
    assert molecule_id is not None
    return _persist(
        workspace=workspace,
        molecule_id=molecule_id,
        generated=generated,
        arguments=arguments,
        bypass_cache=policy.bypass_cache,
    )


def _cached(
    *, workspace: Path, arguments: dict[str, object]
) -> list[dict[str, object]]:
    with storage.connect(workspace=workspace) as db:
        return _cached_ensemble(db=db, arguments=arguments)


def _cached_ensemble(
    *, db: sqlite3.Connection, arguments: dict[str, object]
) -> list[dict[str, object]]:
    latest = db.execute(
        "SELECT json_extract(parameters_json,'$.ensemble_id') FROM geometries "
        "WHERE created_by='rdkit' AND json_extract(parameters_json,'$.ensemble_hash')=? ORDER BY rowid DESC LIMIT 1",
        (scientific.computation_hash(arguments),),
    ).fetchone()
    if latest is None:
        return []
    rows = db.execute(
        "SELECT id FROM geometries WHERE json_extract(parameters_json,'$.ensemble_id')=? "
        "ORDER BY json_extract(parameters_json,'$.rank')",
        (latest[0],),
    ).fetchall()
    return [scientific.geometry_record(db=db, geometry_id=row["id"]) for row in rows]


def _persist(
    *,
    workspace: Path,
    molecule_id: int,
    generated: list[dict[str, object]],
    arguments: dict[str, object],
    bypass_cache: bool = False,
) -> list[dict[str, object]]:
    result = []
    ensemble_id = uuid.uuid4().hex
    with storage.connect(workspace=workspace, write=True) as db:
        cached = [] if bypass_cache else _cached_ensemble(db=db, arguments=arguments)
        if cached:
            return cached
        db.execute(
            "UPDATE molecules SET charge=coalesce(charge,?),multiplicity=coalesce(multiplicity,?) WHERE id=?",
            (generated[0]["charge"], generated[0]["multiplicity"], molecule_id),
        )
        for rank, row in enumerate(generated):
            details = arguments | {
                "rank": rank,
                "ensemble_id": ensemble_id,
                "conformer": row["conformer"],
                "charge": row["charge"],
                "multiplicity": row["multiplicity"],
                "ensemble_hash": scientific.computation_hash(arguments),
            }
            identifier = scientific.insert_geometry(
                db=db,
                molecule_id=molecule_id,
                xyz=str(row["xyz"]),
                created_by="rdkit",
                program_version=rdBase.rdkitVersion,
                parameters=details
                | {"input_hash": scientific.computation_hash(details)},
            )
            result.append(scientific.geometry_record(db=db, geometry_id=identifier))
    return result
