"""Build an ordered molecular starting pose in the preparation interpreter."""

import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from dashboard.core import candidates, config, models
from dashboard.core.chemistry import interaction, preparation, xyz

if TYPE_CHECKING:
    from dashboard.core.jobs.tasks import Manager

TRIFLUOROACETATE = "O=C([O-])C(F)(F)F"
HOST, GUEST = interaction.LEGS[1:]
POSE_FILE = "starting-pose.json"
POSE_RECEIPT_PREFIX = "starting_pose/"
ARCHIVED_MOL_FILES = {"candidate": "candidate.mol", "tfa": "tfa.mol"}
PREPARATION_MANIFEST = "manifest.json"
MAX_ARCHIVED_ATTEMPTS = 5
MAX_SMILES_LENGTH = 4000


class Component(NamedTuple):
    mol_hash: str
    smiles: str
    charge: int
    radical: bool
    elements: list[str]
    positions: list[list[float]]
    archived: bool


def checked_component(path: Path, smiles: str, archived: bool) -> Component:
    from rdkit import Chem

    graph = Chem.MolFromSmiles(smiles)
    if graph is None:
        raise ValueError("Invalid component SMILES")
    generated = Chem.MolFromMolFile(str(path), removeHs=False)
    expected = Chem.AddHs(graph)
    if generated is None or Counter(
        atom.GetAtomicNum() for atom in generated.GetAtoms()
    ) != Counter(atom.GetAtomicNum() for atom in expected.GetAtoms()):
        raise ValueError("Generated component composition differs from SMILES")
    if not generated.HasSubstructMatch(expected, useChirality=True):
        raise ValueError("Generated component identity differs from SMILES")
    return Component(
        preparation.digest(path),
        smiles,
        Chem.GetFormalCharge(graph),
        any(atom.GetNumRadicalElectrons() for atom in graph.GetAtoms()),
        [atom.GetSymbol() for atom in generated.GetAtoms()],
        generated.GetConformer().GetPositions().tolist(),
        archived,
    )


def component(smiles: str, base: Path) -> Component:
    from smiles_to_qe import run_obabel

    archived = base.with_suffix(".mol")
    if archived.is_file():
        try:
            return checked_component(archived, smiles, True)
        except ValueError:
            archived.unlink()
    return checked_component(run_obabel(smiles, str(base)), smiles, False)


def write_pose(*, host: str, guest: str, output: Path) -> None:
    sys.path.insert(0, str(config.ROOT / "qespresso_pipeline"))
    from numpy import array, isfinite
    from run_adsorption_case import place_molecular_pair

    components = [
        component(smiles, output.parent / leg)
        for leg, smiles in ((HOST, host), (GUEST, guest))
    ]
    host_component, guest_component = components
    positions = place_molecular_pair(
        array(host_component.positions),
        array(guest_component.positions),
        preparation.COMPLEX_GAP,
    )
    if not isfinite(positions).all():
        raise ValueError("Generated coordinates are not finite")
    output.write_text(json.dumps(describe_pose(components, positions.tolist())))


def describe_pose(
    components: list[Component],
    positions: list[list[float]],
) -> dict:
    elements = [element for item in components for element in item.elements]
    host_count = len(components[0].elements)
    lines = [
        " ".join([symbol, *(str(value) for value in row)])
        for symbol, row in zip(elements, positions, strict=True)
    ]
    frame = xyz.frame([str(len(lines)), "Candidate starting pose", *lines])
    host, guest = (
        list(range(1, host_count + 1)),
        list(range(host_count + 1, len(lines) + 1)),
    )
    charges = [
        sum(item.charge for item in components),
        *(item.charge for item in components),
    ]
    radicals = [
        any(item.radical for item in components),
        *(item.radical for item in components),
    ]
    fragments = [
        frame,
        interaction.fragment(frame, host, HOST),
        interaction.fragment(frame, guest, GUEST),
    ]
    spins = {}
    for name, geometry, charge, radical in zip(
        interaction.LEGS, fragments, charges, radicals, strict=True
    ):
        electrons = (
            sum(xyz.ELEMENTS.index(element) + 1 for element in geometry.elements)
            - charge
        )
        spins[name] = {
            "charge": charge,
            "multiplicity": None if radical or electrons % 2 else 1,
        }
    return {
        "xyz": frame.xyz,
        "host": host,
        "guest": guest,
        "spins": spins,
        "provenance": {
            "source": "candidate_tfa",
            "units": "angstrom",
            "gap": preparation.COMPLEX_GAP,
            "components": {
                leg: {
                    "smiles": item.smiles,
                    "charge": item.charge,
                    "mol_sha256": item.mol_hash,
                    "source": "archived_preparation" if item.archived else "open_babel",
                }
                for leg, item in zip((HOST, GUEST), components, strict=True)
            },
            "geometry_hashes": {
                leg: interaction.geometry_identity(geometry)
                for leg, geometry in zip(interaction.LEGS, fragments, strict=True)
            },
        },
    }


def prepare(manager: "Manager", candidate: str, guest: str | None, anion: bool) -> dict:
    identity = manager.candidates.get(candidate)
    if not identity or candidate == candidates.TFA["id"]:
        raise ValueError("Select a candidate host")
    guest = (
        guest
        if guest is not None
        else TRIFLUOROACETATE
        if anion
        else candidates.TFA["smiles"]
    )
    if not guest.strip() or len(guest) > MAX_SMILES_LENGTH:
        raise ValueError("Supply a valid adsorbate SMILES")
    pose = execute_preparation(manager, identity, guest)
    pose["provenance"].update(candidate=candidate, host_cid=identity["cid"])
    receipt_id = uuid4().hex
    manager.store.set_metadata(
        POSE_RECEIPT_PREFIX + receipt_id,
        {key: pose[key] for key in ("host", "guest", "spins", "provenance")},
    )
    pose["provenance"]["receipt_id"] = receipt_id
    return pose


def archived_component(
    manager: "Manager", identity: models.CandidateRecord, system: str
) -> Path | None:
    for task in manager.store.prepared(identity["id"], "candidate")[
        :MAX_ARCHIVED_ATTEMPTS
    ]:
        directory = manager.config.artifacts / task["id"]
        try:
            source = json.loads((directory / PREPARATION_MANIFEST).read_text())[
                "source"
            ]
            if (
                all(source.get(key) == identity[key] for key in ("smiles", "cid"))
                and source.get("candidate") == identity["id"]
            ):
                path = directory / ARCHIVED_MOL_FILES[system]
                if path.is_file():
                    return path
        except (OSError, KeyError, ValueError):
            continue
    return None


def execute_preparation(
    manager: "Manager", identity: models.CandidateRecord, guest: str
) -> dict:
    with TemporaryDirectory(prefix="pfas-pose-") as directory:
        work = Path(directory)
        host_archive = archived_component(manager, identity, "candidate")
        guest_archive = (
            archived_component(manager, candidates.TFA, "tfa")
            if guest == candidates.TFA["smiles"]
            else None
        )
        for leg, archive in ((HOST, host_archive), (GUEST, guest_archive)):
            if archive is not None:
                try:
                    shutil.copyfile(archive, work / (leg + ".mol"))
                except OSError:
                    (work / (leg + ".mol")).unlink(missing_ok=True)
        command = [
            manager.config.prepare_python,
            "-m",
            "dashboard.app.starting_pose",
            identity["smiles"],
            guest,
            str(work / POSE_FILE),
        ]
        result = subprocess.run(
            command,
            env=manager.chem_env,
            capture_output=True,
            check=False,
            text=True,
            timeout=manager.config.prepare_timeout,
        )
        if result.returncode:
            raise ValueError(
                result.stderr.strip().splitlines()[-1]
                if result.stderr.strip()
                else "Starting pose preparation failed"
            )
        return json.loads((work / POSE_FILE).read_text())
