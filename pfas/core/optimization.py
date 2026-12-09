"""Explicit local GFN2-xTB execution and scientific evidence registration."""

import os
import shutil
import sqlite3
import subprocess
import tempfile
import warnings
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import cast

from rdkit import Chem

from dashboard.core.chemistry import interaction
from dashboard.core.chemistry.engine_adapters import base, output, xtb
from dashboard.core.chemistry.engine_models import Operation
from engine_cli import core as execution
from engines.core import command_builders
from pfas.core import (
    complexes,
    coordinates,
    pose_geometry,
    pose_validation,
    protonation,
    scientific,
)
from pfas.core import workspace as storage

STDOUT_FILE = "stdout.log"
STDERR_FILE = "stderr.log"
RUN_DIRECTORY = "runs"
DEFAULT_TIMEOUT = scientific.DEFAULT_XTB_TIMEOUT
PROTOCOL_VERSION = 1


def validate_input(*, data: dict[str, object]) -> scientific.MolecularData:
    smiles, xyz = data.get("smiles"), data.get("xyz")
    charge, spin = data.get("charge"), data.get("multiplicity")
    if not isinstance(smiles, str) or not isinstance(xyz, str):
        raise ValueError("Molecular JSON requires smiles and xyz strings")  # noqa: TRY004 - invalid wire data
    if type(charge) is not int or type(spin) is not int:
        raise ValueError("Resolved integer charge and multiplicity required for xTB")
    frames = coordinates.ensemble(xyz)
    if len(frames) != 1:
        raise ValueError("xTB requires one geometry")
    coordinates.validate_spin(frames[0], charge, spin)
    molecular: scientific.MolecularData = {
        "smiles": smiles,
        "xyz": xyz,
        "charge": charge,
        "multiplicity": spin,
    }
    secondary = data.get("secondary_smiles")
    if secondary is not None:
        boundary = data.get("fragment_boundary")
        if not isinstance(secondary, str) or type(boundary) is not int:
            raise ValueError(
                "Complex input requires secondary SMILES and an integer fragment boundary"
            )
        primary, guest = complexes.fragments(xyz=xyz, boundary=boundary)
        interaction.validate_fragment_spacing(primary, guest)
        symbols, points = pose_geometry.read(xyz)
        distances, radii = pose_geometry.contact_distances(symbols, points, boundary)
        if (distances < pose_geometry.INITIAL_CLASH_SCALE * radii).any():
            raise ValueError(
                "Initial steric clash; regenerate with combine --method docking to resolve clashes"
            )
        _validate_composition(smiles, primary.elements)
        _validate_composition(secondary, guest.elements)
        molecular.update(secondary_smiles=secondary, fragment_boundary=boundary)
    else:
        if (
            data.get("fragment_boundary") is not None
            or data.get("secondary_molecule_id") is not None
        ):
            raise ValueError("Complex metadata requires secondary SMILES")
        _validate_composition(smiles, frames[0].elements)
    return molecular


def _validate_composition(smiles: str, elements: tuple[str, ...]) -> None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid molecular SMILES")
    expected = Counter(atom.GetSymbol() for atom in Chem.AddHs(molecule).GetAtoms())
    if Counter(elements) != expected:
        raise ValueError("XYZ component element counts disagree with SMILES")


def register_input(
    *, workspace: Path, data: dict[str, object]
) -> tuple[int, str, scientific.MolecularData]:
    molecular = validate_input(data=data)
    with storage.connect(workspace=workspace, write=True) as db:
        molecule_id, _, _ = scientific.resolve(db=db, value=molecular["smiles"])
        secondary_id = None
        if "secondary_smiles" in molecular:
            secondary_id, _, _ = scientific.resolve(
                db=db, value=molecular["secondary_smiles"]
            )
        _validate_identifiers(
            db=db, data=data, molecule_id=molecule_id, secondary_id=secondary_id
        )
        if "geometry_id" in data:
            geometry_id = str(data["geometry_id"])
            stored = scientific.geometry_record(db=db, geometry_id=geometry_id)
            for key in (
                "molecule_id",
                "secondary_molecule_id",
                "fragment_boundary",
                "xyz",
            ):
                expected = (
                    molecule_id
                    if key == "molecule_id"
                    else secondary_id
                    if key == "secondary_molecule_id"
                    else data.get(key)
                )
                if stored.get(key) != expected:
                    raise ValueError(f"Supplied geometry ID disagrees with {key}")
        else:
            geometry_id = scientific.insert_geometry(
                db=db,
                molecule_id=molecule_id,
                secondary_molecule_id=secondary_id,
                fragment_boundary=molecular.get("fragment_boundary"),
                xyz=molecular["xyz"],
                parameters={
                    "charge": molecular["charge"],
                    "multiplicity": molecular["multiplicity"],
                },
            )
    return molecule_id, geometry_id, molecular


def _validate_identifiers(
    *,
    db: sqlite3.Connection,
    data: dict[str, object],
    molecule_id: int,
    secondary_id: int | None,
) -> None:
    for key, expected in (
        ("molecule_id", molecule_id),
        ("secondary_molecule_id", secondary_id),
    ):
        if key in data and (type(data[key]) is not int or data[key] != expected):
            raise ValueError(f"Supplied {key} disagrees with SMILES")
    if "candidate_id" in data:
        row = db.execute(
            "SELECT molecule_id FROM candidates WHERE id=?",
            (str(data["candidate_id"]),),
        ).fetchone()
        if row is None or row[0] != molecule_id:
            raise ValueError("Supplied candidate ID disagrees with SMILES")


def optimize(
    *,
    workspace: Path,
    data: dict[str, object],
    cpus: int = 1,
    executable: str = "xtb",
    runtime: str = "native",
    image: Path | None = None,
    container_executable: str = "apptainer",
    force: bool = False,
    no_save: bool = False,
    timeout: int = DEFAULT_TIMEOUT,
    solvation: str = "gas",
    solvent: str | None = None,
    opt_level: str | None = None,
    ph: float | None = None,
    validation: pose_geometry.ValidationConfig | None = None,
) -> dict[str, object]:
    """Pre-optimize in a unique working directory; store only an accepted geometry."""
    validation = pose_geometry.ValidationConfig() if validation is None else validation
    policy = scientific.execution_policy(force=force, no_save=no_save)
    if runtime not in ("native", "apptainer"):
        raise ValueError("runtime must be native or apptainer")
    if runtime == "native" and image is not None:
        raise ValueError("native runtime excludes --image")
    if timeout < 1:
        raise ValueError("timeout must be positive")
    # Validate input and runtime before registering data or creating run files.
    molecular = validate_input(data=data)
    protonation.require_aqueous_species(
        data=data, solvation=solvation, solvent=solvent, ph=ph
    )
    builder = command_builders.XTBCommandBuilder(
        input_file=Path(base.SOURCE_FILE),
        input_name=base.SOURCE_FILE,
        charge=cast(int, molecular["charge"]),
        multiplicity=cast(int, molecular["multiplicity"]),
        cpus=cpus,
        optimize=True,
        executable=executable,
        solvation=solvation,
        solvent=solvent,
        opt_level=opt_level,
    )
    container = (
        execution.ApptainerArgs(
            image=execution.resolve_container_image(
                builder=builder, engine_name="xTB", image=image
            ),
            executable=container_executable,
        )
        if runtime == "apptainer"
        else None
    )
    _require_available(builder=builder, container=container)
    if not policy.save:
        result = _run_development(
            builder=builder,
            container=container,
            molecular=molecular,
            timeout=timeout,
            validation=validation,
        )
        result["parameters"] = {
            "native_argv": builder.get_command(),
            "solvation": solvation,
            "solvent": solvent,
            "opt_level": opt_level,
            "validation": asdict(validation),
            "ph": ph,
            **policy.provenance(),
        }
        if "component_states" in data and "error" not in result:
            result["component_states"] = data["component_states"]
        return result
    scientific.require_current(workspace=workspace)
    molecule_id, input_id, molecular = register_input(workspace=workspace, data=data)
    arguments = _optimization_arguments(
        builder=builder, molecular=molecular, container=container
    )
    arguments.update(policy.provenance())
    arguments.update(validation=asdict(validation), ph=ph)
    arguments["parent_geometry_id"] = input_id
    with storage.connect(workspace=workspace) as db:
        parent = scientific.geometry_record(db=db, geometry_id=input_id)
        if "component_states" in parent:
            arguments["component_states"] = parent["component_states"]
        cached = (
            None
            if policy.bypass_cache or arguments["version"] is None
            else scientific.cached_geometry(db=db, arguments=arguments)
        )
        if cached:
            return scientific.geometry_record(db=db, geometry_id=cached["id"])
    return _run_optimization(
        workspace=workspace,
        builder=builder,
        container=container,
        molecular=molecular,
        molecule_id=molecule_id,
        input_id=input_id,
        arguments=arguments,
        timeout=timeout,
        bypass_cache=policy.bypass_cache,
    )


def _require_available(
    *,
    builder: command_builders.XTBCommandBuilder,
    container: execution.ApptainerArgs | None,
) -> None:
    if container is None and shutil.which(builder.executable) is None:
        raise ValueError(
            "xTB executable not found on PATH.\n\n"
            "Use an explicit executable:\n  --executable /path/to/xtb\n\n"
            "Or use the Apptainer runtime:\n  --runtime apptainer\n\n"
            + execution.container_build_help(builder=builder)
        )
    # Convert probe diagnostics into one CLI error, retaining runtime failure details.
    with warnings.catch_warnings(record=True) as diagnostics:
        warnings.simplefilter("always", RuntimeWarning)
        available = execution.is_available(builder=builder, apptainer=container)
    if available:
        return
    runtime = "apptainer" if container else "native"
    details = "\n".join(str(item.message).strip() for item in diagnostics)
    raise ValueError(
        f"xTB executable unavailable in the {runtime} runtime: {builder.executable}.\n"
        "Check --executable PATH and the selected runtime."
        + (f"\n{details}" if details else "")
    )


def _effective_environment(
    builder: command_builders.XTBCommandBuilder,
) -> dict[str, str]:
    names = ("PATH", "LD_LIBRARY_PATH", "XTBPATH", "XTBHOME", "OMP_STACKSIZE")
    return {
        name: os.environ[name] for name in names if name in os.environ
    } | builder.get_environment()


def _optimization_arguments(
    *,
    builder: command_builders.XTBCommandBuilder,
    molecular: scientific.MolecularData,
    container: execution.ApptainerArgs | None,
) -> dict[str, object]:
    version = execution.get_version(builder=builder, apptainer=container)
    resolved = shutil.which(builder.executable) if container is None else None
    arguments: dict[str, object] = {
        "program": "xtb",
        "version": version,
        "operation": "preoptimization",
        "smiles": molecular["smiles"],
        "xyz_hash": scientific.digest(molecular["xyz"]),
        "charge": molecular["charge"],
        "multiplicity": molecular["multiplicity"],
        "native_argv": builder.get_command(),
        "environment": _effective_environment(builder),
        "runtime": "apptainer" if container else "native",
        "image_hash": storage.hash_file(path=container.image) if container else None,
        "executable_hash": storage.hash_file(path=Path(resolved)) if resolved else None,
        "protocol_version": PROTOCOL_VERSION,
    }
    return arguments


def _run_optimization(
    *,
    workspace: Path,
    builder: command_builders.XTBCommandBuilder,
    container: execution.ApptainerArgs | None,
    molecular: scientific.MolecularData,
    molecule_id: int,
    input_id: str,
    arguments: dict[str, object],
    timeout: int,
    bypass_cache: bool = False,
) -> dict[str, object]:
    root = workspace / RUN_DIRECTORY
    root.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="xtb-", dir=root)).resolve()
    (directory / builder.input_name).write_text(molecular["xyz"])
    command = execution.build_command(
        argv=builder.get_command(),
        workdir=directory,
        env=builder.get_environment(),
        apptainer=container,
    )
    result = _execute(directory=directory, command=command, timeout=timeout)
    if "error" in result:
        return result
    try:
        return _save_preoptimization(
            workspace=workspace,
            directory=directory,
            input_id=input_id,
            molecule_id=molecule_id,
            arguments=arguments,
            bypass_cache=bypass_cache,
        )
    except (OSError, ValueError) as error:
        return {"error": str(error), "working_directory": str(directory)}


def _execute(*, directory: Path, command: list[str], timeout: int) -> dict[str, object]:
    """Execute and check convergence without any database access."""
    try:
        with (
            (directory / STDOUT_FILE).open("w") as stdout,
            (directory / STDERR_FILE).open("w") as stderr,
        ):
            process = subprocess.run(
                command, stdout=stdout, stderr=stderr, timeout=timeout, check=False
            )
        if process.returncode:
            diagnostics = (directory / STDERR_FILE).read_text().strip()
            return {
                "error": f"xTB exited with status {process.returncode}"
                + (f": {diagnostics}" if diagnostics else ""),
                "working_directory": str(directory),
            }
        parsed = xtb.parse(
            Operation.OPTIMIZATION,
            output.CalculationArtifacts(
                directory,
                (directory / STDOUT_FILE).read_text(),
                (directory / STDERR_FILE).read_text(),
            ),
        )
        if not parsed["accepted"]:
            return {
                "error": parsed["reason"] or "xTB scientific output validation failed",
                "working_directory": str(directory),
            }
        return {}
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return {
            "error": f"{type(error).__name__}: {error}",
            "working_directory": str(directory),
        }


def _optimized_xyz(*, directory: Path, input_xyz: str) -> str:
    xyz = (directory / xtb.OPTIMIZED_FILE).read_bytes().decode()
    frames = coordinates.ensemble(xyz)
    if len(frames) != 1:
        raise ValueError("xTB optimization must return one geometry")
    if frames[0].elements != coordinates.ensemble(input_xyz)[0].elements:
        raise ValueError("Optimization changed ordered atoms")
    return xyz


def _save_preoptimization(
    *,
    workspace: Path,
    directory: Path,
    input_id: str,
    molecule_id: int,
    arguments: dict[str, object],
    bypass_cache: bool = False,
) -> dict[str, object]:
    with storage.connect(workspace=workspace, write=True) as db:
        cached = (
            None
            if bypass_cache or arguments["version"] is None
            else scientific.cached_geometry(db=db, arguments=arguments)
        )
        if cached:
            return scientific.geometry_record(db=db, geometry_id=cached["id"])
        parent = scientific.geometry_record(db=db, geometry_id=input_id)
        xyz = _optimized_xyz(directory=directory, input_xyz=str(parent["xyz"]))
        boundary = cast(int | None, parent.get("fragment_boundary"))
        original = pose_validation.reference(db=db, record=parent)
        validation = pose_geometry.validate_pose(
            xyz=xyz,
            reference_xyz=original,
            boundary=boundary,
            smiles=str(parent["smiles"]),
            secondary_smiles=cast(str | None, parent.get("secondary_smiles")),
            config=pose_geometry.ValidationConfig(
                **cast(dict, arguments["validation"])
            ),
        )
        if not validation["valid"]:
            return _reject_pose(
                db=db,
                workspace=workspace,
                directory=directory,
                input_id=input_id,
                molecule_id=molecule_id,
                arguments=arguments,
                validation=validation,
            )
        parsed = xtb.parse(
            Operation.OPTIMIZATION,
            output.CalculationArtifacts(
                directory,
                (directory / STDOUT_FILE).read_text(),
                (directory / STDERR_FILE).read_text(),
            ),
        )
        parameters = arguments | {
            "input_hash": scientific.computation_hash(arguments),
            "method": "GFN2-xTB",
            "converged": True,
            "pose_validation": validation,
            "energy_hartree": parsed["energy"],
            "working_directory": str(directory),
        }
        identifier = scientific.insert_geometry(
            db=db,
            molecule_id=molecule_id,
            xyz=xyz,
            created_by="xtb",
            program_version=cast(str | None, arguments["version"]),
            parameters=parameters,
            parent_geometry_id=input_id,
            secondary_molecule_id=cast(int | None, parent.get("secondary_molecule_id")),
            fragment_boundary=boundary,
        )
        return scientific.geometry_record(db=db, geometry_id=identifier)


def _run_development(
    *,
    builder: command_builders.XTBCommandBuilder,
    container: execution.ApptainerArgs | None,
    molecular: scientific.MolecularData,
    timeout: int,
    validation: pose_geometry.ValidationConfig,
) -> dict[str, object]:
    # Both native and container runs leave no input files, outputs or catalog records.
    with tempfile.TemporaryDirectory(prefix="pfas-xtb-dev-") as temporary:
        directory = Path(temporary).resolve()
        (directory / builder.input_name).write_text(molecular["xyz"])
        command = execution.build_command(
            argv=builder.get_command(),
            workdir=directory,
            env=builder.get_environment(),
            apptainer=container,
        )
        result = _execute(directory=directory, command=command, timeout=timeout)
        result.pop("working_directory", None)
        if "error" in result:
            return result
        try:
            xyz = _optimized_xyz(directory=directory, input_xyz=molecular["xyz"])
            validity = pose_geometry.validate_pose(
                xyz=xyz,
                reference_xyz=molecular["xyz"],
                boundary=molecular.get("fragment_boundary"),
                config=validation,
                smiles=molecular["smiles"],
                secondary_smiles=molecular.get("secondary_smiles"),
            )
            if not validity["valid"]:
                return {
                    "error": "Chemical pose validation failed",
                    "converged": True,
                    "pose_validation": validity,
                    "rejected_xyz": xyz,
                }
            optimized = validate_input(data=dict(molecular) | {"xyz": xyz})
            return dict(optimized) | {
                "created_by": "xtb",
                "converged": True,
                "pose_validation": validity,
            }
        except (OSError, ValueError) as error:
            return {"error": str(error)}


def _reject_pose(
    *,
    db: sqlite3.Connection,
    workspace: Path,
    directory: Path,
    input_id: str,
    molecule_id: int,
    arguments: dict[str, object],
    validation: dict[str, object],
) -> dict[str, object]:
    artifacts = {}
    for filename in (STDOUT_FILE, STDERR_FILE, xtb.OPTIMIZED_FILE):
        artifacts[filename] = storage.put_artifact(
            db=db, workspace=workspace, source=directory / filename
        )
    result: dict[str, object] = {
        "error": "Chemical pose validation failed",
        "converged": True,
        "pose_validation": validation,
        "artifacts": artifacts,
        "working_directory": str(directory),
    }
    job_id = scientific.start_job(
        db=db, molecule_id=molecule_id, arguments=arguments, input_geometry_id=input_id
    )
    scientific.finish_job(
        db=db, job_id=job_id, outputs=result, status=scientific.FAILED
    )
    return result | {"job_id": job_id}
