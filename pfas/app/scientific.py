"""Terminal adapters for embedding and inline geometry queries."""

import argparse
import json
import sys
from pathlib import Path
from typing import cast

from pfas.app import completion
from pfas.core import migration, scientific
from pfas.core import workspace as storage


def migrate(*, workspace: Path | None) -> dict[str, str | int]:
    return migration.migrate(workspace=storage.workspace_path(workspace=workspace))


PROGRESS_INTERVAL_SECONDS = 5.0
INTERACTIVE_PROGRESS_INTERVAL_SECONDS = 0.1


class BatchProgress:
    def __init__(self) -> None:
        self.last_update = -PROGRESS_INTERVAL_SECONDS
        self.finished = False

    def __call__(self, summary: dict[str, object]) -> None:
        elapsed = float(str(summary["elapsed_seconds"]))
        completed = int(str(summary["completed"])) + int(str(summary["cache_hits"]))
        total = summary["unique_molecules"]
        final = completed == total
        interactive = sys.stderr.isatty()
        interval = (
            INTERACTIVE_PROGRESS_INTERVAL_SECONDS
            if interactive
            else PROGRESS_INTERVAL_SECONDS
        )
        if self.finished or (not final and elapsed - self.last_update < interval):
            return
        line = (
            f"RDKit: {completed}/{total} | Successful: {summary['successful_geometries']}"
            f" | Cached: {summary['cache_hits']} | Failed: {summary['failed']} | {elapsed:.1f}s"
        )
        print(
            ("\r" if interactive else "") + line,
            end="" if interactive and not final else "\n",
            file=sys.stderr,
            flush=True,
        )
        self.last_update = elapsed
        self.finished = final


def rdkit(
    *,
    workspace: Path | None,
    value: str | None,
    all_candidates: bool,
    workers: int | None,
    seed: int | None,
    force: bool,
    no_save: bool = False,
    charge: int | None,
    multiplicity: int | None,
    conformers: int | None = None,
    keep: int = 10,
    rmsd_prune: float = 0.5,
    relaxation: str = "auto",
) -> dict[str, object] | list[dict[str, object]]:
    from pfas.core import embedding, rdkit_geometry

    path = storage.workspace_path(workspace=workspace)
    if conformers is not None:
        from pfas.core import conformers as ensemble

        if (
            not value
            or value == "status"
            or all_candidates
            or workers is not None
            or charge is not None
            or multiplicity is not None
        ):
            raise ValueError(
                "Multiple conformers require one candidate/SMILES and no electronic-state overrides"
            )
        return ensemble.generate_geometries(
            workspace=path,
            value=value,
            config=ensemble.ConformerConfig(
                count=conformers,
                keep=keep,
                rmsd_prune=rmsd_prune,
                relaxation=relaxation,
                seed=rdkit_geometry.DEFAULT_SEED if seed is None else seed,
            ),
            force=force,
            no_save=no_save,
        )
    if value == "status":
        if (
            all_candidates
            or workers is not None
            or seed is not None
            or force
            or no_save
            or charge is not None
            or multiplicity is not None
        ):
            raise ValueError("rdkit status does not accept generation settings")
        return dict(embedding.status(workspace=path))
    if all_candidates:
        if value or charge is not None or multiplicity is not None:
            raise ValueError(
                "--all excludes positional inputs and individual state overrides"
            )
        return embedding.generate_batch(
            workspace=path,
            workers=1 if workers is None else workers,
            seed=rdkit_geometry.DEFAULT_SEED if seed is None else seed,
            force=force,
            no_save=no_save,
            progress=BatchProgress(),
        )
    if not value or workers is not None:
        raise ValueError("Supply a candidate/SMILES, or --all with optional --workers")
    result = embedding.generate(
        workspace=path,
        value=value,
        seed=rdkit_geometry.DEFAULT_SEED if seed is None else seed,
        force=force,
        no_save=no_save,
        charge=charge,
        multiplicity=multiplicity,
    )
    if result.get("multiplicity") is None and "error" not in result:
        print(
            "Electronic state unresolved; xTB requires an explicit state.",
            file=sys.stderr,
        )
    return result


def get_geometry(
    *,
    workspace: Path | None,
    candidate_id: str | None,
    geometry_id: str | None,
    method: str,
) -> dict[str, object]:
    if bool(candidate_id) == bool(geometry_id):
        raise ValueError("Supply a candidate ID or --geometry-id")
    return scientific.get_geometry(
        workspace=storage.read_workspace(workspace=workspace),
        candidate_id=candidate_id,
        geometry_id=geometry_id,
        method=method,
    )


def list_geometries(
    *,
    workspace: Path | None,
    candidate_id: str,
    verbose: bool = False,
    xyz: bool = False,
) -> list[dict[str, object]]:
    return [
        dict(row)
        for row in scientific.list_geometries(
            workspace=storage.read_workspace(workspace=workspace),
            candidate_id=candidate_id,
            verbose=verbose,
            xyz=xyz,
        )
    ]


def add_parsers(groups: argparse._SubParsersAction) -> None:
    parser = groups.add_parser(
        "rdkit", help="ETKDGv3 initial geometry; partial failures exit 1"
    )
    parser.add_argument(
        "value", nargs="?", help="cluster ID, SMILES, or status"
    ).completer = completion.molecular_selectors
    parser.add_argument("--all", dest="all_candidates", action="store_true")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--conformers", type=int, help="Generate an array of isolated conformers"
    )
    parser.add_argument("--keep", type=int, default=10)
    parser.add_argument("--rmsd-prune", type=float, default=0.5)
    parser.add_argument(
        "--relaxation", choices=("auto", "mmff", "uff", "none"), default="auto"
    )
    add_execution_options(parser)
    parser.add_argument("--charge", type=int)
    parser.add_argument("--multiplicity", type=int)
    parser.set_defaults(func=rdkit)


def xtb(
    *,
    workspace: Path | None,
    cpus: int,
    executable: str,
    runtime: str,
    image: Path | None,
    container_executable: str,
    force: bool,
    no_save: bool = False,
    timeout: int,
    optimize: bool,
    solvation: str = "gas",
    solvent: str | None = None,
    opt_level: str | None = None,
    ph: float | None = None,
) -> dict[str, object] | list[dict[str, object]]:
    from pfas.core import optimization, protonation

    if not optimize or sys.stdin.isatty():
        raise ValueError("xtb --optimize requires molecular JSON on stdin")
    data = json.load(sys.stdin)
    if isinstance(data, list):
        if not data or any(not isinstance(item, dict) for item in data):
            raise ValueError("Expected a nonempty array of molecular JSON objects")
        # Validate every selected species before starting any calculation in a batch.
        for item in data:
            optimization.validate_input(data=item)
            protonation.require_aqueous_species(
                data=item, solvation=solvation, solvent=solvent, ph=ph
            )
        return [
            optimization.optimize(
                workspace=storage.workspace_path(workspace=workspace),
                data=item,
                cpus=cpus,
                executable=executable,
                runtime=runtime,
                image=image,
                container_executable=container_executable,
                force=force,
                no_save=no_save,
                timeout=timeout,
                solvation=solvation,
                solvent=solvent,
                opt_level=opt_level,
                ph=ph,
            )
            for item in data
        ]
    if not isinstance(data, dict):
        raise ValueError("Expected a molecular JSON object or array")  # noqa: TRY004 - invalid wire data
    return optimization.optimize(
        workspace=storage.workspace_path(workspace=workspace),
        data=data,
        cpus=cpus,
        executable=executable,
        runtime=runtime,
        image=image,
        container_executable=container_executable,
        force=force,
        no_save=no_save,
        timeout=timeout,
        solvation=solvation,
        solvent=solvent,
        opt_level=opt_level,
        ph=ph,
    )


def xtb_parser(groups: argparse._SubParsersAction) -> None:
    parser = groups.add_parser(
        "xtb", help="Optimize piped molecular JSON using GFN2-xTB"
    )
    parser.add_argument("--optimize", action="store_true", required=True)
    parser.add_argument("--cpus", type=int, default=1)
    parser.add_argument("--executable", default="xtb")
    parser.add_argument("--runtime", choices=("native", "apptainer"), default="native")
    parser.add_argument(
        "--image",
        type=Path,
        help="Apptainer image override (default: repository containers/xtb.sif)",
    )
    parser.add_argument("--container-executable", default="apptainer")
    add_execution_options(parser)
    parser.add_argument("--timeout", type=int, default=scientific.DEFAULT_XTB_TIMEOUT)
    parser.add_argument("--solvation", choices=("gas", "alpb", "gbsa"), default="gas")
    parser.add_argument("--solvent")
    parser.add_argument(
        "--opt-level",
        choices=("crude", "sloppy", "loose", "normal", "tight", "verytight", "extreme"),
    )
    parser.add_argument(
        "--ph",
        type=float,
        help="Explicit aqueous species check (approximate pH 7 only)",
    )
    parser.set_defaults(func=xtb)


def combine(
    *,
    workspace: Path | None,
    host: str,
    guest: str,
    gap: float,
    charge: int | None,
    multiplicity: int | None,
    force: bool,
    no_save: bool = False,
    method: str = "exterior",
    max_poses: int = 24,
    seed: int = 7,
) -> dict[str, object] | list[dict[str, object]]:
    from pfas.core import complexes

    if method == "docking":
        from pfas.core import docking

        return complexes.dock_geometries(
            workspace=storage.workspace_path(workspace=workspace),
            host=host,
            guest=guest,
            config=docking.DockingConfig(max_poses=max_poses, random_seed=seed),
            charge=charge,
            multiplicity=multiplicity,
            force=force,
            no_save=no_save,
        )
    if method != "exterior":
        raise ValueError("Unknown placement method")
    return complexes.combine_geometries(
        workspace=storage.workspace_path(workspace=workspace),
        host=host,
        guest=guest,
        gap=gap,
        charge=charge,
        multiplicity=multiplicity,
        force=force,
        no_save=no_save,
    )


def combine_parser(groups: argparse._SubParsersAction) -> None:
    from qespresso_pipeline import molecular_placement

    parser = groups.add_parser(
        "combine", help="Place two isolated geometries outside one another"
    )
    parser.add_argument("--host", required=True).completer = completion.geometry_ids
    parser.add_argument("--guest", required=True).completer = completion.geometry_ids
    parser.add_argument(
        "--gap", type=float, default=molecular_placement.MOLECULAR_STARTING_GAP
    )
    parser.add_argument("--charge", type=int)
    parser.add_argument("--multiplicity", type=int)
    add_execution_options(parser)
    parser.add_argument("--method", choices=("exterior", "docking"), default="exterior")
    parser.add_argument("--max-poses", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    parser.set_defaults(func=combine)


def extract_fragments(
    *,
    workspace: Path | None,
    identifier: str,
    force: bool = False,
    no_save: bool = False,
) -> list[dict[str, object]]:
    from pfas.core import complexes

    return complexes.extract_fragments(
        workspace=storage.workspace_path(workspace=workspace),
        geometry_id=identifier,
        force=force,
        no_save=no_save,
    )


def add_execution_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass cache; dirty checkouts execute without saving",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Execute without database writes or cache reuse",
    )


def validate_geometry(
    *,
    workspace: Path | None,
    identifier: str,
    dissociation_cutoff: float = 4.0,
    close_contact_scale: float = 0.78,
    connectivity_scale: float = 1.15,
) -> dict[str, object]:
    from pfas.core import pose_geometry, pose_validation

    return pose_validation.validate_geometry(
        workspace=storage.read_workspace(workspace=workspace),
        identifier=identifier,
        config=pose_geometry.ValidationConfig(
            dissociation_cutoff=dissociation_cutoff,
            close_contact_scale=close_contact_scale,
            connectivity_scale=connectivity_scale,
        ),
    )


def validate_molecule(
    *, workspace: Path | None, identifier: str, ph: float
) -> dict[str, object]:
    from pfas.core import protonation

    return protonation.validate_molecule(
        workspace=storage.read_workspace(workspace=workspace),
        identifier=identifier,
        ph=ph,
    )


def protonate_molecule(
    *,
    workspace: Path | None,
    identifier: str,
    ph: float,
    force: bool = False,
    no_save: bool = False,
) -> dict[str, object]:
    from pfas.core import protonation

    return protonation.derive(
        workspace=storage.workspace_path(workspace=workspace),
        identifier=identifier,
        ph=ph,
        force=force,
        no_save=no_save,
    )


def orca_input(
    *,
    workspace: Path | None,
    optimize: bool,
    method: str,
    basis: str | None,
    solvation: str,
    solvent: str | None,
    ph: float | None,
) -> dict[str, object] | list[dict[str, object]]:
    from pfas.core import orca_input as decks

    if sys.stdin.isatty():
        raise ValueError("orca-input requires molecular JSON on stdin")
    data = json.load(sys.stdin)
    items = data if isinstance(data, list) else [data]
    if not items or any(not isinstance(item, dict) for item in items):
        raise ValueError("Expected molecular JSON object or array")
    results = [
        decks.prepare(
            data=item,
            optimize=optimize,
            method=method,
            basis=basis,
            solvation=solvation,
            solvent=solvent,
            ph=ph,
        )
        for item in items
    ]
    return results if isinstance(data, list) else results[0]


def orca_parser(groups: argparse._SubParsersAction) -> None:
    parser = groups.add_parser(
        "orca-input",
        help="Generate ORCA native input JSON from piped geometries; does not execute",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--optimize", dest="optimize", action="store_true")
    mode.add_argument("--single-point", dest="optimize", action="store_false")
    parser.add_argument("--method", default="r2SCAN-3c")
    parser.add_argument("--basis")
    parser.add_argument("--solvation", choices=("gas", "cpcm", "smd"), default="gas")
    parser.add_argument("--solvent")
    parser.add_argument("--ph", type=float)
    parser.set_defaults(func=orca_input)


def rank_poses(*, workspace: Path | None, identifiers: list[str]) -> dict[str, object]:
    from pfas.core import pose_ranking

    failures: list[dict[str, object]] = []
    if not identifiers:
        if sys.stdin.isatty():
            raise ValueError(
                "Supply geometry IDs or pipe an array of optimized geometries"
            )
        data = json.load(sys.stdin)
        if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
            raise ValueError("Pose ranking expects an array of geometry objects")
        if any("error" not in row and "geometry_id" not in row for row in data):
            raise ValueError(
                "Catalog ranking requires saved geometry IDs; use a clean checkout without --no-save"
            )
        identifiers = [str(row["geometry_id"]) for row in data if "error" not in row]
        failures = [row for row in data if "error" in row]
    result = pose_ranking.rank(
        workspace=storage.read_workspace(workspace=workspace), identifiers=identifiers
    )
    result["rejected"] = cast(list[dict[str, object]], result["rejected"]) + failures
    return result
