"""Terminal adapters for embedding and inline geometry queries."""

import argparse
import json
import sys
from pathlib import Path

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
) -> dict[str, object]:
    from pfas.core import embedding, rdkit_geometry

    path = storage.workspace_path(workspace=workspace)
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
    parser.add_argument("value", nargs="?", help="cluster ID, SMILES, or status")
    parser.add_argument("--all", dest="all_candidates", action="store_true")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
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
) -> dict[str, object]:
    from pfas.core import optimization

    if not optimize or sys.stdin.isatty():
        raise ValueError("xtb --optimize requires molecular JSON on stdin")
    data = json.load(sys.stdin)
    if not isinstance(data, dict):
        raise ValueError("Expected a molecular JSON object")  # noqa: TRY004 - invalid wire data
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
    )


def xtb_parser(groups: argparse._SubParsersAction) -> None:
    parser = groups.add_parser(
        "xtb", help="Optimize piped molecular JSON using GFN2-xTB"
    )
    parser.add_argument("--optimize", action="store_true", required=True)
    parser.add_argument("--cpus", type=int, default=1)
    parser.add_argument("--executable", default="xtb")
    parser.add_argument("--runtime", choices=("native", "apptainer"), default="native")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--container-executable", default="apptainer")
    add_execution_options(parser)
    parser.add_argument("--timeout", type=int, default=scientific.DEFAULT_XTB_TIMEOUT)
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
) -> dict[str, object]:
    from pfas.core import complexes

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
    parser.add_argument("--host", required=True)
    parser.add_argument("--guest", required=True)
    parser.add_argument(
        "--gap", type=float, default=molecular_placement.MOLECULAR_STARTING_GAP
    )
    parser.add_argument("--charge", type=int)
    parser.add_argument("--multiplicity", type=int)
    add_execution_options(parser)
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
