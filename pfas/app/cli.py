"""Server-independent scientific catalog CLI. Structured output is JSON."""

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

import argcomplete

from pfas.app import completion
from pfas.app import containers as containers_cli
from pfas.app import scientific as scientific_cli
from pfas.core import candidates, geometries, legacy
from pfas.core import workspace as storage


def initialize(*, workspace: Path | None, empty: bool) -> dict[str, str | int]:
    return storage.initialize(
        workspace=storage.workspace_path(workspace=workspace), seed=not empty
    )


def import_candidates(
    *, workspace: Path | None, path: Path, revision: str | None
) -> dict[str, candidates.JSON]:
    return candidates.import_candidates(
        workspace=storage.workspace_path(workspace=workspace),
        path=path,
        revision=revision,
    )


def verify(*, workspace: Path | None) -> dict[str, str | int]:
    return storage.verify(workspace=storage.read_workspace(workspace=workspace))


def legacy_report(
    *, workspace: Path | None, database: Path
) -> dict[str, candidates.JSON]:
    # This source-only preflight deliberately does not open or modify the target.
    return legacy.report(database=database)


def object_file(path: Path) -> dict[str, candidates.JSON]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")  # noqa: TRY004 - malformed file content
    return value


def add_geometry(
    *,
    workspace: Path | None,
    xyz: Path,
    system: str,
    provenance: Path,
    candidate_id: str | None,
    molecule_id: int | None,
    parent: str | None,
    cell: Path | None,
    periodicity: str,
) -> dict[str, candidates.JSON]:
    return geometries.add(
        workspace=storage.workspace_path(workspace=workspace),
        xyz=xyz,
        system=system,
        provenance=object_file(provenance),
        candidate_id=candidate_id,
        molecule_id=molecule_id,
        parent=parent,
        cell=json.loads(cell.read_text()) if cell else None,
        periodicity=json.loads(periodicity),
    )


def show_geometry(
    *, workspace: Path | None, identifier: str
) -> dict[str, candidates.JSON]:
    return geometries.show(
        workspace=storage.read_workspace(workspace=workspace), identifier=identifier
    )


def export_geometry(*, workspace: Path | None, identifier: str) -> bytes:
    return geometries.export(
        workspace=storage.read_workspace(workspace=workspace), identifier=identifier
    )


def add_ensemble(
    *, workspace: Path | None, geometry_ids: list[str], provenance: Path
) -> dict[str, candidates.JSON]:
    return geometries.add_ensemble(
        workspace=storage.workspace_path(workspace=workspace),
        geometry_ids=geometry_ids,
        provenance=object_file(provenance),
    )


def show_ensemble(
    *, workspace: Path | None, identifier: str
) -> dict[str, candidates.JSON]:
    return geometries.ensemble(
        workspace=storage.read_workspace(workspace=workspace), identifier=identifier
    )


def geometry_parsers(groups: argparse._SubParsersAction) -> None:
    geometry = groups.add_parser("geometries").add_subparsers(required=True)
    add = geometry.add_parser("add")
    add.add_argument(
        "--candidate", dest="candidate_id"
    ).completer = completion.candidate_ids
    add.add_argument("--molecule", dest="molecule_id", type=int)
    add.add_argument("--xyz", type=Path, required=True)
    add.add_argument("--system", required=True)
    add.add_argument("--provenance", type=Path, required=True)
    add.add_argument("--parent").completer = completion.geometry_ids
    add.add_argument("--cell", type=Path, help="JSON lattice vectors in angstrom")
    add.add_argument("--periodicity", default="[false,false,false]")
    add.set_defaults(func=add_geometry)
    for name, func in (("show", show_geometry), ("export", export_geometry)):
        child = geometry.add_parser(name)
        child.add_argument("identifier").completer = completion.geometry_ids
        child.set_defaults(func=func)
    query = geometry.add_parser(
        "get", help="Latest prepared geometry; use --geometry-id for exact coordinates"
    )
    query.add_argument("candidate_id", nargs="?").completer = completion.candidate_ids
    query.add_argument("--geometry-id").completer = completion.geometry_ids
    query.add_argument("--method", default="rdkit", choices=("rdkit", "xtb"))
    query.set_defaults(func=scientific_cli.get_geometry)
    query = geometry.add_parser("list")
    query.add_argument("candidate_id").completer = completion.candidate_ids
    query.add_argument(
        "--verbose", action="store_true", help="Include complete provenance"
    )
    query.add_argument("--xyz", action="store_true", help="Include XYZ coordinates")
    query.set_defaults(func=scientific_cli.list_geometries)
    split = geometry.add_parser(
        "split", help="Extract ordered component geometries from a complex"
    )
    split.add_argument("identifier").completer = completion.geometry_ids
    scientific_cli.add_execution_options(split)
    split.set_defaults(func=scientific_cli.extract_fragments)
    ranking = geometry.add_parser(
        "rank", help="Rank validated optimized complexes by relative electronic energy"
    )
    ranking.add_argument("identifiers", nargs="*").completer = completion.geometry_ids
    ranking.set_defaults(func=scientific_cli.rank_poses)
    check = geometry.add_parser(
        "validate", help="Heuristic noncovalent pose validation"
    )
    check.add_argument("identifier").completer = completion.geometry_ids
    check.add_argument("--dissociation-cutoff", type=float, default=4.0)
    check.add_argument("--close-contact-scale", type=float, default=0.78)
    check.add_argument("--connectivity-scale", type=float, default=1.15)
    check.set_defaults(func=scientific_cli.validate_geometry)
    ensemble = groups.add_parser("ensembles").add_subparsers(required=True)
    add = ensemble.add_parser("add")
    add.add_argument("geometry_ids", nargs="+").completer = completion.geometry_ids
    add.add_argument("--provenance", type=Path, required=True)
    add.set_defaults(func=add_ensemble)
    show = ensemble.add_parser("show")
    show.add_argument("identifier")
    show.set_defaults(func=show_ensemble)


def list_candidates(*, workspace: Path | None) -> list[dict[str, candidates.JSON]]:
    return candidates.list_candidates(
        workspace=storage.read_workspace(workspace=workspace)
    )


def inspect_candidates(
    *,
    workspace: Path | None,
    candidate_ids: list[str],
    ids_from: str | None,
    section: str | None,
) -> list[dict[str, candidates.JSON]]:
    if candidate_ids and ids_from:
        raise ValueError("Use positional candidate IDs or --ids-from, not both")
    if ids_from:
        if ids_from == "-" and sys.stdin.isatty():
            raise ValueError("--ids-from - requires piped input")
        candidate_ids = (
            sys.stdin.read() if ids_from == "-" else Path(ids_from).read_text()
        ).split()
    if not candidate_ids:
        raise ValueError("Supply candidate IDs or --ids-from -")
    path = storage.read_workspace(workspace=workspace)
    result = []
    for identifier in candidate_ids:
        inventory = candidates.inventory(workspace=path, identifier=identifier)
        result.append(
            {
                "candidate_id": identifier,
                "data": inventory if section is None else inventory[section],
            }
        )
    return result


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pfas", description=__doc__)
    parser.add_argument(
        "--workspace", type=Path, help="Persistent workspace; overrides PFAS_WORKSPACE"
    )
    parser.add_argument(
        "--json", action="store_true", help="JSON is the default output format"
    )
    groups = parser.add_subparsers(required=True)
    containers_cli.add_parsers(groups)
    geometry_parsers(groups)
    scientific_cli.add_parsers(groups)
    scientific_cli.xtb_parser(groups)
    scientific_cli.combine_parser(groups)
    scientific_cli.orca_parser(groups)
    administration = groups.add_parser("catalog").add_subparsers(required=True)
    init = administration.add_parser(
        "init", help="Create a workspace with all 1,000 original candidates"
    )
    init.add_argument(
        "--empty", action="store_true", help="Initialize without seed data"
    )
    init.set_defaults(func=initialize)
    administration.add_parser("migrate").set_defaults(func=scientific_cli.migrate)
    source = administration.add_parser("import-candidates")
    source.add_argument("path", type=Path)
    source.add_argument("--revision")
    source.set_defaults(func=import_candidates)
    administration.add_parser("verify").set_defaults(func=verify)
    migration = administration.add_parser(
        "legacy-report", help="Read-only migration preflight; imports nothing"
    )
    migration.add_argument("database", type=Path)
    migration.set_defaults(func=legacy_report)
    queries = groups.add_parser("candidates", aliases=["molecules"]).add_subparsers(
        required=True
    )
    queries.add_parser("list").set_defaults(func=list_candidates)
    for name, function in (
        ("validate", scientific_cli.validate_molecule),
        ("protonate", scientific_cli.protonate_molecule),
    ):
        child = queries.add_parser(name)
        child.add_argument(
            "identifier", help="Candidate ID or molecule:ID"
        ).completer = completion.molecular_selectors  # ty: ignore[unresolved-attribute]
        child.add_argument("--ph", type=float, default=7.0)
        if name == "protonate":
            scientific_cli.add_execution_options(child)
        child.set_defaults(func=function)
    for name in (
        "show",
        "geometries",
        "calculations",
        "results",
        "artifacts",
        "history",
    ):
        query = queries.add_parser(name)
        query.add_argument(
            "candidate_ids", nargs="*"
        ).completer = completion.candidate_ids  # ty: ignore[unresolved-attribute]
        query.add_argument(
            "--ids-from",
            metavar="FILE",
            help="Whitespace-separated IDs; '-' reads stdin",
        )
        query.set_defaults(
            func=inspect_candidates,
            section=None
            if name == "show"
            else "attempts"
            if name == "history"
            else name,
        )
    return parser


def main_from_argv(*, argv: Sequence[str] | None = None) -> int:
    parser = get_parser()
    argcomplete.autocomplete(parser)
    options = vars(parser.parse_args(argv))
    func = options.pop("func")
    json_output = options.pop("json")
    try:
        if func in (containers_cli.status, containers_cli.build):
            options.pop("workspace")
            return func(json_output=json_output, **options)
        result = func(**options)
        if isinstance(result, bytes):
            sys.stdout.buffer.write(result)
        else:
            print(json.dumps(result, indent=2, allow_nan=False))
        return 1 if _failed(result) else 0
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"pfas: {error}", file=sys.stderr)
        return 1


def _failed(result: object) -> bool:
    if isinstance(result, list):
        return any(_failed(item) for item in result)
    return isinstance(result, dict) and bool(
        result.get("error") or result.get("failed")
    )
