"""Quiet, read-only argcomplete callbacks; queries run only when completing values."""

import argparse
import sqlite3

from pfas.core import candidates, containers
from pfas.core import workspace as storage

MAX_COMPLETIONS = 200
GEOMETRY_IDS_QUERY = (
    "SELECT id FROM geometries WHERE substr(id,1,length(?))=? ORDER BY id LIMIT ?"
)
MOLECULE_SELECTORS_QUERY = "SELECT 'molecule:' || id AS id FROM molecules WHERE substr('molecule:' || id,1,length(?))=? ORDER BY id LIMIT ?"


def candidate_ids(
    prefix: str, parsed_args: argparse.Namespace, **kwargs: object
) -> list[str]:
    try:
        workspace = storage.read_workspace(workspace=parsed_args.workspace)
        return [
            str(row["id"])
            for row in candidates.list_candidates(workspace=workspace)
            if str(row["id"]).startswith(prefix)
        ][:MAX_COMPLETIONS]
    except (OSError, ValueError, sqlite3.Error):
        return []


def _catalog_ids(
    *, query: str, prefix: str, parsed_args: argparse.Namespace
) -> list[str]:
    try:
        workspace = storage.read_workspace(workspace=parsed_args.workspace)
        with storage.connect(workspace=workspace) as db:
            return [
                str(row["id"])
                for row in db.execute(query, (prefix, prefix, MAX_COMPLETIONS))
            ]
    except (OSError, ValueError, sqlite3.Error):
        return []


def geometry_ids(
    prefix: str, parsed_args: argparse.Namespace, **kwargs: object
) -> list[str]:
    return _catalog_ids(
        query=GEOMETRY_IDS_QUERY, prefix=prefix, parsed_args=parsed_args
    )


def molecular_selectors(
    prefix: str, parsed_args: argparse.Namespace, **kwargs: object
) -> list[str]:
    return candidate_ids(prefix, parsed_args) + _catalog_ids(
        query=MOLECULE_SELECTORS_QUERY, prefix=prefix, parsed_args=parsed_args
    )


def container_names(prefix: str, **kwargs: object) -> list[str]:
    try:
        return [
            item.engine
            for item in containers.discover(root=containers.repository_root())
            if item.engine.startswith(prefix)
        ]
    except (OSError, ValueError):
        return []
