"""Resumable geometry preparation: independent process workers, one SQLite writer."""

import json
import sqlite3
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import cast

from pfas.core import coordinates, rdkit_geometry, scientific
from pfas.core import workspace as storage

Progress = Callable[[dict[str, object]], None]
type PendingEmbedding = tuple[sqlite3.Row, dict[str, object]]


def _persist(
    *,
    workspace: Path,
    molecule_id: int,
    arguments: dict[str, object],
    result: rdkit_geometry.EmbeddingResult,
) -> dict[str, object]:
    if "error" in result:
        return {"error": result["error"]}
    data = result["data"]
    arguments = arguments | {"request": arguments.copy()} | result.get("provenance", {})
    charge, spin = (
        cast(int | None, arguments["charge"]),
        cast(int | None, arguments["multiplicity"]),
    )
    # Retain a valid embedding even if the requested spin override is invalid.
    try:
        if charge is not None and spin is not None:
            coordinates.validate_spin(
                coordinates.ensemble(data["xyz"])[0], charge, spin
            )
    except ValueError as error:
        arguments = arguments | {
            "charge": data["charge"],
            "multiplicity": data["multiplicity"],
            "override_error": str(error),
        }
        result_record = _save_geometry(
            workspace=workspace, molecule_id=molecule_id, arguments=arguments, data=data
        )
        return result_record | {"error": str(error)}
    return _save_geometry(
        workspace=workspace, molecule_id=molecule_id, arguments=arguments, data=data
    )


def _save_geometry(
    *,
    workspace: Path,
    molecule_id: int,
    arguments: dict[str, object],
    data: scientific.MolecularData,
) -> dict[str, object]:
    with storage.connect(workspace=workspace, write=True) as db:
        db.execute(
            "UPDATE molecules SET charge=?,multiplicity=? WHERE id=?",
            (data["charge"], data["multiplicity"], molecule_id),
        )
        parameters = arguments | {"input_hash": scientific.computation_hash(arguments)}
        identifier = scientific.insert_geometry(
            db=db,
            molecule_id=molecule_id,
            xyz=data["xyz"],
            created_by=str(arguments["program"]),
            program_version=str(arguments["version"]),
            parameters=parameters,
        )
        return scientific.geometry_record(db=db, geometry_id=identifier)


def _cached_geometry(
    *, db: sqlite3.Connection, arguments: dict[str, object]
) -> sqlite3.Row | None:
    # Source edits to retry/reporting logic do not change the original protocol.
    expected = {
        key: value for key, value in arguments.items() if key != "implementation"
    }
    rows = db.execute(
        """SELECT g.* FROM geometries g JOIN molecules m ON m.id=g.molecule_id
        WHERE m.smiles=? AND g.secondary_molecule_id IS NULL
        AND g.created_by IN ('rdkit','openbabel') ORDER BY g.rowid DESC""",
        (arguments["smiles"],),
    )
    for row in rows:
        stored = json.loads(row["parameters_json"])
        if "override_error" in stored:
            continue
        request = stored.get("request", stored)
        comparable = {
            key: value
            for key, value in request.items()
            if key not in ("implementation", "input_hash")
        }
        if comparable == expected:
            return row
    return None


def generate(
    *,
    workspace: Path,
    value: str,
    seed: int = rdkit_geometry.DEFAULT_SEED,
    force: bool = False,
    charge: int | None = None,
    multiplicity: int | None = None,
) -> dict[str, object]:
    validate_settings(seed=seed, workers=1, multiplicity=multiplicity)
    if charge is not None and type(charge) is not int:
        raise ValueError("charge must be an integer")
    scientific.require_current(workspace=workspace)
    if not value.isdecimal():
        try:
            rdkit_geometry.electronic_state(smiles=value)
        except ValueError as error:
            return {"error": str(error)}
    with storage.connect(workspace=workspace, write=True) as db:
        molecule_id, smiles, candidate_id = scientific.resolve(db=db, value=value)
        arguments = rdkit_geometry.effective_arguments(
            smiles=smiles,
            seed=seed,
            charge=charge,
            multiplicity=multiplicity,
            implementation=scientific.implementation_identity(),
        )
        cached = None if force else _cached_geometry(db=db, arguments=arguments)
        if cached:
            result = scientific.geometry_record(db=db, geometry_id=cached["id"])
            return result | ({"candidate_id": candidate_id} if candidate_id else {})
    result = _persist(
        workspace=workspace,
        molecule_id=molecule_id,
        arguments=arguments,
        result=rdkit_geometry.embed_worker(smiles, seed),
    )
    return result | ({"candidate_id": candidate_id} if candidate_id else {})


def validate_settings(
    *, seed: int, workers: int, multiplicity: int | None = None
) -> None:
    if type(seed) is not int or not 0 <= seed <= rdkit_geometry.MAX_SEED:
        raise ValueError("seed must be a nonnegative signed 32-bit integer")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be positive")
    if multiplicity is not None and (type(multiplicity) is not int or multiplicity < 1):
        raise ValueError("multiplicity must be positive")


def _subjects(
    *, db: sqlite3.Connection, candidate_ids: Sequence[str] | None
) -> tuple[int, list[sqlite3.Row]]:
    rows = db.execute(
        "SELECT c.id,m.id AS molecule_id,m.smiles FROM candidates c JOIN molecules m ON m.id=c.molecule_id ORDER BY c.rowid"
    ).fetchall()
    if candidate_ids is not None:
        requested = set(candidate_ids)
        rows = [row for row in rows if row["id"] in requested]
        if {row["id"] for row in rows} != requested:
            raise ValueError("Unknown candidate in batch selection")
    return len(rows), list({row["smiles"]: row for row in rows}.values())


def generate_batch(
    *,
    workspace: Path,
    workers: int = 1,
    seed: int = rdkit_geometry.DEFAULT_SEED,
    force: bool = False,
    candidate_ids: Sequence[str] | None = None,
    progress: Progress | None = None,
) -> dict[str, object]:
    validate_settings(seed=seed, workers=workers)
    scientific.require_current(workspace=workspace)
    started = time.monotonic()
    with storage.connect(workspace=workspace) as db:
        count, subjects = _subjects(db=db, candidate_ids=candidate_ids)
    summary: dict[str, object] = {
        "total_candidates": count,
        "unique_molecules": len(subjects),
        "completed": 0,
        "cache_hits": 0,
        "successful_geometries": 0,
        "unresolved_states": 0,
        "failed": 0,
        "unresolved_molecules": [],
        "failures": [],
    }
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = _submit_embeddings(
            pool=pool,
            workspace=workspace,
            subjects=subjects,
            seed=seed,
            force=force,
            summary=summary,
        )
        _report(summary, started, progress)
        for future in as_completed(pending):
            row, arguments = pending[future]
            result = _complete_embedding(
                workspace=workspace, future=future, row=row, arguments=arguments
            )
            _increment(summary, "completed")
            _count_outcome(
                summary,
                result | {"molecule_id": row["molecule_id"], "smiles": row["smiles"]},
            )
            _report(summary, started, progress)
    _report(summary, started, progress)
    return summary


def _submit_embeddings(
    *,
    pool: ProcessPoolExecutor,
    workspace: Path,
    subjects: list[sqlite3.Row],
    seed: int,
    force: bool,
    summary: dict[str, object],
) -> dict[Future[rdkit_geometry.EmbeddingResult], PendingEmbedding]:
    implementation = scientific.implementation_identity()
    pending: dict[Future[rdkit_geometry.EmbeddingResult], PendingEmbedding] = {}
    for row in subjects:
        arguments = rdkit_geometry.effective_arguments(
            smiles=row["smiles"],
            seed=seed,
            charge=None,
            multiplicity=None,
            implementation=implementation,
        )
        with storage.connect(workspace=workspace) as db:
            cached = None if force else _cached_geometry(db=db, arguments=arguments)
            if cached:
                _increment(summary, "cache_hits")
                _count_outcome(
                    summary, scientific.geometry_record(db=db, geometry_id=cached["id"])
                )
                continue
        pending[pool.submit(rdkit_geometry.embed_worker, row["smiles"], seed)] = (
            row,
            arguments,
        )
    return pending


def _complete_embedding(
    *,
    workspace: Path,
    future: Future[rdkit_geometry.EmbeddingResult],
    row: sqlite3.Row,
    arguments: dict[str, object],
) -> dict[str, object]:
    try:
        outcome = future.result()
    except Exception as error:  # noqa: BLE001 - worker boundary preserves structured failures
        outcome: rdkit_geometry.EmbeddingResult = {"error": str(error)}
    return _persist(
        workspace=workspace,
        molecule_id=row["molecule_id"],
        arguments=arguments,
        result=outcome,
    )


def _increment(summary: dict[str, object], key: str) -> None:
    summary[key] = cast(int, summary[key]) + 1


def _count_outcome(summary: dict[str, object], result: dict[str, object]) -> None:
    if "error" in result:
        _increment(summary, "failed")
        cast(list[dict[str, object]], summary["failures"]).append(result)
    else:
        _increment(summary, "successful_geometries")
        if result["multiplicity"] is None:
            _increment(summary, "unresolved_states")
            cast(list[dict[str, object]], summary["unresolved_molecules"]).append(
                {key: result[key] for key in ("molecule_id", "geometry_id", "smiles")}
            )


def _report(
    summary: dict[str, object], started: float, progress: Progress | None
) -> None:
    summary["elapsed_seconds"] = round(time.monotonic() - started, 3)
    if progress:
        progress(dict(summary))


def status(*, workspace: Path) -> dict[str, int]:
    scientific.require_current(workspace=workspace)
    with storage.connect(workspace=workspace) as db:
        total = db.execute("SELECT count(*) FROM candidates").fetchone()[0]
        generated = db.execute("""SELECT count(*) FROM candidates c WHERE EXISTS
            (SELECT 1 FROM geometries g WHERE g.molecule_id=c.molecule_id AND g.created_by IN ('rdkit','openbabel')
             AND g.secondary_molecule_id IS NULL)""").fetchone()[0]
        resolved = db.execute("""SELECT count(*) FROM candidates c WHERE EXISTS
            (SELECT 1 FROM geometries g WHERE g.molecule_id=c.molecule_id AND g.created_by IN ('rdkit','openbabel')
             AND g.secondary_molecule_id IS NULL AND json_extract(g.parameters_json,'$.charge') IS NOT NULL
             AND json_extract(g.parameters_json,'$.multiplicity') IS NOT NULL)""").fetchone()[
            0
        ]
    return {
        "candidates": total,
        "with_initial_geometry": generated,
        "with_resolved_state": resolved,
        "incomplete_geometries": total - generated,
        "unresolved_or_missing_state": total - resolved,
    }
