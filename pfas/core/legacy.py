"""Read-only preflight for the operational database; never rewrites live jobs."""

import sqlite3
from pathlib import Path

from pfas.core import candidates

LEGACY_TABLES = (
    "tasks",
    "artifacts",
    "batches",
    "settings",
    "workflows",
    "workflow_submissions",
    "measurements",
    "workflow_groups",
)


def report(*, database: Path) -> dict[str, candidates.JSON]:
    """Report recoverable boundaries, without treating task JSON as validated science."""
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if not {"tasks", "artifacts"}.issubset(tables):
            raise ValueError("Not a recognized dashboard operational database")
        counts: dict[str, candidates.JSON] = {
            name: db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
            for name in LEGACY_TABLES
            if name in tables
        }
        states: dict[str, candidates.JSON] = {
            str(state): count
            for state, count in db.execute(
                "SELECT json_extract(data, '$.status'), count(*) FROM tasks GROUP BY 1"
            )
        }
        return {
            "database": str(database.resolve()),
            "dry_run": True,
            "imported": 0,
            "tables": counts,
            "task_states": states,
            "integrity": db.execute("PRAGMA integrity_check").fetchone()[0],
            "limitations": [
                "No scientific records imported or assigned invented identities.",
                "Artifact paths have not been resolved, copied or verified.",
                "Task JSON and workflow links need explicit classification before import.",
                "Pending/running scripts and original records are untouched.",
            ],
        }
