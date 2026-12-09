"""Explicit SQLite transactions and immutable content-addressed scientific files."""

import hashlib
import os
import shutil
import sqlite3
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

WORKSPACE_ENV = "PFAS_WORKSPACE"
DATABASE_FILE = "catalog.sqlite"
ARTIFACT_DIRECTORY = "artifacts"
SCHEMA_VERSION = 2
INLINE_SCHEMA_VERSION = 5
BUSY_TIMEOUT_SECONDS = 30
BUSY_TIMEOUT_MS = BUSY_TIMEOUT_SECONDS * 1000

COPY_BLOCK_BYTES = 1024 * 1024


def seed_workspace() -> Path:
    return Path(__file__).parents[1] / "data"


def workspace_path(*, workspace: Path | None = None) -> Path:
    if workspace is not None:
        return workspace.expanduser().resolve()
    configured = os.getenv(WORKSPACE_ENV)
    return (
        Path(configured).expanduser().resolve()
        if configured
        else Path.home() / ".local/share/pfas"
    )


def read_workspace(*, workspace: Path | None = None) -> Path:
    """Only an unconfigured installation can fall back to the shipped read-only seed."""
    path = workspace_path(workspace=workspace)
    if (
        workspace is None
        and not os.getenv(WORKSPACE_ENV)
        and not (path / DATABASE_FILE).exists()
    ):
        return seed_workspace()
    return path


def initialize(*, workspace: Path, seed: bool = True) -> dict[str, str | int]:
    """Create exclusively; initialization never replaces an existing database."""
    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    path = workspace / DATABASE_FILE
    with path.open("xb"):
        pass
    try:
        if seed:
            _copy_seed(workspace=workspace)
        else:
            with sqlite3.connect(path) as db:
                schema = Path(__file__).with_name("schema.sql").read_text()
                db.executescript(
                    "PRAGMA foreign_keys=ON; BEGIN IMMEDIATE;\n" + schema + "\nCOMMIT;"
                )
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return {"database": str(path), "schema_version": SCHEMA_VERSION}


def _copy_seed(*, workspace: Path) -> None:
    verify(workspace=seed_workspace())
    with connect(workspace=seed_workspace()) as source:
        # SQLite backup copies a consistent database; artifacts are immutable.
        with sqlite3.connect(workspace / DATABASE_FILE) as destination:
            source.backup(destination)
        for (sha,) in source.execute("SELECT sha256 FROM artifacts"):
            path = artifact_path(workspace=seed_workspace(), sha=sha)
            target = artifact_path(workspace=workspace, sha=sha)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if hash_file(path=target) != sha:
                    raise ValueError(f"Corrupt existing seed artifact: {sha}")
            else:
                shutil.copyfile(path, target)
                target.chmod(0o444)


@contextmanager
def connect(*, workspace: Path, write: bool = False) -> Generator[sqlite3.Connection]:
    path = (workspace / DATABASE_FILE).resolve()
    mode = "rw" if write else "ro"
    db = sqlite3.connect(
        path.as_uri() + f"?mode={mode}", uri=True, timeout=BUSY_TIMEOUT_SECONDS
    )
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        if write:
            db.execute("PRAGMA journal_mode=WAL")
        if db.execute("PRAGMA user_version").fetchone()[0] not in (
            SCHEMA_VERSION,
            4,
            INLINE_SCHEMA_VERSION,
        ):
            raise ValueError("Unsupported scientific catalog schema version")
        with db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
    finally:
        db.close()


def hash_file(*, path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifact_path(*, workspace: Path, sha: str) -> Path:
    if len(sha) != 64 or any(character not in "0123456789abcdef" for character in sha):
        raise ValueError("Invalid artifact SHA-256")
    return workspace / ARTIFACT_DIRECTORY / sha[:2] / sha


def put_artifact(*, db: sqlite3.Connection, workspace: Path, source: Path) -> str:
    """Stream once; rollback may leave harmless unreferenced immutable blobs."""
    root = workspace / ARTIFACT_DIRECTORY
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as output:
        temporary = Path(output.name)
        try:
            digest = hashlib.sha256()
            with source.open("rb") as incoming:
                for block in iter(lambda: incoming.read(COPY_BLOCK_BYTES), b""):
                    digest.update(block)
                    output.write(block)
            output.flush()
            sha = digest.hexdigest()
            _publish_artifact(db=db, workspace=workspace, temporary=temporary, sha=sha)
            return sha
        finally:
            temporary.unlink(missing_ok=True)


def _publish_artifact(
    *, db: sqlite3.Connection, workspace: Path, temporary: Path, sha: str
) -> None:
    target = artifact_path(workspace=workspace, sha=sha)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if hash_file(path=target) != sha:
            raise ValueError(f"Corrupt existing artifact: {sha}")
    else:
        # A hard link publishes atomically without replacing any existing bytes.
        os.link(temporary, target)
        target.chmod(0o444)
    db.execute(
        "INSERT OR IGNORE INTO artifacts VALUES (?, ?, ?)",
        (sha, str(target.relative_to(workspace)), temporary.stat().st_size),
    )


def verify(*, workspace: Path) -> dict[str, str | int]:
    with connect(workspace=workspace) as db:
        if (
            db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            or db.execute("PRAGMA foreign_key_check").fetchall()
        ):
            raise ValueError("Catalog database integrity failure")
        if db.execute("PRAGMA user_version").fetchone()[0] == INLINE_SCHEMA_VERSION:
            for geometry in db.execute(
                "SELECT xyz,xyz_hash FROM geometries WHERE xyz IS NOT NULL"
            ):
                if hashlib.sha256(geometry[0].encode()).hexdigest() != geometry[1]:
                    raise ValueError("Inline geometry integrity failure")
        records = db.execute("SELECT * FROM artifacts").fetchall()
        for record in records:
            path = artifact_path(workspace=workspace, sha=record["sha256"])
            if (
                str(path.relative_to(workspace)) != record["relative_path"]
                or path.stat().st_size != record["size_bytes"]
                or hash_file(path=path) != record["sha256"]
            ):
                raise ValueError(f"Artifact integrity failure: {record['sha256']}")
    return {"integrity": "ok", "artifacts_verified": len(records)}
