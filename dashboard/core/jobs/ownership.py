"""A process-lifetime queue lease, distinct from short database mutation locks."""

import fcntl
from pathlib import Path
from typing import TextIO

OWNER_FILE = "backend.owner.lock"


def acquire(*, directory: Path) -> TextIO:
    """Claim ownership before recovery can modify persisted running records."""
    directory.mkdir(parents=True, exist_ok=True)
    descriptor = (directory / OWNER_FILE).open("a+")
    try:
        fcntl.flock(descriptor.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        descriptor.close()
        raise ValueError(
            "A backend already owns this artifact directory; use its HTTP API"
        ) from error
    return descriptor
