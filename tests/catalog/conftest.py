"""Scientific tests use a stable clean checkout unless testing Git itself."""

import pytest

from pfas.core import scientific


@pytest.fixture(autouse=True)
def clean_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        scientific.metadata,
        "repository_state",
        lambda **kwargs: {"revision": "a" * 40, "dirty": False},
    )
