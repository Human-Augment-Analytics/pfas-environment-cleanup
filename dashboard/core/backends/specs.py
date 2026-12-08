"""Immutable command data shared between preparation and execution."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CommandSpec:
    """An executable and its ordered arguments, before shell rendering."""

    executable: str
    arguments: tuple[str, ...] = ()

    def argv(self) -> tuple[str, ...]:
        """Return the exact argument vector passed to the process launcher."""
        return (self.executable, *self.arguments)


@dataclass(frozen=True)
class EnvironmentVariable:
    """An explicit environment setting supplied by the calculation."""

    name: str
    value: str


@dataclass(frozen=True)
class FileDependency:
    """A logical runtime data file to copy into the prepared directory."""

    key: str
    destination: str
    executable_settings: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class RunnableJob:
    """Resolved command, working directory and optional execution deadline."""

    command: CommandSpec
    directory: Path
    timeout: float | None = None
