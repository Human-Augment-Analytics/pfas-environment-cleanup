"""Resolve an existing Apptainer image and bind a prepared calculation directory."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from dashboard.core.backends.specs import CommandSpec, EnvironmentVariable
from engine_cli import core as commands

LAUNCHER = "apptainer"
WORK_DIRECTORY = "/work"
IMAGE_GUARD = """
set -eu
image=$1 expected=$2
shift 2
digest=$(sha256sum < "$image")
if [[ ${digest%% *} != "$expected" ]]; then
    echo "Calculation container image changed: $image" >&2
    exit 1
fi
exec "$@"
"""


@dataclass(frozen=True)
class Image:
    """An existing image identity and host launcher for a prepared calculation."""

    path: Path
    digest: str
    launcher: Path

    @classmethod
    def identify(cls, path: Path, launcher: Path) -> "Image":
        """Capture the image contents without provisioning or executing it."""
        with path.open("rb") as image:
            return cls(path, hashlib.file_digest(image, "sha256").hexdigest(), launcher)

    def resolve(
        self, command: CommandSpec, environment: tuple[EnvironmentVariable, ...]
    ) -> CommandSpec:
        """Bind the invocation directory and verify the archived digest at launch."""
        argv = commands.apptainer_command(
            argv=command.argv(),
            image=str(self.path),
            workdir=".",
            env={item.name: item.value for item in environment},
            executable=str(self.launcher),
            cleanenv=True,
        )
        return CommandSpec(
            "bash",
            ("-c", IMAGE_GUARD, LAUNCHER, str(self.path), self.digest, *argv),
        )
