"""Resolve an existing Apptainer image and bind a prepared calculation directory."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from dashboard.core.backends.specs import CommandSpec, EnvironmentVariable

LAUNCHER = "apptainer"
WORK_DIRECTORY = "/work"
IMAGE_GUARD = """
set -eu
image=$1 expected=$2 launcher=$3
shift 3
digest=$(sha256sum < "$image")
if [[ ${digest%% *} != "$expected" ]]; then
    echo "Calculation container image changed: $image" >&2
    exit 1
fi
exec "$launcher" exec --cleanenv --bind "$PWD:/work" --pwd /work "$@"
""".strip()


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
        env_args = tuple(
            part
            for item in environment
            for part in ("--env", f"{item.name}={item.value}")
        )
        return CommandSpec(
            "bash",
            (
                "-c",
                IMAGE_GUARD,
                LAUNCHER,
                str(self.path),
                self.digest,
                str(self.launcher),
                *env_args,
                str(self.path),
                *command.argv(),
            ),
        )
