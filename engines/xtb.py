"""Pure native GFN2-xTB command and thread requirements."""

EXECUTABLE = "xtb"
MODEL = "2"
PROTOCOL = "GFN2-xTB"
DEFAULT_CHARGE = 0
DEFAULT_MULTIPLICITY = 1
DEFAULT_CPUS = 1
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def positive_integer(*, name: str, value: int) -> None:
    """Reject invalid resource and spin counts, including booleans."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class XTBAdapter:
    """Construct native commands without reading geometry or resolving software."""

    @staticmethod
    def get_command(
        *,
        input_file: str,
        charge: int = DEFAULT_CHARGE,
        multiplicity: int = DEFAULT_MULTIPLICITY,
        cpus: int = DEFAULT_CPUS,
        optimize: bool = False,
    ) -> list[str]:
        """Use GFN2 and explicit operation, thread, charge and unpaired-spin flags."""
        positive_integer(name="cpus", value=cpus)
        positive_integer(name="multiplicity", value=multiplicity)
        if type(charge) is not int:
            raise ValueError("charge must be an integer")
        if not input_file.strip() or "\0" in input_file or input_file.startswith("-"):
            raise ValueError("input_file must be a nonempty path, not an option")
        # Electron-count parity requires geometry and remains the caller's validation.
        return [
            EXECUTABLE,
            input_file,
            "--opt" if optimize else "--sp",
            "--gfn",
            MODEL,
            "--parallel",
            str(cpus),
            "--chrg",
            str(charge),
            "--uhf",
            str(multiplicity - 1),
        ]

    @staticmethod
    def get_environment(*, cpus: int) -> dict[str, str]:
        """Cap all thread pools used by the existing xTB execution path."""
        positive_integer(name="cpus", value=cpus)
        return {name: str(cpus) for name in THREAD_ENV_VARS}
