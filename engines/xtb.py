"""Pure native GFN2-xTB command and thread requirements."""

EXECUTABLE = "xtb"
MODEL = "2"
PROTOCOL = "GFN2-xTB"
DEFAULT_CHARGE = 0
DEFAULT_MULTIPLICITY = 1
DEFAULT_CPUS = 1
SOLVATION_MODELS = ("gas", "alpb", "gbsa")
OPT_LEVELS = ("crude", "sloppy", "loose", "normal", "tight", "verytight", "extreme")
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
        solvation: str = "gas",
        solvent: str | None = None,
        opt_level: str | None = None,
    ) -> list[str]:
        """Use GFN2 and explicit operation, thread, charge and unpaired-spin flags."""
        positive_integer(name="cpus", value=cpus)
        positive_integer(name="multiplicity", value=multiplicity)
        if type(charge) is not int:
            raise ValueError("charge must be an integer")
        if not input_file.strip() or "\0" in input_file or input_file.startswith("-"):
            raise ValueError("input_file must be a nonempty path, not an option")
        solvent_argv = solvation_arguments(solvation=solvation, solvent=solvent)
        if opt_level is not None and (opt_level not in OPT_LEVELS or not optimize):
            raise ValueError("opt_level requires optimization and a supported accuracy")
        # Electron-count parity requires geometry and remains the caller's validation.
        return [
            EXECUTABLE,
            input_file,
            "--opt" if optimize else "--sp",
            *([opt_level] if optimize and opt_level is not None else []),
            *solvent_argv,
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


def solvation_arguments(*, solvation: str, solvent: str | None) -> list[str]:
    if solvation not in SOLVATION_MODELS:
        raise ValueError("solvation must be gas, alpb or gbsa")
    if solvation == "gas":
        if solvent is not None:
            raise ValueError("Gas phase excludes solvent")
        return []
    if not solvent or not solvent.replace("-", "").isalnum():
        raise ValueError("Implicit solvation requires a solvent name")
    return [f"--{solvation}", solvent]
