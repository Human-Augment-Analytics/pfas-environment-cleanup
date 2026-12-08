"""MPI launch modes for local processes and single-node allocations."""

from dashboard.core.backends.specs import CommandSpec


def isolated_openmpi(processes: int) -> list[str]:
    """Return the single-node Open MPI launcher prefix inside the image."""
    # The image contains Open MPI 4. One container runs on one allocated node;
    # isolated launching prevents MPI from trying to invoke host Slurm binaries.
    return (
        []
        if processes == 1
        else [
            "mpirun",
            "--mca",
            "plm",
            "isolated",
            "--mca",
            "ras",
            "^slurm",
            "--bind-to",
            "none",
            "-np",
            str(processes),
        ]
    )


def slurm_step(srun: str, ranks: int, program: CommandSpec) -> list[str]:
    """Launch one thread per native MPI rank inside the reserved allocation."""
    return [
        srun,
        f"--ntasks={ranks}",
        "--cpus-per-task=1",
        "--exact",
        "--cpu-bind=cores",
        "--",
        *program.argv(),
    ]
