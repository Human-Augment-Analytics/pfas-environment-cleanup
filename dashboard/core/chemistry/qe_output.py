"""Parse Quantum ESPRESSO convergence evidence from native text logs."""

import re

from dashboard.core import models


def last_energy(text: str) -> float | None:
    energies = re.findall(r"!\s+total energy\s*=\s*([-+\d.EeDd]+)\s+Ry", text)
    return float(energies[-1].replace("D", "E").replace("d", "e")) if energies else None


def evidence(text: str, calculation: str = "scf") -> models.Evidence:
    completed = "JOB DONE." in text
    scf = "convergence has been achieved" in text
    relax = (
        "End of BFGS Geometry Optimization" in text or "bfgs converged" in text.lower()
    )
    failed = "convergence NOT achieved" in text or "Error in routine" in text
    # Return raw markers alongside confirmation so the UI can explain failures.
    confirmed = (
        completed
        and scf
        and not failed
        and (calculation not in ("relax", "vc-relax") or relax)
    )
    return {
        "job_done": completed,
        "scf_converged": scf,
        "relaxation_completed": relax,
        "confirmed": confirmed,
        "energy_ry": last_energy(text),
        "provisional": not confirmed,
    }
