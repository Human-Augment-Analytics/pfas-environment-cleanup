"""Wacławek et al. PFAS binding free energies from Figure 2 and Table 1."""

import csv
import importlib
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

SOURCE = "https://doi.org/10.1002/cplu.70228"
REFERENCE_CSV = Path(__file__).parents[3] / "data/benchmarks/waclawek.csv"
TEMPERATURE_K = 298.15
GAS_CONSTANT_KCAL_MOL_K = 8.31446261815324 / 4184
STANDARD_CONCENTRATION_M = 1.0
ENERGY_LABEL = "ΔG (kcal/mol)"
PUBLISHED_METRICS = (0.86, 0.95, 0.927)
PLOT_FILE = "waclawek-binding.png"


@dataclass(frozen=True)
class BindingEnergy:
    guest: str
    calculated: float
    reference: float
    reference_source: str
    uncertainty: tuple[float, float]


def nmr_energy(association_constant: float) -> float:
    return (
        -GAS_CONSTANT_KCAL_MOL_K
        * TEMPERATURE_K
        * math.log(association_constant * STANDARD_CONCENTRATION_M)
    )


def read_energy(row: dict[str, str]) -> BindingEnergy:
    guest, calculated = row["guest"], float(row["figure2_kcal_mol"])
    if row["itc_dg_kcal_mol"]:
        interval = float(row["itc_dg_ci95"])
        return BindingEnergy(
            guest,
            calculated,
            float(row["itc_dg_kcal_mol"]),
            "ITC",
            (interval, interval),
        )
    association_constant = float(row["nmr_ka_m_inv"])
    uncertainty = float(row["nmr_ka_uncertainty"])
    energy = nmr_energy(association_constant)
    bounds = (
        energy - nmr_energy(association_constant + uncertainty),
        nmr_energy(association_constant - uncertainty) - energy,
    )
    return BindingEnergy(guest, calculated, energy, "NMR", bounds)


def metrics(energies: list[BindingEnergy]) -> tuple[float, float, float]:
    residuals = [item.calculated - item.reference for item in energies]
    return (
        statistics.mean(map(abs, residuals)),
        math.sqrt(statistics.mean(residual**2 for residual in residuals)),
        statistics.correlation(
            [item.reference for item in energies],
            [item.calculated for item in energies],
        ),
    )


def plot(energies: list[BindingEnergy], output: Path) -> None:
    # Plotting is optional for dashboard deployments with only the web group.
    plt = importlib.import_module("matplotlib.pyplot")

    figure, (comparison, trend) = plt.subplots(
        1, 2, figsize=(11, 4.5), layout="constrained"
    )
    references = [item.reference for item in energies]
    calculated = [item.calculated for item in energies]
    limits = (min(references + calculated) - 0.3, max(references + calculated) + 0.3)
    comparison.plot(limits, limits, "--", color="0.6")
    comparison.set(
        xlabel=f"Experimental {ENERGY_LABEL}", ylabel=f"Calculated {ENERGY_LABEL}"
    )
    trend.plot([item.guest for item in energies], calculated, "s-", label="Calculated")
    trend.plot([item.guest for item in energies], references, ":", color="0.4")
    labeled_sources: set[str] = set()
    for item in energies:
        marker = "o" if item.reference_source == "ITC" else "D"
        lower, upper = item.uncertainty
        comparison.errorbar(
            item.reference, item.calculated, xerr=[[lower], [upper]], fmt=marker
        )
        comparison.annotate(
            item.guest,
            (item.reference, item.calculated),
            xytext=(5, 5),
            textcoords="offset points",
        )
        trend.errorbar(
            item.guest,
            item.reference,
            yerr=[[lower], [upper]],
            fmt=marker,
            color="0.3",
            label=item.reference_source
            if item.reference_source not in labeled_sources
            else None,
        )
        labeled_sources.add(item.reference_source)
    trend.set(xlabel="Guest", ylabel=ENERGY_LABEL)
    trend.legend()
    figure.suptitle("β-cyclodextrin–PFAS binding at 298.15 K · Wacławek et al.")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def read_references() -> list[BindingEnergy]:
    with REFERENCE_CSV.open(newline="") as source:
        return [read_energy(row) for row in csv.DictReader(source)]


def main(*, output: Path) -> None:
    energies = read_references()
    output.mkdir(parents=True, exist_ok=True)
    plot(energies, output / PLOT_FILE)
    print(f"Wacławek et al. | {SOURCE}")
    print("Guest  Calculated  Reference  Method (kcal/mol)")
    for item in energies:
        print(
            f"{item.guest}  {item.calculated:7.3f}  {item.reference:7.3f}  {item.reference_source}"
        )
    print("MAE and RMSE in kcal/mol, Pearson r dimensionless")
    for name, rounded, published in zip(
        ("MAE", "RMSE", "Pearson r"), metrics(energies), PUBLISHED_METRICS, strict=True
    ):
        print(f"{name:9}  rounded inputs {rounded:.3f}  published {published}")
