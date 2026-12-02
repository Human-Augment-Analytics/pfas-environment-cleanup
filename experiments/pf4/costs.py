"""Plot measured resource costs and interaction energies from accepted triplets."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
LEGS = ("complex", "host", "guest")
HARTREE_TO_KCAL_MOL = 627.509474
SECONDS_PER_HOUR = 3600
KIB_PER_MIB = 1024


def metric(rows: dict[str, dict[str, str]], key: str) -> list[float]:
    return [float(rows[leg][key]) for leg in LEGS]


def main() -> None:
    accepted: dict[str, dict[str, dict[str, str]]] = {}
    with (HERE / "measurements.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            if row["status"] == "accepted" and row["leg"] in LEGS:
                accepted.setdefault(row["method"], {})[row["leg"]] = row
    # Max RSS is the largest observed value across the sequential legs.
    figure, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    labels = (
        "Frozen interaction (kcal/mol)",
        "Sum of leg wall times (s)",
        "Consumed CPU-hours",
        "Maximum reported RSS (MiB)",
    )
    for name, rows in accepted.items():
        if set(rows) != set(LEGS):
            continue
        complex_energy, host_energy, guest_energy = metric(rows, "energy_eh")
        metrics = (
            (complex_energy - host_energy - guest_energy) * HARTREE_TO_KCAL_MOL,
            sum(metric(rows, "wall_s")),
            sum(metric(rows, "cpu_s")) / SECONDS_PER_HOUR,
            max(metric(rows, "peak_rss_kib")) / KIB_PER_MIB,
        )
        for index, (axis, label, value) in enumerate(zip(axes.flat, labels, metrics)):
            axis.scatter(value, name, s=45)
            if index > 0:
                axis.set_xscale("log")
            axis.set_xlabel(label)
            axis.grid(axis="x", alpha=0.25)
        print(name, metrics)
    figure.savefig(HERE / "figures" / "method-comparison.png", dpi=160)


if __name__ == "__main__":
    main()
