"""Plot CFR exploitability against iterations and algorithm wall-clock time.

Run from the project root:
    python -m visualization.plot_convergence
    python -m visualization.plot_convergence --csv results/data/vanilla_cfr_kuhn.csv
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot_convergence(csv_path: Path, output_dir: Path) -> None:
    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"CSV contains no data: {csv_path}")

    required = {"iteration", "exploitability", "algorithm_seconds"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

    iterations = [int(row["iteration"]) for row in rows]
    values = [float(row["exploitability"]) for row in rows]
    algorithm_times = [float(row["algorithm_seconds"]) for row in rows]

    output_dir.mkdir(parents=True, exist_ok=True)
    plots = [
        (iterations, "Iterations", "exploitability_vs_iterations.png"),
        (algorithm_times, "Algorithm wall-clock time (seconds)", "exploitability_vs_time.png"),
    ]

    for x, xlabel, filename in plots:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(x, values, linewidth=1.8, label="Vanilla CFR")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Exploitability")
        ax.set_title("Vanilla CFR — Kuhn Poker")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        destination = output_dir / filename
        fig.savefig(destination, dpi=200)
        plt.close(fig)
        print(f"Saved: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=Path, default=Path("results/data/vanilla_cfr_kuhn.csv"),
        help="Path to baseline CSV (relative to current working directory).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/plots"),
        help="Directory for generated PNG plots.",
    )
    args = parser.parse_args()
    plot_convergence(args.csv, args.output_dir)


if __name__ == "__main__":
    main()
