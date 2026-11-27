"""Plot CFR exploitability against iterations and algorithm wall-clock time for multipal cfr algorithms.

Run from the project root:
    python -m visualization.plot_convergence
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import argparse

def load_data(path):
    """Load convergence data from a CSV file."""
    with open(path, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    return {
        "iteration": [int(row["iteration"]) for row in rows],
        "exploitability": [float(row["exploitability"]) for row in rows],
        "algorithm_seconds": [
            float(row["algorithm_seconds"]) for row in rows
        ],
    }


def plot_convergence(datasets, x_key, x_label, output, game_name):
    """Plot multiple algorithms on the same figure."""

    fig, ax = plt.subplots(figsize=(8, 5))

    for label, data in datasets.items():
        ax.plot(
            data[x_key],
            data["exploitability"],
            label=label,
            linewidth=1.8
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel("Exploitability")
    ax.set_title(f"{game_name.capitalize()} Poker Convergence")

    ax.set_xscale("linear")
    ax.set_yscale("log")

    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output, dpi=300)
    plt.close(fig)

    print(f"Saved: {output}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--game",
        choices=["kuhn", "leduc"],
        default="kuhn"
    )

    args = parser.parse_args()
    game_name = args.game

    files = {
        "Vanilla CFR":
            f"results/data/vanilla_cfr_{game_name}.csv",

        "CFR+":
            f"results/data/cfr_plus_{game_name}.csv",
    }

    datasets = {
        label: load_data(path)
        for label, path in files.items()
    }

    plot_convergence(
        datasets,
        x_key="iteration",
        x_label="Iterations",
        output=f"results/plots/{game_name}_iterations.png",
        game_name=game_name
    )

    plot_convergence(
        datasets,
        x_key="algorithm_seconds",
        x_label="Algorithm Time (seconds)",
        output=f"results/plots/{game_name}_time.png",
        game_name=game_name
    )