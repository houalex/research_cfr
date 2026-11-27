"""Run Vanilla CFR on Kuhn Poker and record its convergence."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

from algorithms.vanilla_cfr import VanillaCFR
from evaluation.exploitability import evaluate_exploitability
from games.kuhn import load_kuhn
from games.leduc import load_leduc


def run_vanilla_cfr(iterations=10000, eval_every=100, output=None, game_name="kuhn"):
    """Train in batches, evaluate the average policy, and write a CSV."""
    if iterations <= 0 or eval_every <= 0:
        raise ValueError("iterations and eval_every must be positive.")

    game_loaders = {
        "kuhn": load_kuhn,
        "leduc": load_leduc,
    }
    game = game_loaders[game_name]()
    solver = VanillaCFR(game)
    rows = []
    total_evaluation_seconds = 0.0

    while solver.iterations < iterations:
        batch = min(eval_every, iterations - solver.iterations)
        solver.run(batch)

        evaluation_start = perf_counter()
        value = evaluate_exploitability(game, solver.average_strategy())
        total_evaluation_seconds += perf_counter() - evaluation_start

        row = {
            "iteration": solver.iterations,
            "exploitability": value,
            "algorithm_seconds": solver.elapsed_seconds,
            "evaluation_seconds": total_evaluation_seconds,
        }
        rows.append(row)
        print(
            f"iteration={row['iteration']:>6}  "
            f"exploitability={value:.8f}  "
            f"algorithm_seconds={solver.elapsed_seconds:.4f}"
        )

    if output is None:
        output = Path(f"results/data/vanilla_cfr_{game_name}.csv")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {output}")
    print(f"CFR time: {solver.elapsed_seconds:.4f} s")
    print(f"Evaluation time: {total_evaluation_seconds:.4f} s")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--game", choices=["kuhn", "leduc"], default="kuhn")
    args = parser.parse_args()
    run_vanilla_cfr(args.iterations, args.eval_every, args.output, args.game)
