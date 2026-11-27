"""Full-tree CFR+ for two-player sequential OpenSpiel games."""

from collections import defaultdict
from time import perf_counter

import numpy as np
import pyspiel


class CFRPlus:
    def __init__(self, game):
        if game.num_players() != 2:
            raise ValueError("This implementation requires exactly two players.")
        if game.get_type().dynamics != pyspiel.GameType.Dynamics.SEQUENTIAL:
            raise ValueError("This implementation requires a sequential game.")
        if game.get_type().utility != pyspiel.GameType.Utility.ZERO_SUM:
                    raise ValueError("This implementation requires a zero-sum game.")
        self.game = game
        self.regret_sum = {}
        self.strategy_sum = {}
        self.actions_by_info = {}
        self.iterations = 0
        self.elapsed_seconds = 0.0

    def _strategy(self, key, actions):
        actions = tuple(actions)
        if key not in self.regret_sum:
            self.actions_by_info[key] = actions
            self.regret_sum[key] = np.zeros(len(actions), dtype=float)
            self.strategy_sum[key] = np.zeros(len(actions), dtype=float)
        elif self.actions_by_info[key] != actions:
            raise ValueError(f"Inconsistent actions for information set {key}")
        regrets = self.regret_sum[key]
        total = regrets.sum()
        return regrets / total if total > 0 else np.full(len(actions), 1.0 / len(actions))

    def _traverse(self, state, reach, chance_reach, updating_player, frozen, delta):
        if state.is_terminal():
            return state.returns()[updating_player]

        if state.is_chance_node():
            return sum(
                prob * self._traverse(state.child(action), reach, chance_reach * prob, updating_player, frozen, delta)
                for action, prob in state.chance_outcomes()
            )

        player = state.current_player()
        actions = state.legal_actions()
        key = (player, state.information_state_string(player))
        if key not in frozen:
            frozen[key] = self._strategy(key, actions).copy()
        strategy = frozen[key]

        action_values = np.zeros(len(actions), dtype=float)
        for idx, action in enumerate(actions):
            next_reach = reach.copy()
            next_reach[player] *= strategy[idx]
            action_values[idx] = self._traverse(
                state.child(action), next_reach, chance_reach, updating_player, frozen, delta
            )
        node_value = float(np.dot(strategy, action_values))

        if player == updating_player:
            opponent = 1 - player
            if delta[key] is None:
                delta[key] = np.zeros(len(actions), dtype=float)
            delta[key] += (
                chance_reach * reach[opponent] * (action_values - node_value)
            )
            # Apply linear weighting to strategy.
            weight = self.iterations + 1
            self.strategy_sum[key] += weight * chance_reach * reach[player] * strategy

        return node_value

    def run(self, iterations, log_every=0):
        """Run CFR iterations; return (iteration, elapsed_seconds) checkpoints."""
        checkpoints = []
        start = perf_counter()
        for _ in range(iterations):
            # Alternate player updates.
            for updating_player in (0, 1):
                frozen = {}
                delta = defaultdict(lambda: None)
                self._traverse(self.game.new_initial_state(), [1.0, 1.0], 1.0, updating_player, frozen, delta)
                for key, increment in delta.items():
                    # Clamp cumulative regret at 0.
                    self.regret_sum[key] = np.maximum(self.regret_sum[key] + increment, 0.0)
            self.iterations += 1
            if log_every and self.iterations % log_every == 0:
                checkpoints.append((self.iterations, self.elapsed_seconds + perf_counter() - start))
        self.elapsed_seconds += perf_counter() - start
        return checkpoints

    def average_strategy(self):
        """Return { (player, info_state): {action_id: probability} }."""
        result = {}
        for key, totals in self.strategy_sum.items():
            total = totals.sum()
            probabilities = totals / total if total > 0 else np.full(len(totals), 1.0 / len(totals))
            result[key] = dict(zip(self.actions_by_info[key], probabilities.tolist()))
        return result


if __name__ == "__main__":
    game = pyspiel.load_game("kuhn_poker")
    solver = CFRPlus(game)
    solver.run(10000)
    print(f"Iterations: {solver.iterations}")
    print(f"CFR_plus wall-clock seconds: {solver.elapsed_seconds:.4f}")
    for key, strategy in sorted(solver.average_strategy().items()):
        print(key, strategy)
