
"""Load Kuhn Poker from OpenSpiel."""

import pyspiel


def load_kuhn():
    """Return a two-player Kuhn Poker game."""
    return pyspiel.load_game("kuhn_poker")


if __name__ == "__main__":
    game = load_kuhn()
    state = game.new_initial_state()

    print("Game:", game.get_type().short_name)
    print("Players:", game.num_players())
    print("Initial state:", state)
    print("Chance outcomes:", state.chance_outcomes())
