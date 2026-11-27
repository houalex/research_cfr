"""Load Leduc Poker from OpenSpiel."""

import pyspiel


def load_leduc():
    return pyspiel.load_game("leduc_poker")

if __name__ == "__main__":
    game = load_leduc()
    state = game.new_initial_state()
    
    print("Game:", game.get_type().short_name)
    print("Players:", game.num_players())
    print("Initial state:", state)
    print("Chance outcomes:", state.chance_outcomes())