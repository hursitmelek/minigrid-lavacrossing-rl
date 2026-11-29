"""Random agent: the no-learning baseline."""
import numpy as np


class RandomAgent:
    """Picks a uniformly random action and ignores the state."""

    def __init__(self, n_actions=3, seed=None):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, state, greedy=False):
        return int(self.rng.integers(self.n_actions))
