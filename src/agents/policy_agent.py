"""Agent that follows a fixed state to action table, used for the planners."""
import numpy as np


class PolicyAgent:
    """Plays a precomputed policy; acts randomly on states it never planned for."""

    def __init__(self, policy, n_actions=3, seed=0):
        self.policy = policy
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, state, greedy=True):
        if state in self.policy:
            return self.policy[state]
        return int(self.rng.integers(self.n_actions))
