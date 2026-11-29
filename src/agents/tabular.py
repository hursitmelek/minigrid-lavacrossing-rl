"""Tabular Q-learning and SARSA sharing one epsilon-greedy policy."""
import numpy as np


class TabularAgent:
    """A Q-table updated off-policy (Q-learning) or on-policy (SARSA)."""

    def __init__(self, method, state_shape=(9, 9, 4), n_actions=3, alpha=0.3, gamma=0.99,
                 eps0=1.0, eps_min=0.05, decay=0.9, seed=0, q_init=0.5):
        assert method in ("qlearning", "sarsa")
        self.method = method
        self.n_actions = n_actions
        self.alpha, self.gamma = alpha, gamma
        self.eps, self.eps_min, self.decay = eps0, eps_min, decay
        self.rng = np.random.default_rng(seed)
        self.Q = np.full(tuple(state_shape) + (n_actions,), float(q_init))

    def act(self, state, greedy=False):
        """Pick an action. Ties between equally good actions are broken at random."""
        if not greedy and self.rng.random() < self.eps:
            return int(self.rng.integers(self.n_actions))
        q = self.Q[state]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def update(self, s, a, r, s2, terminated, a2=None):
        """One TD update.

        Only the goal and the lava count as terminal. A time-limit truncation
        still bootstraps, because the episode was cut short rather than ended.
        """
        if terminated:
            target = r
        elif self.method == "qlearning":
            target = r + self.gamma * self.Q[s2].max()
        else:
            target = r + self.gamma * self.Q[s2][a2]
        self.Q[s][a] += self.alpha * (target - self.Q[s][a])

    def end_episode(self):
        """Decay epsilon once per episode, never below eps_min."""
        self.eps = max(self.eps_min, self.eps * self.decay)
