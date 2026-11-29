"""Greedy evaluation of a trained agent on the original environment reward."""
import numpy as np


def evaluate(agent, env, n_episodes=100, layout_seeds=None):
    """Run the agent greedily and return the evaluation metrics.

    By default every episode replays the env's own fixed layout. Passing
    layout_seeds cycles through other layouts instead, which is how a
    generalisation test to unseen maps would be run.
    """
    returns, steps, outcomes = [], [], []
    for i in range(n_episodes):
        seed = None if layout_seeds is None else layout_seeds[i % len(layout_seeds)]
        s = env.reset(seed=seed)
        ret, n = 0.0, 0
        while True:
            s, r, terminated, truncated, _ = env.step(agent.act(s, greedy=True))
            ret += r
            n += 1
            if terminated or truncated:
                outcomes.append("goal" if r > 0 else ("lava" if terminated else "timeout"))
                returns.append(ret)
                steps.append(n)
                break

    outcomes = np.array(outcomes)
    return {
        "avg_return": float(np.mean(returns)),
        "success_rate": float(np.mean(outcomes == "goal") * 100),
        "lava_rate": float(np.mean(outcomes == "lava") * 100),
        "timeout_rate": float(np.mean(outcomes == "timeout") * 100),
        "avg_steps": float(np.mean(steps)),
    }
