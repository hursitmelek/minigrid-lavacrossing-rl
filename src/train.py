"""Training loop for the tabular Q-learning and SARSA agents."""
import pandas as pd

from src.agents.tabular import TabularAgent
from src.envs import LavaEnv


def train_tabular(method, layout_seed, agent_seed, episodes=1000, lava_penalty=1.0,
                  shaping=0.01, q_init=0.5, n_actions=3, representation="xy_dir",
                  env=None, on_step=None, **hp):
    """Train one agent on one fixed layout.

    Returns (agent, env, log). The log keeps the raw environment return per
    episode; the lava penalty and the shaping term only enter the TD update.

    env is built here unless one is passed in; the video recorder passes an env
    with render_mode="rgb_array" so it can grab a frame per step.
    on_step(episode, step, env) is optional and is used to record those frames.
    """
    if env is None:
        env = LavaEnv(layout_seed=layout_seed, n_actions=n_actions,
                      representation=representation)
    agent = TabularAgent(method, env.state_shape, env.n_actions, seed=agent_seed,
                         q_init=q_init, **hp)
    gamma = hp.get("gamma", 0.99)

    if shaping:
        env.reset()
        goal_x, goal_y = env.goal_pos()

        def potential(pos):
            # Manhattan distance to the goal, negated and scaled by shaping.
            return -shaping * (abs(pos[0] - goal_x) + abs(pos[1] - goal_y))

    rows = []
    for ep in range(episodes):
        s = env.reset()
        a = agent.act(s)
        pos = env.full_state()[:2]
        ret, n = 0.0, 0
        epsilon = agent.eps
        if on_step:
            on_step(ep, 0, env)

        while True:
            s2, r, terminated, truncated, _ = env.step(a)
            ret += r
            n += 1
            if on_step:
                on_step(ep, n, env)

            # Reward used for learning only: the env reward, minus a penalty
            # for ending in lava, plus the potential-based shaping term.
            if terminated and r == 0:
                r_train = r - lava_penalty
            else:
                r_train = r
            if shaping:
                pos2 = env.full_state()[:2]
                next_potential = 0.0 if terminated else gamma * potential(pos2)
                r_train += next_potential - potential(pos)
                pos = pos2

            a2 = agent.act(s2)
            agent.update(s, a, r_train, s2, terminated, a2)
            s, a = s2, a2

            if terminated or truncated:
                if r > 0:
                    outcome = "goal"
                elif terminated:
                    outcome = "lava"
                else:
                    outcome = "timeout"
                break

        rows.append((ep, ret, n, outcome, epsilon))
        agent.end_episode()

    log = pd.DataFrame(rows, columns=["episode", "return", "steps", "outcome", "epsilon"])
    return agent, env, log
