"""Breadth-first search on the known model: the shortest-path reference."""
from collections import deque


def bfs(env):
    """Shortest action sequence from the current state to the goal.

    Searches the (x, y, direction) graph using the known model, never
    expanding a lava state. Returns None if the goal is unreachable.
    """
    start = env.state()
    parent = {start: None}
    queue = deque([start])
    while queue:
        s = queue.popleft()
        for a in range(env.n_actions):
            s2, terminated, goal = env.model_step(s, a)
            if goal:
                # Walk the parent chain back to the start, then reverse it.
                actions, cur = [a], s
                while parent[cur] is not None:
                    cur, previous_action = parent[cur]
                    actions.append(previous_action)
                return actions[::-1]
            if terminated or s2 in parent:
                continue
            parent[s2] = (s, a)
            queue.append(s2)
    return None


def path_to_policy(env, actions):
    """Turn an action list into a state -> action dict by replaying the model."""
    s, policy = env.state(), {}
    for a in actions:
        policy[s] = a
        s, _, _ = env.model_step(s, a)
    return policy


def optimal_return(n_steps, max_steps):
    """Env reward for reaching the goal after n_steps: 1 - 0.9 * n_steps / max_steps."""
    return 1 - 0.9 * n_steps / max_steps
