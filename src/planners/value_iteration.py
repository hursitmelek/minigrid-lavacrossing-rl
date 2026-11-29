def value_iteration(env, gamma=0.99, theta=1e-10):
    """Value iteration on the known model.

    The environment reward depends on the step count, so it is not Markov in (x, y, dir).
    For planning we use the stationary surrogate R = +1 on reaching the goal, 0 otherwise;
    with gamma < 1 the optimal policy is then the shortest path to the goal.
    Returns (policy dict, V dict, number of sweeps).
    """
    states = env.all_states()
    V = {s: 0.0 for s in states}

    def q_value(s, a):
        s2, terminated, goal = env.model_step(s, a)
        r = 1.0 if goal else 0.0
        return r + (0.0 if terminated else gamma * V[s2])

    sweeps = 0
    while True:
        delta = 0.0
        for s in states:
            best = max(q_value(s, a) for a in range(env.n_actions))
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        sweeps += 1
        if delta < theta:
            break
    policy = {s: max(range(env.n_actions), key=lambda a: q_value(s, a)) for s in states}
    return policy, V, sweeps
