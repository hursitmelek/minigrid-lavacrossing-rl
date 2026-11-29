"""MiniGrid LavaCrossing wrapper that reports a small tabular state."""
import gymnasium as gym
import minigrid  # imported for its side effect: registers the MiniGrid envs

ENV_ID = "MiniGrid-LavaCrossingS9N1-v0"

N_OBJECT_TYPES = 11

# Grid offset for each agent direction: east, south, west, north.
DIR_VEC = [(1, 0), (0, 1), (-1, 0), (0, -1)]


class LavaEnv:
    """A LavaCrossing env that gives a tabular state instead of pixels.

    representation="xy_dir" returns the exact (x, y, direction) of the agent.
    representation="egocentric" returns four object codes around the agent.
    """

    def __init__(self, env_id=ENV_ID, layout_seed=0, render_mode=None,
                 n_actions=3, representation="xy_dir"):
        assert n_actions in (3, 7), "n_actions must be 3 or 7"
        assert representation in ("xy_dir", "egocentric")
        self.env = gym.make(env_id, render_mode=render_mode)
        self.u = self.env.unwrapped
        self.layout_seed = layout_seed
        self.n_actions = n_actions
        self.representation = representation
        self.width, self.height = self.u.width, self.u.height
        self.max_steps = self.u.max_steps
        if representation == "xy_dir":
            self.state_shape = (self.width, self.height, 4)
        else:
            self.state_shape = (N_OBJECT_TYPES,) * 4

    def reset(self, seed=None):
        """Reset to the fixed layout, or to another layout if seed is given."""
        self.env.reset(seed=self.layout_seed if seed is None else seed)
        return self.state()

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        return self.state(), reward, terminated, truncated, info

    def full_state(self):
        """Exact position and direction, whatever the representation is."""
        x, y = self.u.agent_pos
        return int(x), int(y), int(self.u.agent_dir)

    def state(self):
        if self.representation == "xy_dir":
            return self.full_state()
        # Object codes of the cells in front, two ahead, left and right.
        img = self.u.gen_obs()["image"][:, :, 0]
        return int(img[3, 5]), int(img[3, 4]), int(img[2, 6]), int(img[4, 6])

    def cell_type(self, x, y):
        obj = self.u.grid.get(x, y)
        return None if obj is None else obj.type

    def goal_pos(self):
        for x in range(self.width):
            for y in range(self.height):
                if self.cell_type(x, y) == "goal":
                    return (x, y)

    def all_states(self):
        """Every (x, y, direction) on a free cell. Used by value iteration."""
        return [(x, y, d)
                for x in range(self.width) for y in range(self.height)
                if self.cell_type(x, y) is None for d in range(4)]

    def model_step(self, state, action):
        """Predict the next state from the known model, without stepping the env.

        Returns (next_state, terminated, reached_goal). Planners only.
        """
        assert action in (0, 1, 2), "model_step only supports left/right/forward"
        x, y, d = state
        if action == 0:
            return (x, y, (d - 1) % 4), False, False
        if action == 1:
            return (x, y, (d + 1) % 4), False, False
        dx, dy = DIR_VEC[d]
        nx, ny = x + dx, y + dy
        t = self.cell_type(nx, ny)
        if t == "wall":
            return state, False, False
        if t == "lava":
            return (nx, ny, d), True, False
        if t == "goal":
            return (nx, ny, d), True, True
        return (nx, ny, d), False, False

    def close(self):
        self.env.close()
