"""Default settings shared by every experiment and by the video recorder.

All defaults live here on purpose. The ablations in experiments/design_choices.py
compare each tested value against these numbers, so a default changed in only
one script would silently make the ablation tables incomparable.
"""

# Agent hyperparameters.
HP = dict(alpha=0.3, gamma=0.99, eps0=1.0, eps_min=0.05, decay=0.9)

# Reward and initialisation design choices.
DESIGN = dict(lava_penalty=1.0, shaping=0.01, q_init=0.5)

# Environment design choices.
ENV = dict(n_actions=3, representation="xy_dir")

# Experiment protocol.
EPISODES = 1000
LAYOUTS = [0, 1, 2, 3, 4]
SEEDS = 5
EVAL_EPISODES = 100

# Analysis settings.
WINDOW = 100          # moving-average window for the learning curves
FRAC = 0.95           # convergence threshold, as a fraction of the BFS return
LAST = 400            # episodes counted in the "late training" lava rate
XMAX_FACTOR = 1.3     # how far past the slowest convergence the x-axis runs
