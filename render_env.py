"""Render the fixed LavaCrossing layouts used in the experiments.

Saves one PNG per layout plus a combined figure, for Figure 1 of the report:
    python render_env.py
"""
import argparse
import math
import os

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import LAYOUTS
from src.envs import LavaEnv

SIZE, N_LAVA = 9, 1   # grid size and number of safe crossings: the S9N1 env
TILE = 64             # pixels per grid cell
SHOW_VIEW = False     # highlight the agent's 7x7 view cone
OUT_DIR = "results"


def render_layout(env_id, layout_seed, tile=TILE, show_view=SHOW_VIEW):
    env = LavaEnv(env_id=env_id, layout_seed=layout_seed, render_mode="rgb_array")
    env.reset()
    env.u.tile_size = tile
    env.u.highlight = show_view
    img = env.env.render()
    env.close()
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--lava", type=int, default=N_LAVA)
    ap.add_argument("--layouts", type=int, nargs="+", default=LAYOUTS)
    ap.add_argument("--tile", type=int, default=TILE)
    ap.add_argument("--show_view", action="store_true", default=SHOW_VIEW)
    ap.add_argument("--out_dir", default=OUT_DIR)
    args = ap.parse_args()

    env_id = f"MiniGrid-LavaCrossingS{args.size}N{args.lava}-v0"
    if env_id not in gym.registry:
        valid = [k for k in gym.registry if k.startswith("MiniGrid-LavaCrossing")]
        raise SystemExit(f"{env_id} is not registered. Valid ids: {valid}")
    os.makedirs(args.out_dir, exist_ok=True)
    name = f"S{args.size}N{args.lava}"

    images = []
    for layout in args.layouts:
        img = render_layout(env_id, layout, args.tile, args.show_view)
        path = os.path.join(args.out_dir, f"env_{name}_layout{layout}.png")
        plt.imsave(path, img)
        images.append((layout, img))
        print("saved", path)

    ncols = min(len(images), 5)
    nrows = math.ceil(len(images) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.3 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (layout, img) in zip(axes.ravel(), images):
        ax.imshow(img)
        ax.set_title(f"Layout seed {layout}", fontsize=10)
    fig.suptitle(env_id, fontsize=10)
    fig.tight_layout()
    combined = os.path.join(args.out_dir, f"env_{name}_layouts.png")
    fig.savefig(combined, dpi=200)
    print("saved", combined)
