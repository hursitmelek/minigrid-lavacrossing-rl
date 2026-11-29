"""Record one video of an agent in LavaCrossing. One run makes exactly one file.

Training mode records a few episodes while the agent is still learning, greedy
mode records the finished policy. Run it from the project root:

    python record_videos.py --model qlearning --mode training --from-episode 100 --episodes 3
    python record_videos.py --model sarsa --mode greedy
    python record_videos.py --model random --mode greedy --episodes 3
    python record_videos.py --model qlearning --mode greedy --design optimistic_q --value 0.0
"""
import argparse
import json
import os

import imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.design_choices import DESIGNS
from src.agents.policy_agent import PolicyAgent
from src.agents.random_agent import RandomAgent
from src.config import DESIGN, ENV, HP
from src.envs import LavaEnv
from src.planners.bfs import bfs, path_to_policy
from src.planners.value_iteration import value_iteration
from src.train import train_tabular

MAIN_CONFIG_PATH = "results/main_fixed_config.json"
LEARNING_MODELS = ("qlearning", "sarsa")

MODEL_NAMES = {
    "qlearning": "Q-learning",
    "sarsa": "SARSA",
    "random": "Random agent",
    "bfs": "BFS shortest-path planner",
    "value_iteration": "Value-iteration planner",
}

# Caption text and colour for each way an episode can end.
OUTCOME_STYLE = {
    "goal": ("GOAL reached", (0, 130, 0)),
    "lava": ("LAVA - episode over", (200, 0, 0)),
    "timeout": ("TIME LIMIT reached", (200, 100, 0)),
    "cut": ("VIDEO CUT - episode not finished", (110, 110, 110)),
}

TILE_SIZE = 64
FPS = 4
HOLD_FRAMES = 6      # how long the last frame stays on screen
BAR_HEIGHT = 76      # height of the white caption bar under the grid


def load_font(size):
    """DejaVu Sans ships with matplotlib, so no system font is needed."""
    path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


TITLE_FONT = load_font(18)
STATUS_FONT = load_font(16)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qlearning", choices=list(MODEL_NAMES))
    ap.add_argument("--mode", default="training", choices=["training", "greedy"],
                    help="record while learning, or record the finished policy")
    ap.add_argument("--layout", type=int, default=2, help="layout seed")
    ap.add_argument("--seed", type=int, default=0, help="agent seed")
    ap.add_argument("--training-episodes", type=int, default=1000, help="training budget")
    ap.add_argument("--from-episode", type=int, default=100,
                    help="first training episode to record, counting from 1")
    ap.add_argument("--episodes", type=int, default=1,
                    help="how many consecutive episodes go into the video")
    ap.add_argument("--design", default="main", choices=["main"] + list(DESIGNS),
                    help="record the main settings, or one ablation")
    ap.add_argument("--value", default=None,
                    help="which value of the ablation; needed when it tests several")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="greedy mode only; defaults to the env time limit")
    ap.add_argument("--out-dir", default="docs/videos")
    ap.add_argument("--format", default="mp4", choices=["mp4", "gif"])
    return ap.parse_args()


def load_main_settings():
    """Use the settings the main experiment actually ran with, if they were saved."""
    settings = {**HP, **DESIGN, **ENV}
    if not os.path.isfile(MAIN_CONFIG_PATH):
        print(f"NOTE: {MAIN_CONFIG_PATH} not found; using the defaults from src/config.py.")
        return settings
    with open(MAIN_CONFIG_PATH, encoding="utf-8") as f:
        saved = json.load(f)
    for key in settings:
        if key in saved:
            settings[key] = saved[key]
    return settings


def resolve_design(args, settings):
    """Override one parameter if an ablation was asked for. Returns (settings, label)."""
    if args.design == "main":
        return settings, "main"

    param, default, alternatives = DESIGNS[args.design]
    allowed = [default] + list(alternatives)
    if args.value is None:
        if len(alternatives) != 1:
            raise SystemExit(f"--design {args.design} tests several values. Pick one with "
                             f"--value from: {[str(v) for v in allowed]}")
        value = alternatives[0]
    else:
        # argparse gives a string, so match it back to the typed value.
        matches = [v for v in allowed if str(v) == args.value]
        if not matches:
            raise SystemExit(f"--value {args.value} is not tested for --design {args.design}. "
                             f"Choose from: {[str(v) for v in allowed]}")
        value = matches[0]

    settings = {**settings, param: value}
    return settings, f"{args.design}-{value}"


def check_args(args, settings):
    if args.mode == "training" and args.model not in LEARNING_MODELS:
        raise SystemExit("--mode training only applies to qlearning and sarsa. "
                         "Use --mode greedy for random, bfs and value_iteration.")
    if args.mode == "training":
        last = args.from_episode + args.episodes - 1
        if args.from_episode < 1 or last > args.training_episodes:
            raise SystemExit(f"Episodes {args.from_episode}-{last} are outside the training "
                             f"budget of {args.training_episodes}.")
    if args.model in ("bfs", "value_iteration"):
        if settings["n_actions"] != 3 or settings["representation"] != "xy_dir":
            raise SystemExit("The planners need the standard 3-action (x, y, direction) env.")


def make_env(args, settings, render=True):
    env = LavaEnv(layout_seed=args.layout,
                  render_mode="rgb_array" if render else None,
                  n_actions=settings["n_actions"],
                  representation=settings["representation"])
    if render:
        env.u.tile_size = TILE_SIZE
        env.u.highlight = False
    return env


def compose_frame(frame, title, status, colour):
    """Put one rendered grid on a white canvas with a caption under it."""
    height, width = frame.shape[:2]
    image = Image.new("RGB", (width, height + BAR_HEIGHT), "white")
    image.paste(Image.fromarray(frame), (0, 0))
    draw = ImageDraw.Draw(image)
    draw.text((10, height + 8), title, fill=(0, 0, 0), font=TITLE_FONT)
    draw.text((10, height + 40), status, fill=colour, font=STATUS_FONT)
    return np.asarray(image)


def annotate_episode(frames, outcome, steps, total_return, title, status_prefix=""):
    """Caption every frame of one episode, then hold the final frame."""
    out = []
    for index, frame in enumerate(frames):
        status = f"step {index}/{steps}"
        if status_prefix:
            status = f"{status_prefix} | {status}"
        out.append(compose_frame(frame, title, status, (70, 70, 70)))

    text, colour = OUTCOME_STYLE[outcome]
    text += f" | {steps} steps | return {total_return:.2f}"
    if status_prefix:
        text += f" | {status_prefix}"
    out.extend([compose_frame(frames[-1], title, text, colour)] * HOLD_FRAMES)
    return out


class FrameRecorder:
    """Collects rendered frames for a chosen range of training episodes.

    Passed to train_tabular as on_step, so the training loop itself stays in
    src/train.py and is not duplicated here.
    """

    def __init__(self, first, last):
        self.first, self.last = first, last
        self.frames = {}

    def __call__(self, episode, step, env):
        if self.first <= episode <= self.last:
            self.frames.setdefault(episode, []).append(env.env.render())


def record_training(args, settings):
    """Train the agent and caption the episodes that were recorded on the way."""
    # The CLI counts episodes from 1, train_tabular counts from 0.
    recorder = FrameRecorder(args.from_episode - 1, args.from_episode + args.episodes - 2)
    hp = {key: settings[key] for key in HP}
    design = {key: settings[key] for key in DESIGN}
    # The env has to render, so build it here and hand it to the training loop.
    env = make_env(args, settings, render=True)
    _, _, log = train_tabular(args.model, args.layout, args.seed, args.training_episodes,
                              env=env, on_step=recorder, **hp, **design)
    env.close()

    log = log.set_index("episode")
    frames = []
    for episode in sorted(recorder.frames):
        row = log.loc[episode]
        title = (f"{MODEL_NAMES[args.model]} | {args.label} | layout {args.layout} | "
                 f"TRAIN episode {episode + 1}/{args.training_episodes}")
        status = f"TRAINING | epsilon={row.epsilon:.3f}"
        frames.extend(annotate_episode(recorder.frames[episode], row.outcome, int(row.steps),
                                       row["return"], title, status))
        print(f"  training episode {episode + 1}: {row.outcome}, {int(row.steps)} steps, "
              f"return {row['return']:.3f}, epsilon {row.epsilon:.3f}")
    return frames


def build_agent(args, settings):
    """Return a trained or planned agent for greedy playback."""
    if args.model in LEARNING_MODELS:
        hp = {key: settings[key] for key in HP}
        design = {key: settings[key] for key in DESIGN}
        agent, _, _ = train_tabular(args.model, args.layout, args.seed, args.training_episodes,
                                    n_actions=settings["n_actions"],
                                    representation=settings["representation"], **hp, **design)
        return agent

    if args.model == "random":
        return RandomAgent(settings["n_actions"], seed=args.seed)

    env = make_env(args, settings, render=False)
    env.reset()
    if args.model == "bfs":
        actions = bfs(env)
        if actions is None:
            raise SystemExit(f"BFS found no path for layout {args.layout}.")
        policy = path_to_policy(env, actions)
    else:
        policy, _, sweeps = value_iteration(env, gamma=settings["gamma"])
        print(f"Value iteration converged in {sweeps} sweeps.")
    env.close()
    return PolicyAgent(policy, n_actions=settings["n_actions"], seed=args.seed)


def record_greedy(args, settings):
    """Play the finished policy and caption every episode."""
    agent = build_agent(args, settings)
    env = make_env(args, settings, render=True)
    limit = env.max_steps if args.max_steps is None else min(args.max_steps, env.max_steps)
    frames = []

    for episode in range(1, args.episodes + 1):
        state = env.reset()
        rendered = [env.env.render()]
        total_return, steps = 0.0, 0
        while True:
            state, reward, terminated, truncated, _ = env.step(agent.act(state, greedy=True))
            rendered.append(env.env.render())
            total_return += reward
            steps += 1
            if terminated or truncated:
                if reward > 0:
                    outcome = "goal"
                elif terminated:
                    outcome = "lava"
                else:
                    outcome = "timeout"
                break
            if steps >= limit:
                outcome = "cut"
                break

        print(f"  greedy episode {episode}: {outcome}, {steps} steps, return {total_return:.3f}")
        title = (f"{MODEL_NAMES[args.model]} | {args.label} | layout {args.layout} | "
                 f"greedy/policy episode {episode}/{args.episodes}")
        frames.extend(annotate_episode(rendered, outcome, steps, total_return, title))

    env.close()
    return frames


def save_video(args, frames):
    os.makedirs(args.out_dir, exist_ok=True)
    safe_label = str(args.label).replace(".", "p").replace("-", "_")
    if args.mode == "training":
        episode_label = f"train_ep{args.from_episode}_to{args.from_episode + args.episodes - 1}"
    else:
        episode_label = f"greedy_episodes{args.episodes}"
    budget_label = f"budget{args.training_episodes}" if args.model in LEARNING_MODELS \
        else "no_training"
    name = (f"L{args.layout}_{safe_label}_{args.model}_{args.mode}_seed{args.seed}_"
            f"{budget_label}_{episode_label}.{args.format}")
    path = os.path.join(args.out_dir, name)

    if args.format == "mp4":
        imageio.mimsave(path, frames, fps=FPS, codec="libx264",
                        pixelformat="yuv420p", macro_block_size=1)
    else:
        imageio.mimsave(path, frames, fps=FPS)
    print(f"saved {path}  ({len(frames)} frames, {os.path.getsize(path) / 1024:.0f} KB)")


if __name__ == "__main__":
    args = parse_args()
    settings, args.label = resolve_design(args, load_main_settings())
    check_args(args, settings)

    print(f"{MODEL_NAMES[args.model]} | {args.label} | layout {args.layout} | seed {args.seed} "
          f"| {args.mode} | {settings['n_actions']} actions, {settings['representation']} state")
    frames = record_training(args, settings) if args.mode == "training" \
        else record_greedy(args, settings)
    if not frames:
        raise SystemExit("No frames were recorded. Check the episode range.")
    save_video(args, frames)
