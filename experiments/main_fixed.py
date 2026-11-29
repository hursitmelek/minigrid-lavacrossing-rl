"""Main experiment: Q-learning and SARSA against random, BFS and value iteration.

Usage: python -m experiments.main_fixed
"""
import argparse
import json
import os

import pandas as pd

from src.agents.policy_agent import PolicyAgent
from src.agents.random_agent import RandomAgent
from src.config import DESIGN, EPISODES, EVAL_EPISODES, HP, LAYOUTS, SEEDS
from src.envs import LavaEnv
from src.evaluate import evaluate
from src.planners.bfs import bfs, optimal_return, path_to_policy
from src.planners.value_iteration import value_iteration
from src.train import train_tabular

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--layouts", type=int, nargs="+", default=LAYOUTS)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--eval_episodes", type=int, default=EVAL_EPISODES)
    ap.add_argument("--out", default="results/main_fixed")
    ap.add_argument("--overwrite", action="store_true", help="replace existing result files")
    ap.add_argument("--alpha", type=float, default=HP["alpha"], help="learning rate")
    ap.add_argument("--gamma", type=float, default=HP["gamma"], help="discount factor")
    ap.add_argument("--eps0", type=float, default=HP["eps0"], help="initial epsilon")
    ap.add_argument("--eps_min", type=float, default=HP["eps_min"], help="minimum epsilon")
    ap.add_argument("--decay", type=float, default=HP["decay"], help="epsilon decay per episode")
    ap.add_argument("--lava_penalty", type=float, default=DESIGN["lava_penalty"],
                    help="training-only penalty for dying in lava")
    ap.add_argument("--shaping", type=float, default=DESIGN["shaping"],
                    help="lambda of potential-based shaping")
    ap.add_argument("--q_init", type=float, default=DESIGN["q_init"],
                    help="initial Q value (optimistic if > 0)")
    args = ap.parse_args()

    curves_path, final_path = args.out + "_curves.csv", args.out + "_final.csv"
    if not args.overwrite and (os.path.exists(curves_path) or os.path.exists(final_path)):
        raise SystemExit(f"{args.out}_*.csv already exists. Use --overwrite to replace it "
                         f"or choose another --out.")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    hp = dict(alpha=args.alpha, gamma=args.gamma, eps0=args.eps0,
              eps_min=args.eps_min, decay=args.decay)
    design = dict(lava_penalty=args.lava_penalty, shaping=args.shaping, q_init=args.q_init)
    print("Configuration:", {**hp, **design}, "| episodes", args.episodes, "| seeds", args.seeds)

    curves, finals = [], []


    def add_final(method, layout, seed, metrics):
        finals.append(dict(method=method, layout=layout, seed=seed, **metrics))


    for layout in args.layouts:
        env = LavaEnv(layout_seed=layout)
        env.reset()

        # Two model-based references: shortest path, and discounted-return planning.
        actions = bfs(env)
        opt = optimal_return(len(actions), env.max_steps)
        print(f"[layout {layout}] BFS shortest path = {len(actions)} steps, "
              f"optimal return = {opt:.4f}")
        bfs_policy = path_to_policy(env, actions)
        add_final("bfs", layout, 0, evaluate(PolicyAgent(bfs_policy), env, args.eval_episodes))
        vi_policy, _, _ = value_iteration(env, gamma=hp["gamma"])
        add_final("value_iteration", layout, 0,
                  evaluate(PolicyAgent(vi_policy), env, args.eval_episodes))

        for seed in range(args.seeds):
            add_final("random", layout, seed,
                      evaluate(RandomAgent(env.n_actions, seed=seed), env, args.eval_episodes))
            for method in ("qlearning", "sarsa"):
                agent, tenv, log = train_tabular(method, layout, seed, args.episodes,
                                                 **hp, **design)
                log.insert(0, "seed", seed)
                log.insert(0, "layout", layout)
                log.insert(0, "method", method)
                curves.append(log)
                add_final(method, layout, seed, evaluate(agent, tenv, args.eval_episodes))
                print(f"[layout {layout}] {method:9s} seed {seed}: "
                      f"success {finals[-1]['success_rate']:.0f}%  "
                      f"return {finals[-1]['avg_return']:.3f}", flush=True)

    pd.concat(curves).to_csv(curves_path, index=False)
    pd.DataFrame(finals).to_csv(final_path, index=False)
    with open(args.out + "_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    print("saved", curves_path, ",", final_path, "and", args.out + "_config.json")
