"""Training-side metrics: convergence speed and how often the agent died."""
import numpy as np
import pandas as pd


def optimal_returns(final_csv):
    """BFS return per layout, used as the convergence threshold."""
    df = pd.read_csv(final_csv)
    return df[df.method == "bfs"].set_index("layout")["avg_return"].to_dict()


def convergence_episode(returns, threshold, window=100):
    """First episode where the moving average of the return reaches threshold.

    The moving average needs a full window of episodes first, so the smallest
    value this can return is window - 1, that is 99 by default. Subtract that
    floor before comparing two methods, otherwise the gap looks smaller than
    it is. Returns NaN if the threshold is never reached.
    """
    ma = pd.Series(returns).rolling(window).mean().to_numpy()
    hit = np.flatnonzero(ma >= threshold)
    return int(hit[0]) if len(hit) else np.nan


def per_run_metrics(curves_csv, final_csv, frac=0.95, window=100, last=400):
    """One row per (method, layout, seed) run."""
    cur = pd.read_csv(curves_csv)
    opt = optimal_returns(final_csv)
    rows = []
    for (method, layout, seed), g in cur.groupby(["method", "layout", "seed"]):
        g = g.sort_values("episode")
        threshold = frac * opt[layout]
        rows.append(dict(
            method=method, layout=layout, seed=seed,
            episodes_to_converge=convergence_episode(g["return"].to_numpy(), threshold, window),
            train_lava_pct=100 * (g.outcome == "lava").mean(),
            train_lava_pct_last=100 * (g.outcome.tail(last) == "lava").mean(),
        ))
    return pd.DataFrame(rows)


def count_converged(column):
    """How many runs in this group reached the threshold at all."""
    return int(column.notna().sum())


def training_summary(curves_csv, final_csv, out_csv=None, **kw):
    """Mean and std of the training metrics, grouped by layout and method."""
    runs = per_run_metrics(curves_csv, final_csv, **kw)
    g = runs.groupby(["layout", "method"]).agg(
        converge_mean=("episodes_to_converge", "mean"),
        converge_std=("episodes_to_converge", "std"),
        n_converged=("episodes_to_converge", count_converged),
        n_seeds=("seed", "count"),
        lava_mean=("train_lava_pct", "mean"), lava_std=("train_lava_pct", "std"),
        lava_last_mean=("train_lava_pct_last", "mean"), lava_last_std=("train_lava_pct_last", "std"),
    ).round(2)
    if out_csv:
        g.to_csv(out_csv)
    return g
