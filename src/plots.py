"""Learning-curve figures and the evaluation summary table."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def learning_curves(curves_csv, layout, out_png, window=100, column="return",
                    xmax=None, clip=None):
    """One figure for one layout: a line per method, shaded by +/- 1 std over seeds."""
    df = pd.read_csv(curves_csv)
    df = df[df.layout == layout]
    n_total = int(df.episode.max()) + 1
    fig, ax = plt.subplots(figsize=(6, 4))

    for method, g in df.groupby("method"):
        wide = g.pivot(index="episode", columns="seed", values=column)
        smooth = wide.rolling(window, min_periods=1).mean()
        m, s = smooth.mean(axis=1), smooth.std(axis=1)
        lo, hi = m - s, m + s
        if clip is not None:
            lo, hi = lo.clip(*clip), hi.clip(*clip)
        ax.plot(m.index, m, label=method)
        ax.fill_between(m.index, lo, hi, alpha=0.2)

    if xmax is not None and xmax < n_total:
        ax.set_xlim(0, xmax)
        title = f"Layout seed {layout} (first {xmax} of {n_total} episodes shown)"
    else:
        title = f"Layout seed {layout}"
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Average {column} (moving avg, window={window})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def summary_table(final_csv, out_csv=None):
    """Mean and std of the evaluation metrics, grouped by layout and method."""
    df = pd.read_csv(final_csv)
    cols = ["avg_return", "success_rate", "lava_rate", "avg_steps"]
    g = df.groupby(["layout", "method"])[cols].agg(["mean", "std"]).round(3)
    if out_csv:
        g.to_csv(out_csv)
    return g
