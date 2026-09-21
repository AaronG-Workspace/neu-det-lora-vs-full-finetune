"""Train each strategy in its own subprocess, then print a comparison table and plot val curves."""
import argparse
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import make_splits
from models import STRATEGIES
from train import METRICS_CSV, RESULTS_DIR

# Fixed categorical order (probe, full, lora) from the reference palette, light mode.
COLORS = {"probe": "#2a78d6", "full": "#eb6834", "lora": "#1baf7a"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def clear_previous(strategies: list[str]) -> None:
    """Drop old metrics rows and histories for the strategies about to retrain; keep the rest."""
    if METRICS_CSV.exists():
        df = pd.read_csv(METRICS_CSV)
        df[~df["strategy"].isin(strategies)].to_csv(METRICS_CSV, index=False)
    for s in strategies:
        (RESULTS_DIR / f"history_{s}.json").unlink(missing_ok=True)


def run_in_subprocess(strategy: str) -> None:
    """Run train.py for one strategy in a fresh process so peak memory is its own."""
    subprocess.run([sys.executable, "-u", "train.py", "--strategy", strategy], check=True)


def print_table(df: pd.DataFrame) -> None:
    """Print a compact comparison table across strategies."""
    t = pd.DataFrame({
        "strategy": df["strategy"],
        "trainable": df["trainable_params"].map("{:,}".format),
        "total": df["total_params"].map("{:,}".format),
        "% train": (100 * df["trainable_params"] / df["total_params"]).map("{:.2f}".format),
        "best val": (100 * df["best_val_acc"]).map("{:.2f}".format),
        "final val": (100 * df["final_val_acc"]).map("{:.2f}".format),
        "train s": df["train_seconds"].map("{:.1f}".format),
        "peak MB": df["peak_mem_mb"].map("{:.0f}".format),
    })
    print("\n" + t.to_string(index=False))


def spread(ys: list[float], min_gap: float) -> list[float]:
    """Nudge label y-positions down so no two are closer than min_gap."""
    order = sorted(range(len(ys)), key=lambda i: -ys[i])  # stable for ties
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = min(out[b], out[a] - min_gap)
    return out


def style_axes(ax, title: str) -> None:
    """Apply the shared chart style: left title, recessive y-grid, muted axes."""
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def plot_line(ax, x, y, strategy: str) -> None:
    """Draw one strategy's line in its fixed color with surface-ringed markers."""
    ax.plot(x, y, color=COLORS[strategy], lw=2, marker="o", ms=6,
            markeredgecolor=SURFACE, markeredgewidth=2, label=strategy)


def label_ends(ax, ends: list[tuple[str, float, float]]) -> None:
    """Direct-label each (strategy, x, y) line end; set xlim first, labels spread when close."""
    (x0, x1), (lo, hi) = ax.get_xlim(), ax.get_ylim()
    label_ys = spread([y for _, _, y in ends], min_gap=0.06 * (hi - lo))
    for (s, x, y), ly in zip(ends, label_ys):
        ax.annotate(f"{s} {y:.1f}%", (x, y), xytext=(x + 0.03 * (x1 - x0), ly),
                    va="center", color=INK, fontsize=9)


def plot_val_curves(path=RESULTS_DIR / "val_curves.png") -> None:
    """Plot val accuracy per epoch for each strategy, direct-labeled at the last epoch."""
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=SURFACE)
    ends = []
    for s in STRATEGIES:
        h = json.loads((RESULTS_DIR / f"history_{s}.json").read_text())
        acc = [100 * a for a in h["val_acc"]]
        plot_line(ax, h["epoch"], acc, s)
        ends.append((s, h["epoch"][-1], acc[-1]))
    ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)", xticks=range(1, len(h["epoch"]) + 1))
    style_axes(ax, "Validation accuracy per epoch")
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    ax.set_xlim(0.8, len(h["epoch"]) + 0.9)  # room for direct labels
    label_ends(ax, ends)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    """Make splits if missing, train the chosen strategies, then write the table and plot."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    strategies = [s for s in STRATEGIES if s in parser.parse_args().strategies]  # fixed order
    make_splits()  # no-op when splits already exist
    RESULTS_DIR.mkdir(exist_ok=True)
    clear_previous(strategies)
    for s in strategies:
        run_in_subprocess(s)
    df = pd.read_csv(METRICS_CSV)
    df = df.sort_values("strategy", key=lambda c: c.map(STRATEGIES.index))
    df.to_csv(METRICS_CSV, index=False)
    print_table(df)
    plot_val_curves()
    print(f"Saved {METRICS_CSV} and {RESULTS_DIR / 'val_curves.png'}")


if __name__ == "__main__":
    main()
