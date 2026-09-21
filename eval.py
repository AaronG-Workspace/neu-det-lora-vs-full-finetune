"""Score each trained strategy once on clean test, then on perturbed copies of the same test set."""
from typing import Callable, Optional

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn

from data import SEED, get_loaders
from models import STRATEGIES, build_model, load_backbone
from run import INK, SURFACE, label_ends, plot_line, style_axes
from train import RESULTS_DIR, WEIGHTS_DIR, accuracy

NOISE_SIGMAS = (0.05, 0.1, 0.2)
BRIGHTNESS_DROPS = (0.25, 0.50, 0.75)
ROBUSTNESS_CSV = RESULTS_DIR / "robustness.csv"
ADAPTER_DIR = WEIGHTS_DIR / "lora_adapter"


def gaussian_noise(sigma: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a perturb that adds seeded N(0, sigma^2) noise to [0,1] pixels and clamps to [0,1]."""
    gen = torch.Generator().manual_seed(SEED)
    return lambda x: (x + sigma * torch.randn(x.shape, generator=gen)).clamp(0, 1)


def reduce_brightness(drop: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a perturb that scales [0,1] pixels by (1 - drop)."""
    return lambda x: x * (1 - drop)


def conditions() -> list[tuple[str, float, Optional[Callable]]]:
    """Return (perturbation, level, perturb) for clean, each noise sigma, and each brightness drop."""
    return ([("clean", 0.0, None)]
            + [("noise", s, gaussian_noise(s)) for s in NOISE_SIGMAS]
            + [("brightness", d, reduce_brightness(d)) for d in BRIGHTNESS_DROPS])


def load_trained(strategy: str) -> nn.Module:
    """Rebuild the strategy's architecture and load weights/<strategy>.pt."""
    model = build_model(strategy)
    model.load_state_dict(torch.load(WEIGHTS_DIR / f"{strategy}.pt"))
    return model.eval()


def score_all(models: dict[str, nn.Module]) -> pd.DataFrame:
    """Score each model exactly once per condition; batches are built once so all see the same pixels."""
    rows = []
    for name, level, perturb in conditions():
        batches = list(get_loaders("test", perturb=perturb))
        for s, model in models.items():
            rows.append({"strategy": s, "perturbation": name, "level": level,
                         "accuracy_pct": 100 * accuracy(model, batches)})
    return pd.DataFrame(rows)


def add_degradation(df: pd.DataFrame) -> pd.DataFrame:
    """Add drop in points and relative degradation (drop / clean) against each strategy's clean score."""
    clean = df["strategy"].map(df[df["perturbation"] == "clean"].set_index("strategy")["accuracy_pct"])
    df["drop_pts"] = clean - df["accuracy_pct"]
    df["rel_degradation"] = df["drop_pts"] / clean
    return df


def print_summary(df: pd.DataFrame) -> None:
    """Print accuracy and relative degradation per strategy and condition."""
    short = {"clean": lambda _: "clean", "noise": lambda l: f"sigma {l:g}",  # ASCII for cp1252 consoles
             "brightness": lambda l: f"bright -{l:.0%}"}
    df = df.assign(condition=[short[p](l) for p, l in zip(df["perturbation"], df["level"])])
    order = list(dict.fromkeys(df["condition"]))
    for col, fmt in (("accuracy_pct", "{:.2f}"), ("rel_degradation", "{:.1%}")):
        t = df.pivot(index="strategy", columns="condition", values=col).loc[list(STRATEGIES), order]
        print(f"\n{col}\n" + t.map(fmt.format).to_string())


def plot_degradation(df: pd.DataFrame, path=RESULTS_DIR / "degradation_curves.png") -> None:
    """Plot test accuracy vs severity, one panel per perturbation type, one line per strategy."""
    panels = (("noise", "Gaussian noise", "Noise σ (on [0, 1] pixels)", 1),
              ("brightness", "Brightness reduction", "Brightness reduced (%)", 100))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, facecolor=SURFACE)
    all_ends = []
    for ax, (kind, title, xlabel, scale) in zip(axes, panels):
        ends = []
        for s in STRATEGIES:
            d = df[(df["strategy"] == s) & df["perturbation"].isin(["clean", kind])].sort_values("level")
            x = list(d["level"] * scale)
            plot_line(ax, x, d["accuracy_pct"], s)
            ends.append((s, x[-1], d["accuracy_pct"].iloc[-1]))
        ax.set(xlabel=xlabel, xticks=x)
        ax.set_xlim(-0.05 * x[-1], 1.3 * x[-1])  # room for direct labels
        style_axes(ax, title)
        all_ends.append(ends)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].legend(frameon=False, loc="lower left", labelcolor=INK)
    for ax, ends in zip(axes, all_ends):  # after both panels, so the shared y-range is final
        label_ends(ax, ends)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def save_adapter(lora_model: nn.Module) -> None:
    """Save the LoRA adapter alone with save_pretrained and print its size next to full.pt."""
    lora_model.save_pretrained(ADAPTER_DIR)
    total = sum(p.stat().st_size for p in ADAPTER_DIR.iterdir() if p.is_file())
    tensors = (ADAPTER_DIR / "adapter_model.safetensors").stat().st_size
    full = (WEIGHTS_DIR / "full.pt").stat().st_size
    print(f"\nLoRA adapter saved to {ADAPTER_DIR}/: {total / 1024:.1f} KB on disk "
          f"({tensors / 1024:.1f} KB tensors) vs full.pt {full / 2**20:.1f} MB "
          f"({full / tensors:.0f}x larger)")


@torch.no_grad()
def adapter_reload_diff(lora_model: nn.Module) -> float:
    """Reload base + saved adapter; return max |logit diff| vs the loaded model on random input."""
    from peft import PeftModel
    reloaded = PeftModel.from_pretrained(load_backbone(), ADAPTER_DIR).eval()
    x = torch.randn(4, 3, 224, 224, generator=torch.Generator().manual_seed(SEED))
    return (reloaded(pixel_values=x).logits - lora_model(pixel_values=x).logits).abs().max().item()


def main() -> None:
    """Score the test set once (or reuse robustness.csv), then report, plot, and save the LoRA adapter."""
    if ROBUSTNESS_CSV.exists():  # test is scored exactly once; later runs only report
        print(f"{ROBUSTNESS_CSV} exists; reusing it instead of re-scoring the test set.")
        df, lora = pd.read_csv(ROBUSTNESS_CSV), load_trained("lora")
    else:
        models = {s: load_trained(s) for s in STRATEGIES}
        df = add_degradation(score_all(models))
        df.round({"accuracy_pct": 2, "drop_pts": 2, "rel_degradation": 4}).to_csv(ROBUSTNESS_CSV, index=False)
        lora = models["lora"]
    print_summary(df)
    plot_degradation(df)
    print(f"Saved {ROBUSTNESS_CSV} and {RESULTS_DIR / 'degradation_curves.png'}")
    save_adapter(lora)
    print(f"Adapter reload check, max |logit diff|: {adapter_reload_diff(lora):.2e}")


if __name__ == "__main__":
    main()
