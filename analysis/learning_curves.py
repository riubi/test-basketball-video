"""Кривые обучения last / mean / gru из artifacts/*.history.json."""

import json
import matplotlib.pyplot as plt
from project.common import ROOT


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for kind, color in [("last", "tab:gray"), ("mean", "tab:blue"), ("gru", "tab:red")]:
        h = json.loads((ROOT / f"artifacts/{kind}.history.json").read_text())
        ep = [c["epoch"] for c in h["curve"]]
        axes[0].plot(ep, [c["train_loss"] for c in h["curve"]], c=color, label=kind)
        axes[1].plot(ep, [c["validation_brier"] for c in h["curve"]], c=color, label=kind)
        b = h["best_epoch"]
        axes[1].plot(b, h["curve"][b - 1]["validation_brier"], "o", c=color)
    axes[0].set_title("train loss (BCE)")
    axes[1].set_title("validation Brier, точка - выбранная эпоха")
    for a in axes:
        a.set_xlabel("эпоха")
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "report_assets/learning_curves.png", dpi=110)


if __name__ == "__main__":
    main()
