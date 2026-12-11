"""Make figures from results/*.csv.   uv run python experiments/plot.py"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from snn_redux.train import RESULTS_DIR

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# fixed categorical order (validated: CVD-safe; low-contrast slots carry marker + line style too)
SERIES = {
    ("float", "nearest"): dict(color="#257de0", marker="o", ls="-", label="float, round-to-nearest"),
    ("float", "stochastic"): dict(color="#f47230", marker="o", ls="--", label="float, stochastic rounding"),
    ("int", "nearest"): dict(color="#00b894", marker="s", ls="-", label="fixed-point, round-to-nearest"),
    ("int", "stochastic"): dict(color="#f2a600", marker="s", ls="--", label="fixed-point, stochastic rounding"),
}
TITLES = {"membrane": "Membrane state rounded", "weights": "Weights rounded", "both": "Membrane and weights rounded"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def accuracy_vs_bits(df, fname, title, baseline):
    targets = [t for t in ("membrane", "weights", "both") if t in set(df.target)]
    fig, axes = plt.subplots(1, len(targets), figsize=(4.6 * len(targets), 4.2), sharey=True, squeeze=False)
    for ax, target in zip(axes[0], targets):
        sub = df[df.target == target]
        for (fam, rnd), st in SERIES.items():
            s = sub[(sub.family == fam) & (sub.rounding == rnd)]
            if s.empty:
                continue
            best = s.groupby("bits").accuracy.max().sort_index()  # best format at each width
            ax.plot(best.index, best.values, color=st["color"], ls=st["ls"], lw=2, label=st["label"])
            ax.scatter(s.bits, s.accuracy, color=st["color"], marker=st["marker"], s=36,
                       edgecolor="white", linewidth=1.5, zorder=3)
        ax.axhline(baseline, color=INK2, lw=1, ls=":")
        ax.text(2, baseline + 0.015, "full precision (fp32)", color=INK2, fontsize=8, va="bottom")
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 3, 4, 5, 6, 8, 16])
        ax.set_xticklabels(["2", "3", "4", "5", "6", "8", "16"])
        ax.set_ylim(0, 1)
        ax.set_title(TITLES[target], color=INK, fontsize=11, loc="left")
        ax.set_xlabel("bits per stored number", color=INK2, fontsize=9)
        style(ax)
    axes[0][0].set_ylabel("test accuracy (Fashion-MNIST)", color=INK2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(RESULTS_DIR / fname, dpi=150)
    print("wrote", RESULTS_DIR / fname)


def timesteps_and_entropy():
    ts_path, ent_path = RESULTS_DIR / "timesteps.csv", RESULTS_DIR / "state_entropy.csv"
    if not (ts_path.exists() and ent_path.exists()):
        return
    ts, ent = pd.read_csv(ts_path), pd.read_csv(ent_path)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, st in (("fp32", SERIES[("float", "nearest")]), ("int4", SERIES[("int", "nearest")])):
        s = ts[ts.membrane == name]
        lbl = "full-precision membrane (32-bit)" if name == "fp32" else "4-bit fixed-point membrane"
        a.plot(s.steps, s.accuracy, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2, ms=6,
               markeredgecolor="white", label=lbl)
    a.axvline(25, color=INK2, lw=1, ls=":")
    a.text(25.5, 0.6, "network was\ntrained with 25", color=INK2, fontsize=8)
    a.set_ylim(0, 1)
    a.set_xlabel("simulated time steps per image (compute grows linearly)", color=INK2, fontsize=9)
    a.set_ylabel("test accuracy", color=INK2, fontsize=9)
    a.set_title("Fewer time steps", color=INK, fontsize=11, loc="left")
    a.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 0.12))
    style(a)

    layer_st = [("#257de0", "o", "-"), ("#f47230", "s", "--"), ("#00b894", "^", "-.")]
    for (layer, s), (c, m, ls) in zip(ent.groupby("layer"), layer_st):
        b.plot(s.bits, s.entropy_bits, color=c, marker=m, ls=ls, lw=2, ms=6, markeredgecolor="white",
               label=f"layer {layer}")
    b.plot([2, 8], [2, 8], color=INK2, lw=1, ls=":")
    b.text(5.2, 6.0, "all values used equally", color=INK2, fontsize=8, rotation=33, ha="center")
    b.set_xlabel("bits available per membrane value", color=INK2, fontsize=9)
    b.set_ylabel("bits actually used (entropy)", color=INK2, fontsize=9)
    b.set_title("How much of the state space is used", color=INK, fontsize=11, loc="left")
    b.legend(frameon=False, fontsize=9, loc="upper left")
    style(b)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "timesteps_entropy.png", dpi=150)
    print("wrote", RESULTS_DIR / "timesteps_entropy.png")


def main():
    timesteps_and_entropy()
    ptq_path = RESULTS_DIR / "ptq.csv"
    if ptq_path.exists():
        ptq = pd.read_csv(ptq_path)
        base = ptq[ptq.target == "none"].accuracy.iloc[0]
        accuracy_vs_bits(ptq[ptq.target != "none"], "ptq_accuracy.png",
                         "Post-training rounding: accuracy kept vs. number width", base)
        qat_path = RESULTS_DIR / "qat.csv"
        if qat_path.exists():
            qat = pd.read_csv(qat_path)
            accuracy_vs_bits(qat, "qat_accuracy.png",
                             "After fine-tuning with rounding in the loop", base)


if __name__ == "__main__":
    main()
