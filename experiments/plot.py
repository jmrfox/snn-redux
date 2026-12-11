"""Make figures and summary tables from results/*_s{seed}.csv.

Every point is the mean over random seeds; the vertical bar on it spans the
lowest to the highest seed (the spread), so differences smaller than the bars
should not be read as real.

    uv run python experiments/plot.py
"""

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
LAYERS = [("#257de0", "o", "-"), ("#f47230", "s", "--"), ("#00b894", "^", "-.")]
TITLES = {"membrane": "Membrane state rounded", "weights": "Weights rounded", "both": "Membrane and weights rounded"}


def load(prefix: str) -> pd.DataFrame:
    files = sorted(RESULTS_DIR.glob(f"{prefix}_s*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def agg(df, keys, col="accuracy"):
    g = df.groupby(keys)[col]
    return g.agg(mean="mean", lo="min", hi="max", n="count").reset_index()


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def errline(ax, x, a, st, label=None, lw=2):
    ax.errorbar(x, a["mean"], yerr=[a["mean"] - a["lo"], a["hi"] - a["mean"]], color=st["color"],
                ls=st["ls"], lw=lw, marker=st["marker"], ms=6, mec="white", mew=1.2, capsize=3,
                elinewidth=1.2, label=label)


def accuracy_vs_bits(df, fname, title, baseline, nseeds):
    targets = [t for t in ("membrane", "weights", "both") if t in set(df.target)]
    fig, axes = plt.subplots(1, len(targets), figsize=(4.6 * len(targets), 4.4), sharey=True, squeeze=False)
    a = agg(df, ["target", "family", "rounding", "format", "bits"])
    for ax, target in zip(axes[0], targets):
        sub = a[a.target == target]
        for (fam, rnd), st in SERIES.items():
            s = sub[(sub.family == fam) & (sub.rounding == rnd)]
            if s.empty:
                continue
            best = s.loc[s.groupby("bits")["mean"].idxmax()].sort_values("bits")  # best format per width
            errline(ax, best.bits, best, st, label=st["label"])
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
    fig.suptitle(f"{title}  (mean of {nseeds} seeds; bars show lowest to highest)", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(RESULTS_DIR / fname, dpi=150)
    plt.close(fig)
    print("wrote", RESULTS_DIR / fname)


def timesteps_and_entropy():
    ts, ent = load("timesteps"), load("state_entropy")
    if ts.empty or ent.empty:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, st in (("fp32", SERIES[("float", "nearest")]), ("int4", SERIES[("int", "nearest")])):
        s = agg(ts[ts.membrane == name], ["steps"])
        lbl = "full-precision membrane (32-bit)" if name == "fp32" else "4-bit fixed-point membrane"
        errline(a, s.steps, s, st, label=lbl)
    a.axvline(25, color=INK2, lw=1, ls=":")
    a.text(25.5, 0.6, "network was\ntrained with 25", color=INK2, fontsize=8)
    a.set_ylim(0, 1)
    a.set_xlabel("simulated time steps per image (compute grows linearly)", color=INK2, fontsize=9)
    a.set_ylabel("test accuracy", color=INK2, fontsize=9)
    a.set_title("Fewer time steps", color=INK, fontsize=11, loc="left")
    a.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 0.12))
    style(a)

    e = agg(ent, ["layer", "bits"], "entropy_bits")
    for (layer, s), (c, m, ls) in zip(e.groupby("layer"), LAYERS):
        errline(b, s.bits, s, dict(color=c, marker=m, ls=ls), label=f"layer {layer}")
    b.plot([2, 8], [2, 8], color=INK2, lw=1, ls=":")
    b.text(5.2, 6.0, "all values used equally", color=INK2, fontsize=8, rotation=33, ha="center")
    b.set_xlabel("bits available per membrane value", color=INK2, fontsize=9)
    b.set_ylabel("bits actually used (entropy)", color=INK2, fontsize=9)
    b.set_title("How much of the state space is used", color=INK, fontsize=11, loc="left")
    b.legend(frameon=False, fontsize=9, loc="upper left")
    style(b)
    n = ts.seed.nunique()
    fig.suptitle(f"Mean of {n} seeds; bars show lowest to highest", x=0.01, ha="left", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(RESULTS_DIR / "timesteps_entropy.png", dpi=150)
    plt.close(fig)
    print("wrote", RESULTS_DIR / "timesteps_entropy.png")


def saturation(ptq, qat):
    """How often the rounded membrane hits its ceiling (overflow) or floor."""
    cols = [c for c in ptq.columns if c.startswith("sat_")]
    if not cols:
        return
    rows = []
    for stage, df in (("after training (no retraining)", ptq), ("after fine-tuning", qat)):
        if df.empty or not any(c in df.columns for c in cols):
            continue
        d = df[(df.target == "membrane") & df.format.isin(["int2", "int3", "int4"])]
        for c in [c for c in cols if c in d.columns]:
            kind, layer = c.split("_")[1], int(c[-1])
            for _, r in d.iterrows():
                rows.append(dict(stage=stage, format=r.format, bits=r.bits, rounding=r.rounding,
                                 layer=layer, kind=kind, frac=r[c], seed=r.seed))
    sat = pd.DataFrame(rows)
    if sat.empty:
        return
    table = (sat.groupby(["stage", "format", "rounding", "kind", "layer"]).frac.mean().unstack("layer") * 100).round(2)
    table.to_csv(RESULTS_DIR / "saturation_summary.csv")
    print(table.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, kind, ttl in ((axes[0], "high", "Hits the ceiling (overflow)"), (axes[1], "low", "Hits the floor")):
        s = sat[(sat.kind == kind) & (sat.rounding == "nearest") & (sat.stage.str.startswith("after training"))]
        for (layer, g), (c, m, ls) in zip(s.groupby("layer"), LAYERS):
            a = agg(g.assign(frac=g.frac * 100), ["bits"], "frac")
            errline(ax, a.bits, a, dict(color=c, marker=m, ls=ls), label=f"layer {layer}")
        ax.set_xticks([2, 3, 4])
        ax.set_xlabel("bits per membrane value (fixed point, range -2 to +2)", color=INK2, fontsize=9)
        ax.set_title(ttl, color=INK, fontsize=11, loc="left")
        style(ax)
    axes[0].set_ylabel("% of membrane updates", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("How often the stored membrane is clipped (no retraining, round-to-nearest)", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(RESULTS_DIR / "saturation.png", dpi=150)
    plt.close(fig)
    print("wrote", RESULTS_DIR / "saturation.png")


def summary_table(ptq, qat):
    """Key numbers as mean, std and range over seeds, for the write-up."""
    keep = ["fp32", "fp16", "bf16", "e4m3", "e2m1", "int8", "int4", "int3", "int2"]
    p = ptq[ptq.format.isin(keep)]
    t = p.groupby(["target", "format", "rounding"]).accuracy.agg(["mean", "std", "min", "max", "count"])
    t.insert(0, "stage", "post-training")
    parts = [t]
    if not qat.empty:
        q = qat.groupby(["target", "format", "rounding"]).accuracy.agg(["mean", "std", "min", "max", "count"])
        q.insert(0, "stage", "fine-tuned")
        parts.append(q)
    out = pd.concat(parts).reset_index()
    out[["mean", "std", "min", "max"]] = (out[["mean", "std", "min", "max"]] * 100).round(2)
    out.to_csv(RESULTS_DIR / "summary_fashion_mlp.csv", index=False)
    print("wrote", RESULTS_DIR / "summary_fashion_mlp.csv")


def main():
    timesteps_and_entropy()
    ptq, qat = load("ptq"), load("qat")
    if ptq.empty:
        return
    base = ptq[ptq.target == "none"].accuracy.mean()
    accuracy_vs_bits(ptq[ptq.target != "none"], "ptq_accuracy.png",
                     "Post-training rounding: accuracy kept vs. number width", base, ptq.seed.nunique())
    if not qat.empty:
        accuracy_vs_bits(qat, "qat_accuracy.png", "After fine-tuning with rounding in the loop", base,
                         qat.seed.nunique())
    saturation(ptq, qat)
    summary_table(ptq, qat)


if __name__ == "__main__":
    main()
