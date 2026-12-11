"""Experiment 1: post-training precision reduction.

Train one full-precision SNN, then -- without retraining -- evaluate it with
its membrane state and/or weights rounded to progressively smaller formats.
Also counts how often the rounded membrane hits the top or bottom of its range.

    uv run python experiments/ptq.py [--seed 0] [--epochs 10] [--retrain]

Writes results/ptq_s{seed}.csv (and the baseline checkpoint for that seed).
"""

import argparse

import pandas as pd
import torch

from snn_redux import SNN, SNNConfig, evaluate, load_dataset, preset, train
from snn_redux.model import state_bits, weight_bits
from snn_redux.train import RESULTS_DIR, device

FLOATS = ["fp16", "bf16", "e5m2", "e4m3", "e3m2", "e2m3", "e3m1", "e2m2", "e2m1", "e1m2", "e1m1"]
INTS = ["int8", "int6", "int5", "int4", "int3", "int2"]


def baseline_path(seed: int):
    return RESULTS_DIR / "ckpt" / f"baseline_s{seed}.pt"


def get_baseline(seed: int, tr, te, epochs: int = 10, retrain: bool = False) -> SNN:
    torch.manual_seed(seed)
    model = SNN(SNNConfig()).to(device())
    ckpt = baseline_path(seed)
    if ckpt.exists() and not retrain:
        model.load_state_dict(torch.load(ckpt))
        return model
    print(f"training fp32 baseline, seed {seed}")
    hist = train(model, tr, te, epochs=epochs, batch_size=256, seed=seed)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    pd.DataFrame(hist).assign(seed=seed).to_csv(RESULTS_DIR / f"baseline_history_s{seed}.csv", index=False)
    return model


def membrane_distribution(model: SNN, x: torch.Tensor) -> pd.DataFrame:
    model.set_formats()
    model.record_mem = True
    with torch.no_grad():
        model(x)
    model.record_mem = False
    rows = []
    for i, trace in enumerate(model.mem_trace):
        m = torch.stack(trace).flatten()
        sample = m[torch.randperm(len(m), device=m.device)[:1_000_000]]
        qs = torch.quantile(sample, torch.tensor([0.001, 0.01, 0.5, 0.99, 0.999], device=m.device))
        rows.append({"layer": i + 1, "min": m.min().item(), "max": m.max().item(),
                     **{f"q{p}": v.item() for p, v in zip([0.1, 1, 50, 99, 99.9], qs)}})
    model.mem_trace = []
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--fixed-range", type=float, default=2.0, help="int formats cover +/- this")
    args = ap.parse_args()

    tr, te = load_dataset("fashion")
    cfg = SNNConfig()
    model = get_baseline(args.seed, tr, te, args.epochs, args.retrain)

    dist = membrane_distribution(model, te.x[:1000])
    dist.assign(seed=args.seed).to_csv(RESULTS_DIR / f"membrane_distribution_s{args.seed}.csv", index=False)
    print(dist.to_string(index=False))

    results = []

    def run(target, fmt_name, stochastic):
        fmt = preset(fmt_name, stochastic=stochastic, fixed_range=args.fixed_range)
        mem = fmt if target in ("membrane", "both") else None
        w = preset(fmt_name) if target in ("weights", "both") else None  # weights: nearest only
        model.set_formats(mem=mem, weight=w, count_saturation=True)
        r = evaluate(model, te)
        sat = {}
        for layer, c in enumerate(model.saturation, 1):
            sat[f"sat_high_l{layer}"] = c.counts["frac_high"]
            sat[f"sat_low_l{layer}"] = c.counts["frac_low"]
        mb = mem.bits if mem is not None else 32
        wb = w.bits if w is not None else 32
        results.append(dict(
            seed=args.seed, target=target, format=fmt_name,
            family="int" if fmt_name.startswith("int") else "float",
            bits=fmt.bits,
            rounding="stochastic" if (stochastic and mem is not None) else "nearest",
            accuracy=r.accuracy, spikes_per_sample=r.spikes_per_sample,
            synops_per_sample=r.synops_per_sample,
            state_kib=state_bits(cfg, mb) / 8192, weight_kib=weight_bits(cfg, wb) / 8192,
            **sat,
        ))
        print(f"s{args.seed} {target:9s} {fmt_name:6s} {results[-1]['rounding']:10s} acc={r.accuracy:.4f}")

    run("none", "fp32", False)
    for name in FLOATS + INTS:
        for sr in (False, True):
            run("membrane", name, sr)
        run("weights", name, False)
        for sr in (False, True):
            run("both", name, sr)

    out = RESULTS_DIR / f"ptq_s{args.seed}.csv"
    pd.DataFrame(results).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
