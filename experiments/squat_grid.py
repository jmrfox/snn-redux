"""Phase B: reproduce the SQUAT grid (arXiv 2404.19668) on Fashion-MNIST.

Grid: bits {8, 4, 2} x what is rounded {weights, state, both} x when
{post-training, during training}. "During training" here means fine-tuning the
full-precision network with the rounding active (SQUAT trains to convergence;
see docs/phase-b.md for the differences).

Three ways to place the membrane's levels are compared, because the choice
turns out to matter more than the bit count:

* ``minmax``  - SQUAT "uniform": 2**b even levels from the tensor's own min to max
* ``thr``     - SQUAT "threshold-centred": snnTorch's state_quant levels
* ``fixed``   - this project's fixed-point grid over -2..+2 (2**b - 1 levels)

Weights always use per-tensor symmetric uniform quantization (Brevitas' default).

    uv run python experiments/squat_grid.py --arch mlp|conv --seed 0
"""

import argparse

import pandas as pd
import torch

from snn_redux import evaluate, load_dataset, preset, train
from snn_redux.formats import LevelSet, UniformRange
from snn_redux.model import build
from snn_redux.train import RESULTS_DIR, device

BITS = (8, 4, 2)
SCHEMES = ("minmax", "thr", "fixed")


def state_format(scheme: str, bits: int):
    if scheme == "minmax":
        return UniformRange(bits, dynamic=True)
    if scheme == "thr":
        return LevelSet.snntorch(bits, uniform=False, threshold=1.0)
    return preset(f"int{bits}", fixed_range=2.0)


def baseline(arch, seed, tr, te, epochs):
    path = RESULTS_DIR / "ckpt" / (f"baseline_s{seed}.pt" if arch == "mlp" else f"{arch}_baseline_s{seed}.pt")
    torch.manual_seed(seed)
    model = build(arch).to(device())
    if path.exists():
        model.load_state_dict(torch.load(path))
    else:
        print(f"training fp32 {arch} baseline, seed {seed}")
        hist = train(model, tr, te, epochs=epochs, batch_size=256, seed=seed)
        torch.save(model.state_dict(), path)
        pd.DataFrame(hist).assign(seed=seed, arch=arch).to_csv(
            RESULTS_DIR / f"{arch}_baseline_history_s{seed}.csv", index=False)
    return model, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mlp", choices=["mlp", "conv"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10, help="baseline training epochs")
    ap.add_argument("--ft-epochs", type=int, default=3, help="fine-tuning epochs with rounding")
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()

    tr, te = load_dataset("fashion")
    model, base_path = baseline(args.arch, args.seed, tr, te, args.epochs)
    base_state = torch.load(base_path)
    out = RESULTS_DIR / f"squat_{args.arch}_s{args.seed}.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []

    def done(**key):
        return any(all(r.get(k) == v for k, v in key.items()) for r in rows)

    def record(**r):
        rows.append(dict(arch=args.arch, seed=args.seed, **r))
        pd.DataFrame(rows).to_csv(out, index=False)

    model.set_formats()
    if not done(stage="none"):
        record(stage="none", target="none", scheme="fp32", bits=32, accuracy=evaluate(model, te).accuracy)

    grid = []
    for bits in BITS:
        grid.append(("weights", "-", bits))
        for scheme in SCHEMES:
            grid += [("state", scheme, bits), ("both", scheme, bits)]

    for stage in ("ptq", "qat"):
        for target, scheme, bits in grid:
            key = dict(stage=stage, target=target, scheme=scheme, bits=bits)
            if done(**key):
                continue
            mem = state_format(scheme, bits) if target in ("state", "both") else None
            w = preset(f"int{bits}") if target in ("weights", "both") else None
            model.load_state_dict(base_state)
            model.set_formats(mem=mem, weight=w)
            before = evaluate(model, te).accuracy
            if stage == "qat":
                print(f"[{args.arch} s{args.seed}] fine-tune {target} {scheme} {bits}-bit (before {before:.4f})")
                train(model, tr, None, epochs=args.ft_epochs, lr=args.lr, batch_size=256, seed=args.seed)
            model.set_formats(mem=mem, weight=w, count_saturation=True)
            r = evaluate(model, te)
            sat = {}
            for layer, c in enumerate(model.saturation, 1):
                sat[f"sat_high_l{layer}"] = c.counts["frac_high"]
                sat[f"sat_low_l{layer}"] = c.counts["frac_low"]
            record(**key, acc_before=before, accuracy=r.accuracy, spikes_per_sample=r.spikes_per_sample, **sat)
            print(f"[{args.arch} s{args.seed}] {stage} {target:7s} {scheme:6s} {bits}-bit acc={r.accuracy:.4f}")


if __name__ == "__main__":
    main()
