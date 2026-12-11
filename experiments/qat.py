"""Experiment 2: quantization-aware fine-tuning.

Starting from the fp32 baseline (experiments/ptq.py must have run first),
fine-tune with the reduced-precision format active during training, so the
network can adapt to it. Compares against the post-training numbers.

    uv run python experiments/qat.py [--seed 0] [--epochs 3] [--formats int4 e2m1 ...]
"""

import argparse

import pandas as pd
import torch

from snn_redux import SNN, SNNConfig, evaluate, load_dataset, preset, train
from snn_redux.model import state_bits, weight_bits
from snn_redux.train import RESULTS_DIR, device

DEFAULT = ["e4m3", "e3m2", "e2m1", "e1m1", "int8", "int6", "int4", "int3", "int2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--formats", nargs="*", default=DEFAULT)
    ap.add_argument("--targets", nargs="*", default=["membrane", "both"])
    ap.add_argument("--fixed-range", type=float, default=2.0)
    args = ap.parse_args()

    tr, te = load_dataset("fashion")
    cfg = SNNConfig()
    base_state = torch.load(RESULTS_DIR / "ckpt" / f"baseline_s{args.seed}.pt")
    out_path = RESULTS_DIR / f"qat_s{args.seed}.csv"
    done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
    rows = done.to_dict("records")

    for target in args.targets:
        for name in args.formats:
            for sr in (False, True):
                key = dict(seed=args.seed, target=target, format=name, rounding="stochastic" if sr else "nearest")
                if any(all(r[k] == v for k, v in key.items()) for r in rows):
                    continue
                fmt = preset(name, stochastic=sr, fixed_range=args.fixed_range)
                w = preset(name) if target == "both" else None
                model = SNN(cfg).to(device())
                model.load_state_dict(base_state)
                model.set_formats(mem=fmt, weight=w)
                before = evaluate(model, te).accuracy
                print(f"[{target} {name} {key['rounding']}] before fine-tune acc={before:.4f}")
                train(model, tr, te, epochs=args.epochs, lr=args.lr, batch_size=256, seed=args.seed)
                tag = f"qat_s{args.seed}_{target}_{name}_{key['rounding']}"
                torch.save(model.state_dict(), RESULTS_DIR / "ckpt" / f"{tag}.pt")
                model.set_formats(mem=fmt, weight=w, count_saturation=True)
                r = evaluate(model, te)
                sat = {}
                for layer, c in enumerate(model.saturation, 1):
                    sat[f"sat_high_l{layer}"] = c.counts["frac_high"]
                    sat[f"sat_low_l{layer}"] = c.counts["frac_low"]
                rows.append(
                    dict(
                        **key,
                        bits=fmt.bits,
                        family="int" if name.startswith("int") else "float",
                        acc_before=before,
                        accuracy=r.accuracy,
                        spikes_per_sample=r.spikes_per_sample,
                        synops_per_sample=r.synops_per_sample,
                        state_kib=state_bits(cfg, fmt.bits) / 8192,
                        weight_kib=weight_bits(cfg, w.bits if w else 32) / 8192,
                        **sat,
                    )
                )
                pd.DataFrame(rows).to_csv(out_path, index=False)  # save as we go
                print(f"  -> after acc={r.accuracy:.4f}")


if __name__ == "__main__":
    main()
