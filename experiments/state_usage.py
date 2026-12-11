"""Experiment 4: how much of the state space does the network actually use?

(a) Entropy of the membrane state. For each fixed-point width N, round the
    fp32 baseline's membrane values onto the N-bit grid and measure the entropy
    of the resulting value distribution: the average number of bits actually
    needed to describe a neuron's state (N is the most it could possibly be).
(b) Time steps. Compute is proportional to the number of simulated steps, so
    measure accuracy as the number of steps shrinks, at fp32 and at int4 state.

    uv run python experiments/state_usage.py
"""

import argparse

import pandas as pd
import torch

from snn_redux import SNN, SNNConfig, evaluate, load_dataset, preset
from snn_redux.train import RESULTS_DIR, device


def entropy_bits(values: torch.Tensor) -> float:
    _, counts = values.unique(return_counts=True)
    p = counts.float() / counts.sum()
    return float(-(p * p.log2()).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    seed = ap.parse_args().seed
    _, te = load_dataset("fashion")
    model = SNN(SNNConfig()).to(device())
    model.load_state_dict(torch.load(RESULTS_DIR / "ckpt" / f"baseline_s{seed}.pt"))

    rows = []
    for bits in (2, 3, 4, 5, 6, 8):
        fmt = preset(f"int{bits}")
        model.set_formats(mem=fmt)
        model.record_mem = True
        with torch.no_grad():
            model(te.x[:2000])
        model.record_mem = False
        for layer, trace in enumerate(model.mem_trace, 1):
            m = torch.stack(trace)
            rows.append(dict(bits=bits, layer=layer, entropy_bits=entropy_bits(m),
                             distinct_values=int(m.unique().numel())))
        model.mem_trace = []
    ent = pd.DataFrame(rows).assign(seed=seed)
    ent.to_csv(RESULTS_DIR / f"state_entropy_s{seed}.csv", index=False)
    print(ent.pivot(index="bits", columns="layer", values="entropy_bits").round(2).to_string())

    rows = []
    for fmt_name in ("fp32", "int4"):
        model.set_formats(mem=preset(fmt_name))
        for T in (1, 2, 3, 5, 8, 12, 16, 25, 40):
            r = evaluate(model, te, num_steps=T)
            rows.append(dict(seed=seed, membrane=fmt_name, steps=T, accuracy=r.accuracy, synops_per_sample=r.synops_per_sample))
            print(f"{fmt_name} T={T:2d} acc={r.accuracy:.4f}")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / f"timesteps_s{seed}.csv", index=False)


if __name__ == "__main__":
    main()
