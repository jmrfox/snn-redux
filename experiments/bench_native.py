"""Experiment 3: real speed and memory with the GPU's native number types.

The other experiments *emulate* small formats (compute in fp32, then round),
which measures accuracy but not cost. Here the whole network actually runs in
fp32 / bf16 / fp16 to measure what the hardware gives us today: time per
simulated step and memory for the state of a large population.

    uv run python experiments/bench_native.py
"""

import time

import pandas as pd
import torch

from snn_redux import SNN, SNNConfig
from snn_redux.train import RESULTS_DIR, device


@torch.no_grad()
def bench(dtype, width, storage=None, batch=512, steps=25, reps=5):
    cfg = SNNConfig(sizes=(784, width, width, 10), num_steps=steps)
    model = SNN(cfg).to(device(), dtype)
    model.state_storage_dtype = storage
    x = torch.rand(batch, 784, device=device(), dtype=dtype)
    model(x)  # warm-up
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(reps):
        model(x)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / reps
    neurons = batch * (2 * width + 10)  # independent simulated neurons
    state_dtype = storage or dtype
    return dict(
        dtype=str(dtype).replace("torch.", ""),
        state_storage=str(state_dtype).replace("torch.", ""),
        width=width,
        neurons=neurons,
        ms_per_step=1000 * dt / steps,
        neuron_steps_per_sec=neurons * steps / dt,
        peak_mem_mib=torch.cuda.max_memory_allocated() / 2**20,
        state_mib=neurons * torch.finfo(state_dtype).bits / 8 / 2**20,
    )


def main():
    rows = []
    for width in (256, 1024, 4096):
        for dtype, storage in ((torch.float32, None), (torch.bfloat16, None), (torch.float16, None),
                               (torch.bfloat16, torch.float8_e4m3fn)):
            r = bench(dtype, width, storage)
            rows.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "bench_native.csv", index=False)


if __name__ == "__main__":
    main()
