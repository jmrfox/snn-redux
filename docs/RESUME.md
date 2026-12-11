# Resume notes (work paused 11 December 2026)

Work was paused at the person's request partway through **Phase A** of the
approved six-phase plan (decision D-2; the plan is in the Pane Session folder,
`plans/development-plan.html`). All runs were stopped on purpose; nothing is
running. Everything is on the local branch `research/reduced-precision`
(not pushed).

## What finished

All on Fashion-MNIST, fully connected network 784-256-256-10, 25 time steps.

| Piece | Seeds done | Files |
|---|---|---|
| Full-precision baseline networks | 0, 1, 2 | `results/ckpt/baseline_s{0,1,2}.pt` (not in git), `results/baseline_history_s0.csv`, `_s1`, `_s2` |
| Precision sweep without retraining (11 float formats, 6 fixed-point formats; membrane, weights, both; with overflow counts) | 0, 1, 2 | `results/ptq_s{0,1,2}.csv` |
| State usage (entropy) and time-step sweep | 0, 1, 2 | `results/state_entropy_s*.csv`, `results/timesteps_s*.csv` |
| Fine-tuning with rounding in place | seed 0: 13 of 20 | `results/qat_s0.csv` |
| Charts and summary (3-seed mean with lowest-to-highest bars) | | `results/*.png`, `results/summary_fashion_mlp.csv`, `results/saturation_summary.csv` |

Headline so far (mean of 3 seeds, no retraining): full precision 87.98%;
4-bit fixed-point membrane 87.56% (seeds range 87.35 to 87.89%); 8-bit
membrane and weights 87.88%; 3-bit membrane 77.04% with round-to-nearest and
84.44% with stochastic rounding. Membrane overflow (hitting the ceiling) is rare:
about 3.7% of layer-1 updates, about 0% in layers 2 and 3.

**Check on resume:** the 2-bit stochastic-rounding membrane result is almost
identical across the three seeds (66.86 to 66.91%), which is suspiciously tight
for three different networks. Look at whether something makes it independent
of the trained weights before relying on it.

## What was cut off

1. **Seed 0 fine-tuning**: 13 of 20 runs done. Missing: `both` target for
   e1m1 stochastic, int4 (nearest, stochastic), int3 (both), int2 (both).
   The 13 finished rows came from the first version of the script, so they have
   no overflow counts and their fine-tuned networks were not saved.
2. **Seed 1 and seed 2 fine-tuning**: 0 of 20 each. Both were stopped in their
   first run (membrane e2m1 nearest, epoch 2 of 3); nothing was saved.
3. **Speed test** (`experiments/bench_native.py`): it ran to completion, but
   while three training runs shared the GPU, so its **timings are invalid**.
   Kept as `results/bench_native_contended.csv` (flagged) and
   `results/logs/bench_contended.log`. Its memory columns are still usable.
   The crash it had before is fixed.

## Restart commands

Run from the repository root. The fine-tuning script skips runs already in
its results file, so these continue where they stopped.

```bash
# 1. Finish fine-tuning (seeds can run in parallel; this small network is
#    limited by Python, not the GPU)
uv run python experiments/qat.py --seed 0 --formats e2m1 e1m1 int4 int3 int2
uv run python experiments/qat.py --seed 1 --formats e2m1 e1m1 int4 int3 int2
uv run python experiments/qat.py --seed 2 --formats e2m1 e1m1 int4 int3 int2

# 2. Speed test: only when NOTHING else is using the GPU
uv run python experiments/bench_native.py > results/logs/bench.log

# 3. Redraw charts and the summary table from all seeds
uv run python experiments/plot.py

# Tests (19)
uv run pytest -q
```

Do not run step 2 while training: the timings would be wrong again. Do not
create the `results/logs/` folder from two scripts at once; it already exists now.

Then finish Phase A: commit, and report (phase A summary: spread across seeds,
overflow counts, speed results).

## Written but not yet run

| Phase | Code | State |
|---|---|---|
| B (SQUAT grid) | `experiments/squat_grid.py`; `ConvSNN` in `src/snn_redux/model.py`; `LevelSet` and `UniformRange` in `src/snn_redux/formats.py` | Tested (unit tests pass; the conv network runs). Never run as an experiment. Run per network and seed: `uv run python experiments/squat_grid.py --arch mlp --seed 0` and `--arch conv` (the conv baseline trains first, 10 epochs). |
| C (training memory) | `src/snn_redux/compress.py`: real 1-bit spike packing and 8/4-bit membrane packing, plugged into autograd's saved-tensor hooks | Unit-tested only. Not yet wired into the model, and no measurement script yet. |

Reference notes gathered for Phase B (from reading the papers):

* SQUAT (arXiv 2404.19668), Fashion-MNIST: a conv network 16C5-MP2-64C5-MP2-1024FC10
  with batch norm, 25 steps, accuracies averaged over 3 trials, full precision
  90.87%. Its "uniform" state quantizer spreads levels from each pass's own
  minimum to maximum; its better "threshold-centred" one is snnTorch's
  `state_quant`. 4-bit state without retraining: 68.72% uniform, 89.78%
  threshold-centred. Learning rate, batch size, beta and the threshold are not stated.
* MINT (arXiv 2305.09850): one learned scale shared by weights and membrane, leak
  of 0.5 done as a bit shift, 2-bit weights and membrane within about 1 point of
  full precision on CIFAR-10. It reports no Fashion-MNIST results, so it is a
  reference point, not a like-for-like comparison.

## Known quirks worth remembering

* snnTorch returns spikes as 32-bit floats, which silently turned a 16-bit
  membrane back into 32-bit. `src/snn_redux/model.py` casts them back (covered by a test).
* snnTorch's default threshold-centred 4-bit levels crowd several levels between 0.99
  and 1.0 (one level appears twice) and span only -1 to 1.2.
* Evaluating the same network twice can differ by up to about 1 point (random
  tie-breaking between equal spike counts, stochastic rounding). Compare means over seeds.
