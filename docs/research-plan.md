# Research plan

**Question (from the README):** can a spiking network do the same computation
with much lower-resolution state than the usual continuous (32-bit float)
variables? If so, it would be cheaper to run, and many more neurons could be
simulated with the same memory.

## What "resources" and "state space" mean here

| Quantity | What it is | How we measure it |
|---|---|---|
| State memory | the numbers each neuron carries from one time step to the next (for a leaky integrate-and-fire (LIF) neuron: its membrane voltage) | neurons x bits per membrane value |
| Parameter memory | synaptic weights | weights x bits per weight |
| Compute | arithmetic per simulated step | spike-driven synaptic additions ("synops"), and real time per step on the GPU |
| State space | how many distinct values a neuron's state can take | 2^bits per neuron; also the number of values the trained network actually uses |

## Approaches, roughly in order of how directly they test the README's question

1. **Number format of the membrane state** (main axis). Floats with fewer
   exponent and mantissa bits (fp16, bf16, fp8, fp6, fp4), and fixed-point
   integers (int8 down to int2). Two ways to round: to the nearest value, or
   stochastically (randomly, with odds set by how close the value is to each
   neighbour, so it is right on average).
2. **Number format of the weights.** The same formats, with one scale factor per
   layer (standard practice).
3. **When the reduced precision is introduced:** after training (post-training
   quantization, the cheapest option) or during training, so the network
   adapts (quantization-aware training).
4. **Hardware-friendly dynamics.** Choose the leak factor beta = 1 - 2^-k so the
   decay is a bit shift, not a multiplication; compare resetting to zero with
   resetting by subtraction; put a floor on the membrane voltage.
5. **Fewer time steps.** Compute grows linearly with the number of steps. How
   few steps keep the accuracy?
6. **Sparser activity.** Penalise spike counts during training so fewer
   synaptic events happen.
7. **Measuring the state space that's actually used.** Record the fp32
   membrane values and compute their entropy (the information they actually
   carry, in bits). If a 32-bit state carries only around 3 bits of information,
   that directly supports the README's claim.
8. **Tasks where memory over time matters.** Fashion-MNIST shows a still
   image, so the state only needs to hold information over a short time. A task
   that unfolds over time (for example Spiking Heidelberg Digits, spoken digits
   recorded as spike trains) is a harder test of whether low-precision state
   can remember things.

## Experiments implemented

| Script | What it does |
|---|---|
| `experiments/ptq.py` | trains the fp32 baseline, then evaluates it with membrane state, weights, or both rounded to each format |
| `experiments/qat.py` | fine-tunes the baseline with the rounding active during training |
| `experiments/bench_native.py` | real speed and memory using the GPU's native fp32, bf16 and fp16 |
| `experiments/plot.py` | figures in `results/` |

## Setup

* Network: 784 -> 256 -> 256 -> 10, all LIF neurons (snntorch `Leaky`),
  beta = 0.9, threshold 1, reset by subtraction, 25 time steps, the image
  given as a constant input current at every step, and the class read out
  from the output spike counts.
* Emulation: formats are simulated by computing in fp32 and rounding each
  stored value to the target format (`src/snn_redux/formats.py`). Tests confirm
  this emulation matches PyTorch's real fp16, bf16 and fp8 types exactly.
  This measures accuracy, not speed; speed comes from `bench_native.py`.
