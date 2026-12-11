"""A feed-forward leaky integrate-and-fire network with pluggable precision.

Two places hold numbers that would have to be stored on real hardware:

* the **membrane potential** of every neuron (state; carried across time steps)
* the **synaptic weights** (parameters)

Each can be given its own ``NumberFormat``. The formats can be swapped at any
time (``set_formats``), so one trained network can be evaluated at many
precisions, or a network can be trained with the format in the loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import snntorch as snn
import torch
import torch.nn as nn
import torch.nn.functional as F
from snntorch import surrogate

from .formats import NumberFormat, SaturationCounter, Scaled


class QLinear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_fmt: NumberFormat | None = None

    def forward(self, x):
        w, b = self.weight, self.bias
        if self.weight_fmt is not None:
            w = self.weight_fmt(w)
            b = self.weight_fmt(b) if b is not None else None
        # snntorch emits spikes as float32 even when the network runs in fp16/bf16
        return F.linear(x.to(w.dtype), w, b)


class QConv2d(nn.Conv2d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_fmt: NumberFormat | None = None

    def forward(self, x):
        w, b = self.weight, self.bias
        if self.weight_fmt is not None:
            w = self.weight_fmt(w)
            b = self.weight_fmt(b) if b is not None else None
        return self._conv_forward(x.to(w.dtype), w, b)


@dataclass
class SNNConfig:
    sizes: tuple[int, ...] = (784, 256, 256, 10)
    beta: float = 0.9  # membrane decay per step
    threshold: float = 1.0
    num_steps: int = 25
    reset: str = "subtract"
    surrogate_slope: float = 25.0


@dataclass
class RunStats:
    """Activity measured during a forward pass (summed over batch and time)."""

    spikes: list[float] = field(default_factory=list)  # per layer
    neurons: list[int] = field(default_factory=list)  # per layer


class SNN(nn.Module):
    def __init__(self, cfg: SNNConfig = SNNConfig()):
        super().__init__()
        self.cfg = cfg
        fs = surrogate.fast_sigmoid(slope=cfg.surrogate_slope)

        # snntorch's surrogates return float32 spikes; the reset (mem - spk*thr)
        # would then silently promote a fp16/bf16 membrane back to float32.
        def grad(x):
            return fs(x).to(x.dtype)

        self.fcs = nn.ModuleList(QLinear(i, o) for i, o in zip(cfg.sizes[:-1], cfg.sizes[1:]))
        self.lifs = nn.ModuleList(
            snn.Leaky(
                beta=cfg.beta,
                threshold=cfg.threshold,
                spike_grad=grad,
                reset_mechanism=cfg.reset,
            )
            for _ in self.fcs
        )
        self.mem_fmt: NumberFormat | None = None
        self.weight_fmt: NumberFormat | None = None
        self.record_mem = False
        self.mem_trace: list[list[torch.Tensor]] = []
        # If set (e.g. torch.float8_e4m3fn), membranes are *stored* in this dtype
        # between steps and widened to the compute dtype only to be updated.
        self.state_storage_dtype: torch.dtype | None = None
        self.flatten_input = True

    def set_formats(self, mem: NumberFormat | None = None, weight: NumberFormat | None = None,
                    count_saturation: bool = False):
        """``None`` (or fp32) means full precision.

        With ``count_saturation``, each layer's membrane format is wrapped in a
        ``SaturationCounter``; read them from ``self.saturation``.
        """
        mem = None if mem is None or mem.bits >= 32 else mem
        weight = None if weight is None or weight.bits >= 32 else weight
        self.mem_fmt, self.weight_fmt = mem, weight
        self.saturation: list[SaturationCounter] = []
        for lif in self.lifs:
            q = mem
            if mem is not None and count_saturation:
                q = SaturationCounter(mem)
                self.saturation.append(q)
            lif.state_quant = q if q is not None else False
        for mod in self.modules():
            if isinstance(mod, (QLinear, QConv2d)):
                # weights are stored with a per-tensor scale, as in real low-precision deployments
                mod.weight_fmt = Scaled(weight) if weight is not None else None

    def forward(self, x: torch.Tensor, num_steps: int | None = None):
        """``x``: [batch, features] presented as a constant input current at every step.

        Returns output spikes [time, batch, classes] and activity statistics.
        """
        T = num_steps or self.cfg.num_steps
        if self.flatten_input:
            x = x.flatten(1)
        mems = [None] * len(self.fcs)
        spike_totals = [x.new_zeros(()) for _ in self.fcs]
        out = []
        self.mem_trace = [[] for _ in self.fcs] if self.record_mem else []
        first_cur = self.fcs[0](x)  # input is static, so layer-1 current is the same every step
        for _ in range(T):
            cur = first_cur
            for i, (fc, lif) in enumerate(zip(self.fcs, self.lifs)):
                if i > 0:
                    cur = fc(cur)
                if mems[i] is None:
                    mems[i] = torch.zeros_like(cur)
                spk, mem = lif(cur, mems[i].to(cur.dtype))
                mems[i] = mem if self.state_storage_dtype is None else mem.to(self.state_storage_dtype)
                spike_totals[i] = spike_totals[i] + spk.detach().sum()
                if self.record_mem:
                    self.mem_trace[i].append(mems[i].detach())
                cur = spk
            out.append(spk)
        stats = RunStats(
            spikes=[s.item() for s in spike_totals],
            neurons=[m[0].numel() for m in mems],
        )
        return torch.stack(out), stats


    # --- accounting -------------------------------------------------------------
    def fan_out(self) -> list[int]:
        """Synapses each spike of layer i drives in layer i+1 (0 for the output)."""
        return list(self.cfg.sizes[2:]) + [0]

    def num_neurons(self) -> int:
        return sum(self.cfg.sizes[1:])

    def num_weights(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters()
                   if n.startswith("fcs.") and (n.endswith("weight") or n.endswith("bias")))


class ConvSNN(SNN):
    """SQUAT's Fashion-MNIST network: 16C5-MP2-64C5-MP2-1024FC10, batch norm on
    the convolutions, a LIF layer after each stage (arXiv 2404.19668)."""

    def __init__(self, cfg: SNNConfig = SNNConfig(sizes=(784, 2304, 1024, 10))):
        super().__init__(cfg)
        self.flatten_input = False
        self.fcs = nn.ModuleList([
            nn.Sequential(QConv2d(1, 16, 5), nn.BatchNorm2d(16), nn.MaxPool2d(2)),   # 28->24->12
            nn.Sequential(QConv2d(16, 64, 5), nn.BatchNorm2d(64), nn.MaxPool2d(2)),  # 12->8->4
            nn.Sequential(nn.Flatten(), QLinear(1024, 10)),
        ])

    def forward(self, x, num_steps=None):
        return super().forward(x.view(-1, 1, 28, 28), num_steps)

    def fan_out(self):
        # a spike in a pooled map feeds 64 channels x 5x5 kernel positions; then 10 outputs
        return [64 * 25, 10, 0]

    def num_neurons(self):
        return 16 * 12 * 12 + 64 * 4 * 4 + 10

    def num_weights(self):
        return sum(m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)
                   for m in self.modules() if isinstance(m, (QLinear, QConv2d)))


def build(arch: str = "mlp") -> SNN:
    return {"mlp": SNN, "conv": ConvSNN}[arch]()


def state_bits(cfg: SNNConfig, mem_bits: int) -> int:
    """Bits needed to hold the network's dynamic state (one membrane per neuron)."""
    return sum(cfg.sizes[1:]) * mem_bits


def weight_bits(cfg: SNNConfig, w_bits: int) -> int:
    n = sum(i * o + o for i, o in zip(cfg.sizes[:-1], cfg.sizes[1:]))
    return n * w_bits
