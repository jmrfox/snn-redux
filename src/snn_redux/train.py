"""Data loading, training and evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import datasets

from .model import SNN

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Split:
    x: torch.Tensor  # [N, 784] in [0, 1], on device
    y: torch.Tensor

    def batches(self, batch_size: int, shuffle: bool = False, generator=None):
        n = len(self.y)
        idx = torch.randperm(n, device=self.y.device, generator=generator) if shuffle else torch.arange(n, device=self.y.device)
        for i in range(0, n, batch_size):
            j = idx[i : i + batch_size]
            yield self.x[j], self.y[j]


def load_dataset(name: str = "fashion", dev=None) -> tuple[Split, Split]:
    """Whole dataset as GPU tensors; small enough that this beats a DataLoader."""
    dev = dev or device()
    cls = {"fashion": datasets.FashionMNIST, "mnist": datasets.MNIST}[name]
    out = []
    for train in (True, False):
        ds = cls(DATA_DIR, train=train, download=True)
        x = ds.data.float().div(255).flatten(1).to(dev)
        out.append(Split(x, ds.targets.to(dev)))
    return out[0], out[1]


def spike_count_loss(spk: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy on output spike counts (rate decoding)."""
    return F.cross_entropy(spk.sum(0), y)


@dataclass
class EvalResult:
    accuracy: float
    spikes_per_sample: float  # all layers
    rate_per_neuron: float  # mean spikes per neuron per step
    synops_per_sample: float  # spike-driven synaptic additions (layers 2+)


@torch.no_grad()
def evaluate(model: SNN, data: Split, batch_size: int = 1000, num_steps: int | None = None) -> EvalResult:
    model.eval()
    T = num_steps or model.cfg.num_steps
    correct = 0
    spikes = None
    for x, y in data.batches(batch_size):
        spk, stats = model(x, num_steps=T)
        # ties (common at low precision) are broken randomly, not by lowest index
        counts = spk.sum(0) + 1e-3 * torch.rand_like(spk[0])
        correct += (counts.argmax(1) == y).sum().item()
        s = torch.tensor(stats.spikes)
        spikes = s if spikes is None else spikes + s
    n = len(data.y)
    per_layer = spikes / n
    fan_out = torch.tensor(model.fan_out(), dtype=torch.float)
    return EvalResult(
        accuracy=correct / n,
        spikes_per_sample=per_layer.sum().item(),
        rate_per_neuron=(per_layer.sum() / (model.num_neurons() * T)).item(),
        synops_per_sample=(per_layer * fan_out).sum().item(),
    )


def train(
    model: SNN,
    train_data: Split,
    test_data: Split | None = None,
    epochs: int = 10,
    lr: float = 1e-3,
    batch_size: int = 128,
    seed: int = 0,
    log=print,
) -> list[dict]:
    torch.manual_seed(seed)
    g = torch.Generator(device=train_data.y.device).manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = []
    for ep in range(epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, y in train_data.batches(batch_size, shuffle=True, generator=g):
            spk, _ = model(x)
            loss = spike_count_loss(spk, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        row = {"epoch": ep + 1, "loss": tot / nb, "secs": time.time() - t0}
        if test_data is not None:
            row["test_acc"] = evaluate(model, test_data).accuracy
        history.append(row)
        log("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    return history
