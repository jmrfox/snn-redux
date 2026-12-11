"""snn-redux: reduced-precision spiking neural networks."""

from .formats import FP32, FixedPoint, MiniFloat, NumberFormat, Scaled, preset
from .model import SNN, SNNConfig
from .train import evaluate, load_dataset, train


def main() -> None:
    print("snn-redux: see experiments/ for runnable studies.")
