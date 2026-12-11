"""Emulated low-precision number formats.

Every format is a callable ``fmt(x) -> x_q`` that rounds a float32 tensor to the
nearest value representable in the target format, while keeping the tensor in
float32 so the rest of PyTorch keeps working. Gradients pass straight through
the rounding (straight-through estimator), so the same objects can be used for
post-training evaluation and for quantization-aware training.

Two families are provided:

* ``MiniFloat(exp_bits, man_bits)``: sign + exponent + mantissa, like IEEE
  floats. Covers fp32/fp16/bf16/fp8 and anything smaller (e.g. 4-bit e2m1).
* ``FixedPoint(bits, max_value)``: evenly spaced signed integers times a scale,
  i.e. what an integer register in digital neuromorphic hardware stores.

Both support round-to-nearest (default) or stochastic rounding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def _ste(x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Forward value ``q``, gradient of identity."""
    return x + (q - x).detach()


def _round(v: torch.Tensor, stochastic: bool) -> torch.Tensor:
    if stochastic:
        return torch.floor(v + torch.rand_like(v))
    return torch.round(v)  # round-half-to-even, as IEEE does


class NumberFormat:
    name: str = "?"
    bits: int = 32
    max_value: float = math.inf

    def quantize(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            q = self.quantize(x.detach().float()).to(x.dtype)
        return _ste(x, q)

    def __repr__(self) -> str:
        return self.name


class FullPrecision(NumberFormat):
    name = "fp32"
    bits = 32

    def __call__(self, x):
        return x


@dataclass(repr=False)
class MiniFloat(NumberFormat):
    """Float with ``exp_bits`` exponent bits and ``man_bits`` mantissa bits.

    Subnormals are supported; values beyond the largest finite number saturate
    (no inf/nan). By default the top exponent code is reserved for inf/nan as
    in IEEE; pass ``ieee=False`` to use it for finite values instead (as the
    OCP "fn" fp8/fp6/fp4 formats do), or ``max_value`` to pin the exact limit.
    """

    exp_bits: int
    man_bits: int
    stochastic: bool = False
    ieee: bool = True
    max_override: float | None = None

    def __post_init__(self):
        bias = 2 ** (self.exp_bits - 1) - 1
        self.emin = 1 - bias
        self.emax = (2**self.exp_bits - (2 if self.ieee else 1)) - bias
        self.max_value = self.max_override or 2.0**self.emax * (2 - 2.0**-self.man_bits)
        self.bits = 1 + self.exp_bits + self.man_bits
        self.name = f"e{self.exp_bits}m{self.man_bits}" + ("-sr" if self.stochastic else "")

    def quantize(self, x):
        a = x.abs()
        _, e = torch.frexp(a)  # a = m * 2**e, m in [0.5, 1)  =>  floor(log2 a) = e - 1
        e = torch.clamp(e - 1, min=self.emin)  # subnormals share the smallest exponent
        step = torch.exp2((e - self.man_bits).to(x.dtype))
        q = _round(a / step, self.stochastic) * step
        return torch.sign(x) * q.clamp(max=self.max_value)


@dataclass(repr=False)
class FixedPoint(NumberFormat):
    """Signed ``bits``-bit integer grid covering ``[-max_value, max_value]``."""

    bits: int
    max_value: float = 2.0
    stochastic: bool = False

    def __post_init__(self):
        self.levels = 2 ** (self.bits - 1) - 1  # symmetric: -L..L
        self.step = self.max_value / self.levels
        self.name = f"int{self.bits}" + ("-sr" if self.stochastic else "")

    def quantize(self, x):
        q = _round(x / self.step, self.stochastic).clamp(-self.levels, self.levels)
        return q * self.step


class Scaled(NumberFormat):
    """Per-tensor scaling: maps max|x| onto the format's largest value first.

    This is how weights are normally stored in low precision (fp8 training,
    int8 inference): the format provides the *shape* of the grid, the scale
    places it over the weights' actual range.
    """

    def __init__(self, inner: NumberFormat):
        self.inner = inner
        self.bits = inner.bits
        self.name = inner.name

    def quantize(self, x):
        s = x.abs().amax().clamp(min=1e-12) / self.inner.max_value
        return self.inner.quantize(x / s) * s


# Convenient presets -----------------------------------------------------------

FP32 = FullPrecision()


def preset(name: str, stochastic: bool = False, fixed_range: float = 2.0) -> NumberFormat:
    """Build a format from a short name: fp32, fp16, bf16, e4m3, e5m2, e3m2,
    e2m3, e2m1, eXmY, or intN (fixed point over +/- ``fixed_range``)."""
    name = name.lower()
    if name == "fp32":
        return FP32
    if name == "fp16":
        return MiniFloat(5, 10, stochastic)
    if name == "bf16":
        return MiniFloat(8, 7, stochastic)
    if name == "e4m3":  # OCP fp8 e4m3fn: max 448
        return MiniFloat(4, 3, stochastic, ieee=False, max_override=448.0)
    if name == "e5m2":
        return MiniFloat(5, 2, stochastic)
    if name.startswith("e") and "m" in name:  # small OCP-style formats, no inf/nan
        e, m = name[1:].split("m")
        return MiniFloat(int(e), int(m), stochastic, ieee=False)
    if name.startswith("int"):
        return FixedPoint(int(name[3:]), fixed_range, stochastic)
    raise ValueError(f"unknown format {name!r}")


class SaturationCounter(NumberFormat):
    """Wraps a format and counts values that fall outside its range.

    ``high`` counts values above the largest representable number (true
    overflow: the membrane wanted to keep charging but hit the ceiling);
    ``low`` counts values below the most negative one (the membrane is held at
    a floor). Counts stay on the GPU until read, to avoid a sync every step.
    """

    def __init__(self, inner: NumberFormat):
        self.inner = inner
        self.bits, self.name, self.max_value = inner.bits, inner.name, inner.max_value
        self.min_value = getattr(inner, "min_value", -inner.max_value)
        self.reset()

    def reset(self):
        self._n = self._hi = self._lo = 0

    def quantize(self, x):
        self._n += x.numel()
        self._hi = self._hi + (x > self.max_value).sum()
        self._lo = self._lo + (x < self.min_value).sum()
        return self.inner.quantize(x)

    @property
    def counts(self) -> dict:
        f = lambda v: float(v) / max(self._n, 1)  # noqa: E731
        return {"values": self._n, "frac_high": f(self._hi), "frac_low": f(self._lo)}


class LevelSet(NumberFormat):
    """Round to the nearest of an explicit, sorted list of levels.

    Covers non-uniform schemes such as snnTorch's threshold-centred
    ``state_quant`` levels (use ``LevelSet.snntorch(bits)``). Uses a sorted
    search, not snnTorch's all-pairs comparison, so memory stays O(N).
    """

    def __init__(self, levels, name: str = "levels", bits: int | None = None):
        lv = torch.as_tensor(levels, dtype=torch.float32).unique().sort().values
        self.levels = lv
        self.bits = bits if bits is not None else math.ceil(math.log2(len(lv)))
        self.name = name
        self.min_value, self.max_value = lv[0].item(), lv[-1].item()

    def quantize(self, x):
        lv = self.levels.to(x.device, x.dtype)
        i = torch.searchsorted(lv, x.contiguous()).clamp(1, len(lv) - 1)
        lo, hi = lv[i - 1], lv[i]
        return torch.where((x - lo) <= (hi - x), lo, hi)

    @classmethod
    def snntorch(cls, bits: int, uniform: bool = False, threshold: float = 1.0, **kw):
        """The exact levels snnTorch's ``state_quant`` uses (SQUAT's quantizer)."""
        from snntorch.functional import quant

        f = quant.state_quant(num_bits=bits, uniform=uniform, threshold=threshold, **kw)
        levels = f.__closure__[0].cell_contents
        return cls(levels, name=f"snn{'u' if uniform else 'x'}{bits}", bits=bits)


class UniformRange(NumberFormat):
    """2**bits evenly spaced levels over [lo, hi] (asymmetric allowed).

    With ``dynamic=True`` the range is the tensor's own min..max at every call,
    which is SQUAT's "uniform" state quantizer.
    """

    def __init__(self, bits: int, lo: float = -2.0, hi: float = 2.0, dynamic: bool = False,
                 stochastic: bool = False):
        self.bits, self.lo, self.hi, self.dynamic, self.stochastic = bits, lo, hi, dynamic, stochastic
        self.min_value, self.max_value = (-math.inf, math.inf) if dynamic else (lo, hi)
        self.name = f"u{bits}" + ("-minmax" if dynamic else f"[{lo:g},{hi:g}]") + ("-sr" if stochastic else "")

    def quantize(self, x):
        lo, hi = (x.amin(), x.amax()) if self.dynamic else (self.lo, self.hi)
        step = (hi - lo) / (2**self.bits - 1)
        if self.dynamic:
            step = torch.clamp(step, min=1e-12)
        k = _round((x - lo) / step, self.stochastic).clamp(0, 2**self.bits - 1)
        return lo + k * step
