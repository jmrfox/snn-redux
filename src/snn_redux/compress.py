"""Real (not emulated) compact storage of tensors.

Two uses:

* ``pack_bits`` / ``pack_int`` store spikes at 1 bit and membranes at 8 or 4 bits
  per value in actual uint8 memory (two 4-bit values per byte).
* ``SavedStateCompressor`` plugs those into autograd's saved-tensor hooks, so the
  values training keeps for the backward pass (one per neuron per time step per
  example) are held compressed and only expanded when the gradient needs them.
"""

from __future__ import annotations

import math

import torch

_BIT_WEIGHTS = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)


def pack_bits(t: torch.Tensor):
    """0/1 tensor -> uint8 with 8 values per byte."""
    flat = t.reshape(-1).to(torch.uint8)
    pad = (-flat.numel()) % 8
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    w = _BIT_WEIGHTS.to(t.device)
    return (flat.view(-1, 8) * w).sum(1, dtype=torch.uint8), t.shape, t.dtype


def unpack_bits(packed, shape, dtype):
    w = _BIT_WEIGHTS.to(packed.device)
    bits = (packed.unsqueeze(1) & w).ne(0)
    return bits.reshape(-1)[: math.prod(shape)].reshape(shape).to(dtype)


def pack_int(t: torch.Tensor, bits: int, lo: float, hi: float):
    """Uniform ``bits``-bit codes over [lo, hi] (clipped), as uint8; 4-bit codes are
    packed two per byte. Returns everything needed to unpack."""
    levels = 2**bits - 1
    step = (hi - lo) / levels
    codes = torch.round((t.float() - lo) / step).clamp_(0, levels).to(torch.uint8).reshape(-1)
    if bits == 4:
        if codes.numel() % 2:
            codes = torch.cat([codes, codes.new_zeros(1)])
        codes = codes[0::2] | (codes[1::2] << 4)
    elif bits != 8:
        raise ValueError("pack_int supports 8 or 4 bits")
    return codes, bits, lo, step, t.shape, t.dtype


def unpack_int(codes, bits, lo, step, shape, dtype):
    if bits == 4:
        codes = torch.stack([codes & 0x0F, codes >> 4], 1).reshape(-1)
    n = math.prod(shape)
    return (codes[:n].to(torch.float32) * step + lo).reshape(shape).to(dtype)


class SavedStateCompressor:
    """Saved-tensor hooks that store membranes at ``bits`` and spikes at 1 bit.

    ``mode="membrane"``: a value is stored as ``bits``-bit codes over [lo, hi]
    (around the threshold; the surrogate gradient is ~0 outside it), or kept
    as-is when ``bits`` is None or 32.
    ``mode="spikes"``: values are known to be 0/1 and stored at 1 bit each.
    Anything that is not a large floating-point tensor is passed through.
    """

    def __init__(self, mode: str, bits: int | None = None, lo: float = -2.0, hi: float = 2.0,
                 min_numel: int = 4096):
        self.mode, self.bits, self.lo, self.hi, self.min_numel = mode, bits, lo, hi, min_numel

    def hooks(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)

    def pack(self, t):
        if not t.is_floating_point() or t.numel() < self.min_numel or isinstance(t, torch.nn.Parameter):
            return ("raw", t)
        if self.mode == "spikes":
            return ("bits", pack_bits(t))
        if self.bits in (8, 4):
            return ("int", pack_int(t, self.bits, self.lo, self.hi))
        if self.bits == 16:
            return ("cast", (t.to(torch.bfloat16), t.dtype))
        return ("raw", t)

    @staticmethod
    def unpack(p):
        kind, v = p
        if kind == "raw":
            return v
        if kind == "bits":
            return unpack_bits(*v)
        if kind == "int":
            return unpack_int(*v)
        return v[0].to(v[1])
