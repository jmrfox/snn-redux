import torch

from snn_redux.compress import SavedStateCompressor, pack_bits, pack_int, unpack_bits, unpack_int


def test_bits_roundtrip_and_size():
    s = (torch.rand(3, 1001) > 0.7).float()
    packed, shape, dtype = pack_bits(s)
    assert packed.dtype == torch.uint8 and packed.numel() == (3 * 1001 + 7) // 8
    assert torch.equal(unpack_bits(packed, shape, dtype), s)


def test_int_roundtrip_error_and_size():
    x = torch.rand(1001) * 4 - 2
    for bits in (8, 4):
        p = pack_int(x, bits, -2.0, 2.0)
        assert p[0].numel() == (1001 if bits == 8 else 501)
        step = 4 / (2**bits - 1)
        assert (unpack_int(*p) - x).abs().max() <= step / 2 + 1e-6


def test_hooks_give_close_gradients():
    torch.manual_seed(0)
    # weights are Parameters (never compressed); saved activations lie inside [lo, hi]
    w = torch.nn.Parameter(torch.randn(64, 64) * 0.1)
    x = torch.rand(32, 64) * 2 - 1

    def run(comp):
        w.grad = None
        if comp is None:
            y = torch.sigmoid(x @ w)
        else:
            with comp.hooks():
                y = torch.sigmoid(x @ w)
        y.sum().backward()
        return w.grad.clone()

    ref = run(None)
    g8 = run(SavedStateCompressor("membrane", bits=8, lo=-1, hi=1, min_numel=1))
    assert torch.allclose(g8, ref, atol=0.05 * ref.abs().max())
