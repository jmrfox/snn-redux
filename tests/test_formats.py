import pytest
import torch

from snn_redux.formats import FixedPoint, MiniFloat, Scaled, preset


@pytest.mark.parametrize(
    "name,dtype",
    [
        ("fp16", torch.float16),
        ("bf16", torch.bfloat16),
        ("e4m3", torch.float8_e4m3fn),
        ("e5m2", torch.float8_e5m2),
    ],
)
def test_minifloat_matches_native_cast(name, dtype):
    """Emulation must agree bit-for-bit with PyTorch's real dtypes in range."""
    fmt = preset(name)
    g = torch.Generator().manual_seed(0)
    # magnitudes spanning subnormal to near-max of every format
    x = torch.randn(200_000, generator=g) * torch.exp2(torch.randint(-20, 8, (200_000,), generator=g).float())
    x = x.clamp(-fmt.max_value, fmt.max_value)
    ref = x.to(dtype).float()
    assert torch.equal(fmt(x), ref)


def test_minifloat_saturates_and_keeps_zero():
    fmt = MiniFloat(2, 1, ieee=False)  # e2m1 (fp4): values 0, .5, 1, 1.5, 2, 3, 4, 6
    assert fmt.max_value == 6.0
    x = torch.tensor([0.0, 0.2, 0.3, 1.2, 2.6, 100.0, -100.0])
    assert fmt(x).tolist() == [0.0, 0.0, 0.5, 1.0, 3.0, 6.0, -6.0]


def test_fixed_point_grid():
    fmt = FixedPoint(3, max_value=1.5)  # levels -3..3, step 0.5
    x = torch.tensor([-9.0, -0.3, 0.2, 0.26, 1.4, 9.0])
    assert fmt(x).tolist() == [-1.5, -0.5, 0.0, 0.5, 1.5, 1.5]


def test_stochastic_rounding_is_unbiased():
    fmt = FixedPoint(4, max_value=7.0, stochastic=True)  # step 1
    x = torch.full((200_000,), 2.3)
    q = fmt(x)
    assert set(q.unique().tolist()) == {2.0, 3.0}
    assert abs(q.mean().item() - 2.3) < 0.01


def test_straight_through_gradient():
    x = torch.tensor([0.37, -1.2], requires_grad=True)
    preset("int4")(x).sum().backward()
    assert x.grad.tolist() == [1.0, 1.0]


def test_scaled_uses_full_range():
    w = torch.tensor([0.01, -0.02, 0.005])
    q = Scaled(FixedPoint(8))(w)
    assert torch.allclose(q, w, atol=0.02 / 127)


def test_saturation_counter():
    from snn_redux.formats import SaturationCounter

    c = SaturationCounter(FixedPoint(3, max_value=1.5))
    out = c(torch.tensor([-3.0, -1.0, 0.0, 1.0, 2.0, 5.0]))
    assert out.tolist() == [-1.5, -1.0, 0.0, 1.0, 1.5, 1.5]
    assert c.counts == {"values": 6, "frac_high": 2 / 6, "frac_low": 1 / 6}


def test_levelset_matches_snntorch_state_quant():
    from snntorch.functional import quant

    from snn_redux.formats import LevelSet

    x = torch.randn(5000) * 1.5
    for bits in (2, 4, 8):
        for uniform in (True, False):
            ref = quant.state_quant(num_bits=bits, uniform=uniform, threshold=1)(x)
            ours = LevelSet.snntorch(bits, uniform=uniform)(x)
            # snnTorch's level list holds float-noise near-duplicates (e.g. 1.2 twice)
            assert torch.allclose(ref, ours, atol=1e-6)


def test_uniform_range_fixed_and_dynamic():
    from snn_redux.formats import UniformRange

    q = UniformRange(2, lo=-1.0, hi=2.0)  # levels -1, 0, 1, 2
    assert q(torch.tensor([-5.0, -0.4, 0.6, 1.4, 9.0])).tolist() == [-1.0, 0.0, 1.0, 1.0, 2.0]
    d = UniformRange(2, dynamic=True)
    x = torch.tensor([0.0, 1.0, 2.0, 3.0])
    assert d(x).tolist() == x.tolist()  # 4 levels exactly at min..max
