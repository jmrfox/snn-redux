import pytest
import torch

from snn_redux import SNN

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_native_low_precision_keeps_state_dtype(dtype):
    """snntorch emits float32 spikes; the model must not let that widen the membrane."""
    m = SNN().cuda().to(dtype)
    spk, _ = m(torch.rand(4, 784, device="cuda", dtype=dtype))
    assert spk.dtype == dtype
    assert all(lif.mem.dtype == dtype for lif in m.lifs)


@cuda
def test_fp8_state_storage_runs():
    m = SNN().cuda().to(torch.bfloat16)
    m.state_storage_dtype = torch.float8_e4m3fn
    spk, stats = m(torch.rand(4, 784, device="cuda", dtype=torch.bfloat16))
    assert spk.dtype == torch.bfloat16 and stats.spikes[0] > 0


def test_fp32_cpu_forward_shape():
    spk, stats = SNN()(torch.rand(3, 784), num_steps=5)
    assert spk.shape == (5, 3, 10) and len(stats.spikes) == 3
