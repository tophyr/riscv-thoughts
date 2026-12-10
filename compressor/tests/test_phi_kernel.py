"""The fused Triton relational layer (`compressor/phi_kernel.py`) computes the
behaviour anchor's PyTorch form — outputs and every parameter gradient — up
to the order of floating-point sums."""
import numpy as np
import pytest
import torch

from compressor.model import BehaviourAnchor

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


@pytest.mark.parametrize('P,K', [(2, 1), (4, 2)])
def test_the_fused_kernel_matches_the_pytorch_form(P, K):
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')        # the kernel's IEEE products
    try:
        torch.manual_seed(0)
        rng = np.random.default_rng(1)
        B, W = 12, 64
        anchor = BehaviourAnchor(96, hidden=64)
        with torch.no_grad():                            # embeddings large enough to matter
            anchor.out_emb.normal_(0, 0.3)
            anchor.in_emb.normal_(0, 0.3)
        draw = lambda *s: torch.from_numpy(rng.integers(-2**31, 2**31, s, dtype=np.int64).astype(np.int32))
        fr_in, fr_change, fr_wo = draw(B, P, W), draw(B, P, W), draw(B, K, W)
        fr_change[:, 0] = 0                              # an input the chunk leaves unchanged
        fr_change[:, 1, :W // 2] = fr_in[:, 1, :W // 2] ^ (fr_in[:, 1, :W // 2] + 7)   # o = x + 7
        fr_weight = torch.rand(B, W) + 0.1
        n_wo = torch.from_numpy(rng.integers(0, K + 1, B))
        args = (fr_in, fr_change, fr_wo, fr_weight, n_wo)

        def run(device):
            a = anchor.to(device)
            a.zero_grad()
            y = a(*(t.to(device) for t in args))
            (y.square().sum() + y.sum()).backward()
            return y.detach().cpu(), {n: p.grad.detach().cpu().clone() for n, p in a.named_parameters()}

        y_ref, g_ref = run('cpu')                        # the PyTorch form
        y_k, g_k = run('cuda')                           # the fused kernel
        assert torch.allclose(y_k, y_ref, rtol=1e-4, atol=1e-5)
        for n in g_ref:
            err = float((g_k[n] - g_ref[n]).norm() / g_ref[n].norm().clamp(min=1e-12))
            assert err < 1e-4, (n, err)
    finally:
        torch.set_float32_matmul_precision(prev)
