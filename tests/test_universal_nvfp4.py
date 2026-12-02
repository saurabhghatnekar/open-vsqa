"""Pytest suite for open_vsqa universal Blackwell (sm_120a) NVFP4 attention."""

import pytest
import torch
import torch.nn.functional as F

import open_vsqa


def _require_blackwell():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability(0)
    if major < 12:
        pytest.skip(f"Blackwell sm_120+ required, found sm_{major}x")


@pytest.mark.parametrize(
    "B,Hq,Hkv,Nq,Nk,D,causal,dc,p_mode,bn128",
    [
        (1, 8,  8, 1024, 1024, 128, False, False, 16, False),
        (1, 8,  8, 1024, 1024, 128, True,  False, 64, False),
        (1, 28, 4, 1000, 1000, 128, True,  True,  16, False),
        (1, 16, 4, 300,  1000, 128, True,  True,  64, False),
        (2, 16, 2, 17,   513,  128, True,  True,  16, False),
        (1, 12, 12, 1024, 1024, 64, False, False, 16, True),
        (1, 12, 12, 1000, 1000, 64, True,  True,  16, True),
        (1, 12, 12, 1000, 1000, 64, True,  True,  64, True),
        (1, 16, 4,  1500, 1500, 64, False, True,  16, False),
        (1, 16, 4,  1500, 1500, 64, False, True,  64, True),
        (1, 30, 30, 1776, 1776, 64, False, True,  16, True),
    ],
)
def test_universal_attention_accuracy(B, Hq, Hkv, Nq, Nk, D, causal, dc, p_mode, bn128):
    _require_blackwell()
    torch.manual_seed(42)
    q = torch.randn((B, Hq, Nq, D), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((B, Hkv, Nk, D), dtype=torch.bfloat16, device="cuda")
    v = torch.randn((B, Hkv, Nk, D), dtype=torch.bfloat16, device="cuda")
    if dc:
        k = k + torch.randn((B, Hkv, 1, D), dtype=torch.bfloat16, device="cuda") * 10.0
        v = v + torch.randn((B, Hkv, 1, D), dtype=torch.bfloat16, device="cuda") * 8.0

    k_ref = k.repeat_interleave(Hq // Hkv, dim=1).float()
    v_ref = v.repeat_interleave(Hq // Hkv, dim=1).float()
    if causal and Nq != Nk:
        mask = torch.ones((Nq, Nk), dtype=torch.bool, device="cuda").tril(diagonal=Nk - Nq)
        ref = F.scaled_dot_product_attention(q.float(), k_ref, v_ref, attn_mask=mask)
    else:
        ref = F.scaled_dot_product_attention(q.float(), k_ref, v_ref, is_causal=causal)

    out = open_vsqa.attention(
        q, k, v, is_causal=causal, p_scale_mode=p_mode, use_d64_bn128=bn128
    ).float()
    assert out.shape == (B, Hq, Nq, D)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()
    cos = F.cosine_similarity(out.reshape(-1), ref.reshape(-1), dim=0).item()
    rel_l2 = (out - ref).norm().item() / ref.norm().item()
    if dc:
        assert cos > 0.9999, f"Expected cos > 0.9999 under DC outliers, got {cos}"
        assert rel_l2 < 0.01, f"Expected rel_l2 < 0.01 under DC outliers, got {rel_l2}"
    else:
        assert cos > 0.975, f"Expected cos > 0.975 on Gaussian, got {cos}"


def test_block_sparse_exact_mask():
    _require_blackwell()
    torch.manual_seed(7)
    B, H, N, D = 1, 8, 1024, 128
    q = torch.randn((B, H, N, D), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((B, H, N, D), dtype=torch.bfloat16, device="cuda") + 8.0
    v = torch.randn((B, H, N, D), dtype=torch.bfloat16, device="cuda") + 6.0
    # Select 4 distinct k64 blocks per q128 block
    num_q128, num_k64 = N // 128, N // 64
    topk = torch.tensor([0, 3, 7, 15], dtype=torch.int32, device="cuda").view(1, 1, 1, 4).expand(B, H, num_q128, 4).contiguous()

    mask = torch.zeros((N, N), dtype=torch.bool, device="cuda")
    for kb in [0, 3, 7, 15]:
        mask[:, kb * 64 : (kb + 1) * 64] = True
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=mask)
    out = open_vsqa.attention(q, k, v, topk_idx=topk, p_scale_mode=16).float()
    cos = F.cosine_similarity(out.reshape(-1), ref.reshape(-1), dim=0).item()
    assert cos > 0.9999, f"Sparse cosine too low: {cos}"
