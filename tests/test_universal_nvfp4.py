"""Pytest suite for open_vsqa universal Blackwell (sm_120a) NVFP4 attention."""

import pytest
import torch
import torch.nn.functional as F

import open_vsqa


def _require_blackwell():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) != (12, 0):
        pytest.skip(f"Blackwell sm_120 required for sm_120a PTX, found sm_{major}{minor}")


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
        assert cos > 0.9999, f"Expected full cos > 0.9999 under DC outliers, got {cos}"
        assert rel_l2 < 0.01, f"Expected full rel_l2 < 0.01 under DC outliers, got {rel_l2}"
        # Also verify mean-removed AC accuracy relative to the BF16 output rounding ceiling
        # (for long i.i.d. Gaussian sequences under 8x DC offsets, std(ref - v_mean) ~ 0.03 while
        # BF16 ULP at |v_mean|=8 is 0.0625, bounding even an exact FP32 oracle cast to BF16).
        v_mean = v_ref.mean(dim=2, keepdim=True)
        bf16_oracle = ref.to(torch.bfloat16).float()
        cos_ac_bf16 = F.cosine_similarity((bf16_oracle - v_mean).reshape(-1), (ref - v_mean).reshape(-1), dim=0).item()
        cos_ac = F.cosine_similarity((out - v_mean).reshape(-1), (ref - v_mean).reshape(-1), dim=0).item()
        assert cos_ac >= cos_ac_bf16 - 0.04, (
            f"Expected AC-only cos >= bf16_oracle - 0.04 ({cos_ac_bf16 - 0.04:.4f}), "
            f"got {cos_ac:.4f} (bf16_oracle={cos_ac_bf16:.4f})"
        )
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
    v_mean = v.float().mean(dim=2, keepdim=True)
    cos_ac = F.cosine_similarity((out - v_mean).reshape(-1), (ref - v_mean).reshape(-1), dim=0).item()
    assert cos_ac > 0.975, f"Sparse AC-only cosine too low: {cos_ac}"


@pytest.mark.parametrize("D,Hq,Hkv", [(128, 16, 4), (64, 16, 4)])
def test_streaming_frozen_kv_cache_chunked_and_decode(D, Hq, Hkv):
    """Verify frozen prefill Smooth-K/V anchors across chunked prefill + 1-token streaming decode."""
    _require_blackwell()
    torch.manual_seed(123)
    B, N_total = 1, 860
    q_all = torch.randn((B, Hq, N_total, D), dtype=torch.bfloat16, device="cuda")
    k_all = torch.randn((B, Hkv, N_total, D), dtype=torch.bfloat16, device="cuda")
    v_all = torch.randn((B, Hkv, N_total, D), dtype=torch.bfloat16, device="cuda")
    # Persistent structural DC channel offsets (like real Transformer K/V biases)
    dc_k = torch.randn((B, Hkv, 1, D), dtype=torch.bfloat16, device="cuda") * 10.0
    dc_v = torch.randn((B, Hkv, 1, D), dtype=torch.bfloat16, device="cuda") * 8.0
    k_all = k_all + dc_k
    v_all = v_all + dc_v

    k_ref = k_all.repeat_interleave(Hq // Hkv, dim=1).float()
    v_ref = v_all.repeat_interleave(Hq // Hkv, dim=1).float()
    ref_all = F.scaled_dot_product_attention(q_all.float(), k_ref, v_ref, is_causal=True)
    v_dc = v_ref.mean(dim=2, keepdim=True)

    cache = open_vsqa.OpenVSQAKVCache(B, Hkv, D, max_seqlen=1024, device="cuda")

    # 1. Prefill 512 tokens -> freezes (k_mean, v_mean)
    outs = [cache.prefill(q_all[:, :, :512], k_all[:, :, :512], v_all[:, :, :512], p_scale_mode=16)]
    km_frozen = cache.k_mean.clone()
    vm_frozen = cache.v_mean.clone()
    first_blk_snapshot = cache.k_fp4[:, :8].clone()

    # 2. Stream two unaligned chunks (+137 and +203 tokens = 852 total)
    outs.append(cache.append_and_attend(q_all[:, :, 512:649], k_all[:, :, 512:649], v_all[:, :, 512:649], p_scale_mode=16))
    outs.append(cache.append_and_attend(q_all[:, :, 649:852], k_all[:, :, 649:852], v_all[:, :, 649:852], p_scale_mode=16))

    # 3. Stream 8 single-token decode steps (852 -> 860, crossing a 64-token block boundary at 832..896)
    for t in range(852, N_total):
        outs.append(cache.append_and_attend(q_all[:, :, t : t + 1], k_all[:, :, t : t + 1], v_all[:, :, t : t + 1], p_scale_mode=16))

    # Verify zero anchor drift & zero re-quantization of completed prefill blocks
    assert torch.equal(cache.k_mean, km_frozen), "Frozen k_mean mutated during streaming!"
    assert torch.equal(cache.v_mean, vm_frozen), "Frozen v_mean mutated during streaming!"
    assert torch.equal(cache.k_fp4[:, :8], first_blk_snapshot), "Completed prefill KV blocks were re-quantized!"
    assert cache.kv_bytes() < cache.bf16_equivalent_bytes() * 0.45, "Expected >2.2x KV memory compression!"

    out_all = torch.cat(outs, dim=2).float()
    cos_full = F.cosine_similarity(out_all.reshape(-1), ref_all.reshape(-1), dim=0).item()
    cos_ac = F.cosine_similarity((out_all - v_dc).reshape(-1), (ref_all - v_dc).reshape(-1), dim=0).item()
    assert cos_full > 0.9999, f"Streaming full cos too low: {cos_full}"
    assert cos_ac > 0.975, f"Streaming AC-only cos too low: {cos_ac}"


@pytest.mark.parametrize(
    "B,Hq,Hkv,Nq,Nk,D,dtype,causal,p_mode,bn128",
    [
        (1, 16, 4, 512, 512, 128, torch.bfloat16, True, 16, False),
        (1, 12, 12, 512, 512, 64, torch.bfloat16, False, 64, False),
        (1, 8, 4, 256, 512, 128, torch.float16, True, 16, False),
    ],
)
def test_torch_compile_fullgraph(B, Hq, Hkv, Nq, Nk, D, dtype, causal, p_mode, bn128):
    """Verify open_vsqa.attention traces cleanly with torch.compile(fullgraph=True)."""
    _require_blackwell()
    torch.manual_seed(99)
    q = torch.randn((B, Hq, Nq, D), dtype=dtype, device="cuda")
    k = torch.randn((B, Hkv, Nk, D), dtype=dtype, device="cuda") + 6.0
    v = torch.randn((B, Hkv, Nk, D), dtype=dtype, device="cuda") + 4.0

    def fn(q_, k_, v_):
        return open_vsqa.attention(
            q_,
            k_,
            v_,
            is_causal=causal,
            p_scale_mode=p_mode,
            use_d64_bn128=bn128,
        )

    eager = fn(q, k, v)
    compiled = torch.compile(fn, fullgraph=True)
    out = compiled(q, k, v)
    assert out.shape == eager.shape
    assert out.dtype == dtype
    assert torch.equal(out, eager), f"Compiled output diverged from eager: max_diff={(out - eager).abs().max().item()}"


def test_cuda_validation_guards():
    """Verify invalid arguments raise clean errors on CUDA without device-side faults."""
    _require_blackwell()
    q = torch.randn((1, 8, 128, 128), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((1, 4, 128, 128), dtype=torch.bfloat16, device="cuda")
    v = torch.randn((1, 4, 128, 128), dtype=torch.bfloat16, device="cuda")

    with pytest.raises(ValueError, match="p_scale_mode"):
        open_vsqa.attention(q, k, v, p_scale_mode=32)

    # Also test C++ extension TORCH_CHECK directly (bypassing Python validation)
    ext = open_vsqa.load_extension()
    with pytest.raises(RuntimeError, match="p_scale_mode"):
        ext.open_vsqa_forward_bf16(q, k, v, None, 0.0883883, False, True, True, 32, False)

    cpu_topk = torch.zeros((1, 8, 1, 2), dtype=torch.int32)
    with pytest.raises(RuntimeError, match="CUDA"):
        ext.open_vsqa_forward_bf16(q, k, v, cpu_topk, 0.0883883, False, True, True, 16, False)


@pytest.mark.parametrize("D,bn128", [(128, False), (64, False), (64, True)])
def test_oob_topk_and_fully_masked_smooth_v(D, bn128):
    """Verify out-of-range/negative topk_idx never faults and fully-masked Smooth-V returns 0."""
    _require_blackwell()
    torch.manual_seed(11)
    B, H, N = 1, 4, 256  # num_q128 = 2, num_k64 = 4
    q = torch.randn((B, H, N, D), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((B, H, N, D), dtype=torch.bfloat16, device="cuda") + 8.0
    v = torch.randn((B, H, N, D), dtype=torch.bfloat16, device="cuda") + 6.0

    # Mix valid block 0 with negative sentinel (-1) and far OOB block (999)
    topk_mixed = torch.tensor([-1, 0, 999], dtype=torch.int32, device="cuda").view(1, 1, 1, 3).expand(B, H, 2, 3).contiguous()
    topk_valid = torch.tensor([0], dtype=torch.int32, device="cuda").view(1, 1, 1, 1).expand(B, H, 2, 1).contiguous()
    out_mixed = open_vsqa.attention(q, k, v, topk_idx=topk_mixed, is_causal=False, use_d64_bn128=bn128)
    out_valid = open_vsqa.attention(q, k, v, topk_idx=topk_valid, is_causal=False, use_d64_bn128=bn128)
    assert torch.equal(out_mixed, out_valid), "OOB/negative topk_idx entries must contribute exact 0 weight"

    # Fully masked rows (causal + only future block 3 selected for q_blk 0 -> tokens 0..127 have 0 valid keys)
    topk_future = torch.tensor([3], dtype=torch.int32, device="cuda").view(1, 1, 1, 1).expand(B, H, 2, 1).contiguous()
    out_masked = open_vsqa.attention(q, k, v, topk_idx=topk_future, is_causal=True, smooth_v=True, use_d64_bn128=bn128)
    assert torch.all(out_masked[:, :, :128, :] == 0), "Fully-masked rows with Smooth-V must output 0, not V_mean"

