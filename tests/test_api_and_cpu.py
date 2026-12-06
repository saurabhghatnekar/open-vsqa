"""CPU-runnable API, torch.library custom_op (meta/FakeTensor), KV-cache, and artifact tests."""

import json
import re
from pathlib import Path

import pytest
import torch

import open_vsqa

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MockCPUExt:
    """Minimal deterministic CPU stub matching the C++ KV-cache extension interface."""

    def __init__(self) -> None:
        self.mean_calls = 0
        self.quant_calls = 0
        self.forward_calls = 0

    def open_vsqa_compute_kv_mean(self, k: torch.Tensor, v: torch.Tensor):
        self.mean_calls += 1
        B, H_kv, _, D = k.shape
        km = k.float().mean(dim=2).reshape(B * H_kv, D).to(torch.bfloat16)
        vm = v.float().mean(dim=2).reshape(B * H_kv, D).to(torch.bfloat16)
        return km, vm

    def open_vsqa_quant_kv_blocks(self, k_work: torch.Tensor, v_work: torch.Tensor, k_mean, v_mean):
        self.quant_calls += 1
        B, H_kv, N, D = k_work.shape
        bh_kv = B * H_kv
        n_blk = (N + 63) // 64
        # Fill with deterministic non-zero tag tied to quant_calls to verify immutability of old blocks
        tag = self.quant_calls % 251 + 1
        kf = torch.full((bh_kv, n_blk, 64, D // 2), tag, dtype=torch.uint8, device=k_work.device)
        ks = torch.full((bh_kv, n_blk, 64, D // 16), tag, dtype=torch.uint8, device=k_work.device)
        vf = torch.full((bh_kv, n_blk, D, 32), tag, dtype=torch.uint8, device=k_work.device)
        vs = torch.full((bh_kv, n_blk, D, 4), tag, dtype=torch.uint8, device=k_work.device)
        return kf, ks, vf, vs

    def open_vsqa_forward_prequant_kv(
        self,
        q,
        k_fp4,
        k_sf,
        v_fp4,
        v_sf,
        v_mean,
        topk_idx,
        seqlen_k,
        scale,
        is_causal,
        p_scale_mode,
        use_d64_bn128,
    ):
        self.forward_calls += 1
        return torch.zeros_like(q)


def test_public_exports_and_custom_op_registration():
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text()
    setup_text = (REPO_ROOT / "setup.py").read_text()
    m_py = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, re.MULTILINE)
    m_su = re.search(r'version\s*=\s*"([^"]+)"', setup_text)
    assert m_py is not None and m_su is not None
    assert open_vsqa.__version__ == m_py.group(1) == m_su.group(1)
    assert open_vsqa.flash_attn_nvfp4 is open_vsqa.attention
    for name in ("attention", "flash_attn_nvfp4", "OpenVSQAKVCache", "load_extension"):
        assert hasattr(open_vsqa, name)
    assert hasattr(torch.ops, "open_vsqa")
    assert hasattr(torch.ops.open_vsqa, "attention")


def test_sm120_capability_guard(monkeypatch):
    # Non-CUDA devices are no-ops for the sm_120 guard
    open_vsqa._check_sm120_capability(torch.device("cpu"))

    # Blackwell sm_120 (RTX 5090 / RTX PRO 6000) passes
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))
    open_vsqa._check_sm120_capability(torch.device("cuda", 0))

    # Datacenter sm_100 (B200) and Hopper sm_90 raise a clear RuntimeError
    for cap in ((9, 0), (10, 0), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None, c=cap: c)
        with pytest.raises(RuntimeError, match="sm_120"):
            open_vsqa._check_sm120_capability(torch.device("cuda", 0))


@pytest.mark.parametrize(
    "B,Hq,Hkv,Nq,Nk,D,dtype,causal,p_mode,bn128",
    [
        (1, 32, 8, 256, 256, 128, torch.bfloat16, True, 16, False),
        (2, 16, 4, 17, 513, 128, torch.float16, True, 64, False),
        (1, 12, 12, 1000, 1000, 64, torch.bfloat16, False, 16, True),
        (1, 24, 3, 129, 512, 64, torch.float16, False, 64, False),
    ],
)
def test_attention_meta_shapes_and_dtypes(B, Hq, Hkv, Nq, Nk, D, dtype, causal, p_mode, bn128):
    q = torch.empty((B, Hq, Nq, D), dtype=dtype, device="meta")
    k = torch.empty((B, Hkv, Nk, D), dtype=dtype, device="meta")
    v = torch.empty((B, Hkv, Nk, D), dtype=dtype, device="meta")

    out = open_vsqa.attention(
        q, k, v, is_causal=causal, p_scale_mode=p_mode, use_d64_bn128=bn128
    )
    assert out.shape == (B, Hq, Nq, D)
    assert out.dtype == dtype
    assert out.device.type == "meta"


def test_attention_meta_sparse_topk_3d_and_4d():
    B, Hq, Hkv, Nq, Nk, D = 2, 8, 4, 257, 512, 128
    num_q128 = (Nq + 127) // 128
    q = torch.empty((B, Hq, Nq, D), dtype=torch.bfloat16, device="meta")
    k = torch.empty((B, Hkv, Nk, D), dtype=torch.bfloat16, device="meta")
    v = torch.empty((B, Hkv, Nk, D), dtype=torch.bfloat16, device="meta")

    topk_4d = torch.empty((B, Hq, num_q128, 4), dtype=torch.int32, device="meta")
    topk_3d = torch.empty((B * Hq, num_q128, 4), dtype=torch.int32, device="meta")

    assert open_vsqa.attention(q, k, v, topk_idx=topk_4d).shape == q.shape
    assert open_vsqa.attention(q, k, v, topk_idx=topk_3d).shape == q.shape


def test_attention_input_validation():
    q = torch.empty((1, 8, 128, 128), dtype=torch.bfloat16, device="meta")
    k = torch.empty((1, 4, 128, 128), dtype=torch.bfloat16, device="meta")
    v = torch.empty((1, 4, 128, 128), dtype=torch.bfloat16, device="meta")

    # CPU tensors must be rejected clearly (CUDA required for execution)
    q_cpu = torch.empty((1, 8, 128, 128), dtype=torch.bfloat16)
    k_cpu = torch.empty((1, 4, 128, 128), dtype=torch.bfloat16)
    v_cpu = torch.empty((1, 4, 128, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        open_vsqa.attention(q_cpu, k_cpu, v_cpu)

    # Unsupported rank
    with pytest.raises(ValueError, match="4D"):
        open_vsqa.attention(q.squeeze(0), k, v)

    # Unsupported dtype / mismatched dtype
    with pytest.raises(TypeError, match="bfloat16 or float16"):
        open_vsqa.attention(q.float(), k.float(), v.float())
    with pytest.raises(TypeError, match="matching dtypes"):
        open_vsqa.attention(q, k.half(), v)

    # Unsupported head_dim
    q96 = torch.empty((1, 8, 128, 96), dtype=torch.bfloat16, device="meta")
    k96 = torch.empty((1, 4, 128, 96), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="head_dim"):
        open_vsqa.attention(q96, k96, k96)

    # Zero seqlen
    q0 = torch.empty((1, 8, 0, 128), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="positive"):
        open_vsqa.attention(q0, k, v)

    # Non-divisible GQA
    q_bad_gqa = torch.empty((1, 10, 128, 128), dtype=torch.bfloat16, device="meta")
    k_bad_gqa = torch.empty((1, 3, 128, 128), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="divisible"):
        open_vsqa.attention(q_bad_gqa, k_bad_gqa, k_bad_gqa)

    # k/v shape mismatch
    v_short = torch.empty((1, 4, 64, 128), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="Incompatible"):
        open_vsqa.attention(q, k, v_short)

    # Invalid p_scale_mode
    with pytest.raises(ValueError, match="p_scale_mode"):
        open_vsqa.attention(q, k, v, p_scale_mode=32)

    # Causal with N_q > N_k
    q_long = torch.empty((1, 8, 256, 128), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="N_q <= N_k"):
        open_vsqa.attention(q_long, k, v, is_causal=True)

    # Invalid topk_idx dtype / shape
    bad_topk_dtype = torch.empty((1, 8, 1, 2), dtype=torch.float32, device="meta")
    with pytest.raises(TypeError, match="int32 or int64"):
        open_vsqa.attention(q, k, v, topk_idx=bad_topk_dtype)
    bad_topk_shape = torch.empty((1, 8, 3, 2), dtype=torch.int32, device="meta")
    with pytest.raises(ValueError, match="topk_idx"):
        open_vsqa.attention(q, k, v, topk_idx=bad_topk_shape)


def test_kv_cache_validation_and_streaming_accounting_cpu():
    # Constructor validation
    with pytest.raises(ValueError, match="batch_size"):
        open_vsqa.OpenVSQAKVCache(0, 4, 128, 256, device="cpu")
    with pytest.raises(ValueError, match="num_kv_heads"):
        open_vsqa.OpenVSQAKVCache(1, 0, 128, 256, device="cpu")
    with pytest.raises(ValueError, match="max_seqlen"):
        open_vsqa.OpenVSQAKVCache(1, 4, 128, 0, device="cpu")
    with pytest.raises(ValueError, match="head_dim"):
        open_vsqa.OpenVSQAKVCache(1, 4, 96, 256, device="cpu")

    mock_ext = _MockCPUExt()
    cache = open_vsqa.OpenVSQAKVCache(1, 4, 128, max_seqlen=128, device="cpu", ext=mock_ext)
    assert cache.seqlen == 0
    assert cache.kv_bytes() == 0

    # Empty attend raises RuntimeError
    q_empty = torch.zeros((1, 16, 4, 128), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="empty"):
        cache.attend(q_empty)

    # Prefill 128 tokens (2 completed 64-token blocks)
    k0 = torch.randn((1, 4, 128, 128), dtype=torch.bfloat16)
    v0 = torch.randn((1, 4, 128, 128), dtype=torch.bfloat16)
    q0 = torch.randn((1, 16, 128, 128), dtype=torch.bfloat16)
    out0 = cache.prefill(q0, k0, v0)
    assert out0.shape == q0.shape
    assert cache.seqlen == 128
    assert cache.full_blocks == 2
    assert mock_ext.mean_calls == 1
    assert mock_ext.quant_calls == 1
    blk01_snapshot = cache.k_fp4[:, :2].clone()
    km_snapshot = cache.k_mean.clone()
    vm_snapshot = cache.v_mean.clone()

    # Stream unaligned chunk (+37 tokens) that forces _ensure_capacity growth (2 -> 4 blocks)
    k1 = torch.randn((1, 4, 37, 128), dtype=torch.bfloat16)
    v1 = torch.randn((1, 4, 37, 128), dtype=torch.bfloat16)
    q1 = torch.randn((1, 16, 37, 128), dtype=torch.float16)
    out1 = cache.append_and_attend(q1, k1, v1)
    assert out1.dtype == torch.float16
    assert cache.seqlen == 165
    assert cache.full_blocks == 2
    assert cache.max_blocks >= 3
    assert mock_ext.mean_calls == 1  # Frozen anchors never recomputed
    assert torch.equal(cache.k_mean, km_snapshot)
    assert torch.equal(cache.v_mean, vm_snapshot)
    assert torch.equal(cache.k_fp4[:, :2], blk01_snapshot)  # Completed blocks untouched

    # Stream 27 single-token decode steps crossing the 192-token (block 3) boundary
    for _ in range(27):
        kd = torch.randn((1, 4, 1, 128), dtype=torch.bfloat16)
        vd = torch.randn((1, 4, 1, 128), dtype=torch.bfloat16)
        qd = torch.randn((1, 16, 1, 128), dtype=torch.bfloat16)
        cache.append_and_attend(qd, kd, vd)
    assert cache.seqlen == 192
    assert cache.full_blocks == 3
    assert cache._k_tail is None
    assert mock_ext.mean_calls == 1
    assert torch.equal(cache.k_fp4[:, :2], blk01_snapshot)

    # Exact byte compression: 0.5625 B/elem + 4 KB anchors vs 2.0 B/elem BF16 -> >3.4x smaller
    ratio = cache.bf16_equivalent_bytes() / cache.kv_bytes()
    assert 3.4 < ratio < 3.6, f"Expected ~3.5x KV compression at N=192, got {ratio:.3f}x"
    assert cache.allocated_bytes() >= cache.kv_bytes()

    # Short initial append warns about BOS-skip threshold (N_k <= 32)
    short_cache = open_vsqa.OpenVSQAKVCache(1, 4, 128, max_seqlen=128, device="cpu", ext=_MockCPUExt())
    with pytest.warns(UserWarning, match="BOS-skip"):
        short_cache.append(
            torch.randn((1, 4, 1, 128), dtype=torch.bfloat16),
            torch.randn((1, 4, 1, 128), dtype=torch.bfloat16),
        )

    # Exception safety: failed quant leaves cache state unmutated
    class _FailingQuantExt(_MockCPUExt):
        def open_vsqa_quant_kv_blocks(self, *args, **kwargs):
            raise RuntimeError("simulated quant failure")

    fail_cache = open_vsqa.OpenVSQAKVCache(1, 4, 128, max_seqlen=128, device="cpu", ext=_FailingQuantExt())
    with pytest.raises(RuntimeError, match="simulated quant failure"):
        fail_cache.append(
            torch.randn((1, 4, 64, 128), dtype=torch.bfloat16),
            torch.randn((1, 4, 64, 128), dtype=torch.bfloat16),
        )
    assert fail_cache.seqlen == 0
    assert fail_cache.k_mean is None and fail_cache.v_mean is None

    # Validation guards on append / attend
    with pytest.raises(ValueError, match="positive"):
        cache.append(torch.empty((1, 4, 0, 128), dtype=torch.bfloat16), torch.empty((1, 4, 0, 128), dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="bfloat16 or float16"):
        cache.append(torch.randn((1, 4, 4, 128), dtype=torch.float32), torch.randn((1, 4, 4, 128), dtype=torch.float32))
    with pytest.raises(ValueError, match="multiple"):
        cache.attend(torch.randn((1, 6, 4, 128), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="N_q <= cache.seqlen"):
        cache.attend(torch.randn((1, 16, 200, 128), dtype=torch.bfloat16), is_causal=True)
    with pytest.raises(ValueError, match="p_scale_mode"):
        cache.attend(torch.randn((1, 16, 4, 128), dtype=torch.bfloat16), p_scale_mode=32)

    cache.reset()
    assert cache.seqlen == 0
    assert cache.k_mean is None and cache.v_mean is None


def test_published_benchmark_artifacts_integrity():
    audit_path = REPO_ROOT / "docs" / "rigorous_audit_v02.json"
    if not audit_path.exists():
        pytest.skip("docs/rigorous_audit_v02.json not mounted in container")
    audit = json.loads(audit_path.read_text())
    assert len(audit["standalone_l2flushed_3perm"]) == 9
    assert len(audit["accuracy_audit"]) == 7
    assert "Meta-Llama-3.1-8B-Instruct" in audit["real_prose_wikitext2_niah"]
    assert "Qwen2.5-7B-Instruct" in audit["real_prose_wikitext2_niah"]
    assert "cogvideox_2b" in audit["nonwan_cpp_e2e"]
    assert "flux_2048p" in audit["nonwan_cpp_e2e"]

    vbench = json.loads((REPO_ROOT / "docs" / "vbench_official_hybrid_s4_last10_480p_s4_seeds1.json").read_text())["vbench"]
    assert abs(vbench["total_vbench_score"] - 83.13) < 0.05
    assert abs(vbench["quality_score"] - 84.98) < 0.05
    assert abs(vbench["semantic_score"] - 75.72) < 0.05
    assert len(vbench["normalized_pct"]) == 16

    ab = json.loads((REPO_ROOT / "docs" / "human_ab_results.json").read_text())["independent_raters_only"]
    assert ab["total_votes"] == 86
    assert ab["n_raters"] == 9
