"""
CPU-only downloader & schema inspector for sparse/NVFP4 pre-trained open checkpoints (~$0.03).

Downloads into Modal Volume `stream-renders-itself-cache`:
1. lightx2v/LightWan2.2-A14B (Wan2.2-T2V-A14B_NVFP4_Sparse_high.safetensors & low.safetensors)
2. TurboDiffusion/TurboWan2.1-T2V-14B-720P (TurboWan2.1-T2V-14B-720P.pth)

Prints tensor keys, shapes, dtypes, and safetensors metadata so our engine loader is 100% exact.
"""

import modal

app = modal.App("stream-renders-itself-cache-sparse")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub", "safetensors", "requests")
)


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/cache": vol},
)
def cache_and_inspect(download_turbo: bool = True, download_lightwan22: bool = True):
    import json
    import os
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    os.makedirs("/cache/sparse_ckpts/lightwan22", exist_ok=True)
    os.makedirs("/cache/sparse_ckpts/turbowan21", exist_ok=True)

    if download_lightwan22:
        repo = "lightx2v/LightWan2.2-A14B"
        for fname in [
            "README.md",
            "Wan2.2-T2V-A14B_NVFP4_Sparse_high.safetensors",
            "Wan2.2-T2V-A14B_NVFP4_Sparse_low.safetensors",
        ]:
            print(f"\nDownloading {repo}/{fname} ...")
            p = hf_hub_download(
                repo_id=repo, filename=fname, local_dir="/cache/sparse_ckpts/lightwan22"
            )
            print(f"  Saved: {p} ({os.path.getsize(p) / (1024**3):.2f} GB)")

        # Inspect safetensors JSON header directly (zero RAM / no torch needed, handles FP8/FP4!)
        import struct
        high_path = "/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_high.safetensors"
        with open(high_path, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len))
        meta = hdr.pop("__metadata__", None)
        keys = sorted(hdr.keys())
        print(f"\n=== LightWan2.2-A14B high safetensors: {len(keys)} tensors ===")
        print("Metadata keys:", list(meta.keys()) if meta else None)
        if meta:
            for mk, mv in meta.items():
                print(f"  meta[{mk}]: {str(mv)[:500]}")
        for k in keys[:60]:
            info = hdr[k]
            print(f"  {k:65s} shape={info['shape']} dtype={info['dtype']}")

    if download_turbo:
        repo = "TurboDiffusion/TurboWan2.1-T2V-14B-720P"
        for fname in ["README.md", "TurboWan2.1-T2V-14B-720P.pth"]:
            print(f"\nDownloading {repo}/{fname} ...")
            p = hf_hub_download(
                repo_id=repo, filename=fname, local_dir="/cache/sparse_ckpts/turbowan21"
            )
            print(f"  Saved: {p} ({os.path.getsize(p) / (1024**3):.2f} GB)")

    vol.commit()
    print("\nCommitted sparse checkpoints to Modal Volume!")


@app.local_entrypoint()
def main(download_turbo: bool = True, download_lightwan22: bool = True):
    cache_and_inspect.remote(
        download_turbo=download_turbo, download_lightwan22=download_lightwan22
    )
