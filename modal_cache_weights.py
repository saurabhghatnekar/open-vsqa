"""
Phase 1: CPU-only model weight downloader into a persistent Modal Volume (~$0.03).

Why CPU-only?
Downloading ~30+ GB of Wan2.1-14B weights on a $3-$6/hr GPU wastes GPU credits waiting on network I/O.
This script runs on a cheap CPU container with hf_transfer enabled and saves everything into
Modal Volume `stream-renders-itself-cache` mounted at `/cache`.

Usage:
  modal run modal_cache_weights.py --inspect-only
  modal run modal_cache_weights.py --model 14b
  modal run modal_cache_weights.py --model 1.3b
"""

import modal

app = modal.App("stream-renders-itself-cache-weights")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_transfer]", "requests")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/cache": vol},
)
def inspect_repos():
    """List exact filenames in candidate Hugging Face repos (costs < $0.005)."""
    from huggingface_hub import HfApi

    api = HfApi()
    repos = [
        "lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill",
        "lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v",
        "lightx2v/LightWan2.2-A14B",
        "TurboDiffusion/TurboWan2.1-T2V-14B-720P",
        "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    ]
    out = {}
    for repo in repos:
        try:
            files = api.list_repo_files(repo)
            out[repo] = files
            print(f"\n=== {repo} ({len(files)} files) ===")
            for f in files[:35]:
                print(f"  {f}")
            if len(files) > 35:
                print(f"  ... (+{len(files) - 35} more)")
        except Exception as e:
            out[repo] = f"ERROR: {e}"
            print(f"\n=== {repo} === ERROR: {e}")
    return out


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/cache": vol},
)
def download_weights(model: str = "14b", include_lightwan22: bool = False):
    import os
    import requests
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    os.makedirs("/cache/hf", exist_ok=True)
    os.makedirs("/cache/taehv", exist_ok=True)
    os.makedirs("/cache/loras", exist_ok=True)

    # 1. Download TAEHV (taew2_1.pth + taehv.py) — ~10 MB
    taehv_files = {
        "taehv.py": "https://raw.githubusercontent.com/madebyollin/taehv/main/taehv.py",
        "taew2_1.pth": "https://github.com/madebyollin/taehv/raw/main/taew2_1.pth",
    }
    for fname, url in taehv_files.items():
        dst = f"/cache/taehv/{fname}"
        if not os.path.exists(dst):
            print(f"Downloading {url} -> {dst}")
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            with open(dst, "wb") as f:
                f.write(r.content)
        print(f"Cached {dst} ({os.path.getsize(dst) / (1024*1024):.2f} MB)")

    # 2. Download Wan2.1 Diffusers base model
    if model == "1.3b":
        repo_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
        local_dir = "/cache/hf/Wan2.1-T2V-1.3B-Diffusers"
    else:
        repo_id = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
        local_dir = "/cache/hf/Wan2.1-T2V-14B-Diffusers"

    print(f"\nDownloading {repo_id} -> {local_dir} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        ignore_patterns=["*.bin", "*.msgpack", "*.onnx"],
    )
    print(f"Finished downloading {repo_id}.")

    # 3. Download LightX2V 4-step CFG-distilled LoRA for Wan2.1-14B (auto-discover exact path)
    if model == "14b":
        api = HfApi()
        lora_repo = "lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v"
        try:
            files = api.list_repo_files(lora_repo)
            lora_candidates = [f for f in files if "lora" in f.lower() and f.endswith(".safetensors")]
            print(f"\nFound LoRA candidates in {lora_repo}: {lora_candidates}")
            # Prefer rank64 if available
            chosen = next((f for f in lora_candidates if "rank64" in f), lora_candidates[0] if lora_candidates else None)
            if chosen:
                p = hf_hub_download(repo_id=lora_repo, filename=chosen, local_dir="/cache/loras")
                print(f"Downloaded LoRA: {p}")
        except Exception as e:
            print(f"Warning: could not fetch LoRA from {lora_repo}: {e}")

    if include_lightwan22:
        lw_repo = "lightx2v/LightWan2.2-A14B"
        print(f"\nListing {lw_repo}...")
        api = HfApi()
        for f in api.list_repo_files(lw_repo):
            print(f"  {f}")

    vol.commit()
    print("\nVolume committed successfully!")


@app.local_entrypoint()
def main(model: str = "14b", inspect_only: bool = False, include_lightwan22: bool = False):
    if inspect_only:
        inspect_repos.remote()
    else:
        download_weights.remote(model=model, include_lightwan22=include_lightwan22)
