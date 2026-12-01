"""
JETSTREAM — Live Self-Rendering Video Stream App on Modal (1x RTX-PRO-6000 Blackwell).

Serves an interactive Netflix-style web player (`web/index.html`) backed by our warm
Open-VSQA v5A + Blackwell NVFP4 14B engine (`engine/lightwan22_engine.py`).
Scene k+1 renders on GPU while Scene k plays in the browser, with live viewer prompt steering
and a live kernel telemetry HUD!

Run live dev preview:
  modal serve modal_stream_app.py

Deploy persistent URL for Demo Day:
  modal deploy modal_stream_app.py
"""

from pathlib import Path
import modal

app = modal.App("stream-renders-itself-live")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)

ROOT = Path(__file__).parent

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("git", "ninja-build", "build-essential")
    .pip_install(
        "torch>=2.8.0",
        "numpy",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .apt_install("ffmpeg")
    .pip_install(
        "diffusers>=0.33.0",
        "transformers>=4.49.0",
        "accelerate",
        "peft",
        "safetensors",
        "sentencepiece",
        "ftfy",
        "imageio[ffmpeg]",
        "pillow",
        "fastapi[standard]",
    )
    .add_local_file(ROOT / "kernels" / "vsqa_sm120.cu", "/app/kernels/vsqa_sm120.cu")
    .add_local_file(ROOT / "kernels" / "dit_ops_sm120.cu", "/app/kernels/dit_ops_sm120.cu")
    .add_local_file(ROOT / "engine" / "lightwan22_engine.py", "/app/engine/lightwan22_engine.py")
    .add_local_file(ROOT / "engine" / "turbodiffusion_engine.py", "/app/engine/turbodiffusion_engine.py")
    .add_local_file(ROOT / "web" / "index.html", "/app/web/index.html")
)


@app.cls(
    image=image,
    gpu="RTX-PRO-6000",
    max_containers=1,
    scaledown_window=120,
    timeout=600,
    volumes={"/cache": vol},
)
@modal.concurrent(max_inputs=32)
class JetStreamServer:
    @modal.enter()
    def startup(self):
        import os
        import sys
        import time
        from torch.utils.cpp_extension import load

        sys.path.insert(0, "/app")
        build_root = "/cache/compiled_sm120_exp720"
        os.makedirs(build_root, exist_ok=True)

        def load_ext(name: str, src_path: str):
            bdir = os.path.join(build_root, name)
            os.makedirs(bdir, exist_ok=True)
            cu_dst = os.path.join(bdir, f"{name}.cu")
            src = open(src_path).read()
            if not os.path.exists(cu_dst) or open(cu_dst).read() != src:
                with open(cu_dst, "w") as f:
                    f.write(src)
            return load(
                name=name,
                sources=[cu_dst],
                extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
                build_directory=bdir,
                verbose=False,
            )

        t0 = time.perf_counter()
        vsqa_mod = load_ext("open_vsqa_exp720", "/app/kernels/vsqa_sm120.cu")
        dit_ops_mod = load_ext("dit_ops_exp720", "/app/kernels/dit_ops_sm120.cu")

        import threading
        import torch
        from engine.lightwan22_engine import OpenVSQAVideoEngine
        from engine.turbodiffusion_engine import TurboDiffusion14BEngine, warmup_sla_triton_kernels

        self.gpu_lock = threading.Lock()
        self.gpu_name = torch.cuda.get_device_name(0)
        self.engine = OpenVSQAVideoEngine(vsqa_mod, dit_ops_mod)
        # Lazy-loaded on first TurboDiffusion-14B live race (0s added to normal cold start!)
        self.turbo_engine = TurboDiffusion14BEngine(self.engine)
        # Pre-warm Triton SLA kernels (~1.5s, 20MB temp VRAM) so neither sparse_bf16 nor TurboDiffusion pays JIT in timed races
        warmup_sla_triton_kernels("cuda")
        # Warmup Open-VSQA v7 once (3 steps) so first viewer scene is instant
        _, self.warmup_metrics = self.engine.generate("warmup scene", resolution="480p", num_steps=3, seed=1)
        self.startup_s = round(time.perf_counter() - t0, 2)
        print(f"JetStreamServer ready in {self.startup_s}s! Warmup: {self.warmup_metrics}")

    @modal.asgi_app()
    def web_app(self):
        import json
        import subprocess
        from fastapi import FastAPI
        from fastapi.responses import HTMLResponse, Response
        from pydantic import BaseModel

        api = FastAPI(title="JETSTREAM — A Stream That Renders Itself")
        html_content = open("/app/web/index.html").read()

        class RenderRequest(BaseModel):
            prompt: str
            resolution: str = "480p"
            num_steps: int = 4
            sparsity: float = 0.90
            seed: int = 42
            use_dense_attn: bool = False
            attn_mode: str | None = None

        @api.get("/", response_class=HTMLResponse)
        async def index():
            return HTMLResponse(content=html_content)

        @api.get("/favicon.ico")
        async def favicon():
            return Response(status_code=204)

        @api.get("/api/health")
        async def health():
            return {
                "status": "ready",
                "gpu": self.gpu_name,
                "startup_s": self.startup_s,
                "turbo_loaded": self.turbo_engine.loaded,
                "warmup_480p_3step_s": self.warmup_metrics.get("e2e_s"),
                "warmup_realtime_factor": self.warmup_metrics.get("realtime_factor"),
            }

        @api.post("/api/prepare_turbo")
        def prepare_turbo():
            with self.gpu_lock:
                self.turbo_engine.ensure_loaded()
            return {"status": "ready", "turbo_loaded": True}

        @api.post("/api/render_scene")
        def render_scene(req: RenderRequest):
            with self.gpu_lock:
                if req.attn_mode == "turbodiffusion":
                    frames, metrics = self.turbo_engine.generate(
                        prompt=req.prompt,
                        resolution=req.resolution,
                        num_steps=req.num_steps,
                        sparsity=req.sparsity,
                        seed=req.seed,
                    )
                else:
                    frames, metrics = self.engine.generate(
                        prompt=req.prompt,
                        resolution=req.resolution,
                        num_steps=req.num_steps,
                        sparsity=req.sparsity,
                        seed=req.seed,
                        use_dense_attn=req.use_dense_attn,
                        attn_mode=req.attn_mode,
                    )
            # Ultra-fast in-memory H.264 fragmented MP4 encoding via ffmpeg pipe (~0.08s!)
            h, w = frames.shape[1], frames.shape[2]
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "16",
                "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "17", "-pix_fmt", "yuv420p",
                "-movflags", "frag_keyframe+empty_moov+default_base_moof",
                "-f", "mp4", "pipe:1",
            ]
            proc = subprocess.run(cmd, input=frames.tobytes(), capture_output=True, check=True)
            return Response(
                content=proc.stdout,
                media_type="video/mp4",
                headers={
                    "X-Stream-Metrics": json.dumps(metrics),
                    "Access-Control-Expose-Headers": "X-Stream-Metrics",
                },
            )

        return api
