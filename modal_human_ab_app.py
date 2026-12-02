"""
Shareable Double-Blind Human A/B Video Evaluation Web App (CPU-Only Modal App)
==============================================================================
Hosts the 60 randomized double-blind H.264 (yuv420p) video pairs directly from
the existing `stream-renders-itself-cache` Modal volume (/cache/human_ab_bundle.tar.gz),
persists every rater's votes durably to /cache/human_ab_votes.jsonl, and serves
an unblinded live summary + LaTeX table ONLY on a private admin route.

Deploy:
    modal deploy --profile ghatnekar-saurabh modal_human_ab_app.py

Stop / clean up later:
    modal app stop --profile ghatnekar-saurabh open-vsqa-human-ab
"""

import json
import math
import os
import random
import tarfile
import threading
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

app = modal.App("open-vsqa-human-ab")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=False)

image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]")

ADMIN_KEY = "openvsqa2026"
DEFAULT_SESSION_SIZE = 10
VOTES_PATH = Path("/cache/human_ab_votes.jsonl")
BUNDLE_TAR = Path("/cache/human_ab_bundle.tar.gz")
EXTRACT_DIR = Path("/tmp/human_ab_extracted/human_ab_pairs")


def _exact_two_sided_binomial_p(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    lo = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(0, lo + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def _wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Blind Video Quality Study — A/B Comparison</title>
<style>
  :root {
    --bg: #0c0f16; --card: #151a25; --border: #263044;
    --text: #eef2f9; --muted: #94a3b8; --accent: #3b82f6;
    --good: #22c55e; --tie: #eab308;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    background: var(--bg); color: var(--text); padding: 16px;
  }
  .wrap { max-width: 1280px; margin: 0 auto; }
  header {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    padding-bottom: 12px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
  }
  h1 { margin: 0; font-size: 18px; font-weight: 600; }
  .badge { background: #1e293b; border: 1px solid var(--border); border-radius: 999px; padding: 5px 12px; font-size: 12.5px; color: var(--muted); }
  .progress-track { height: 6px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-bottom: 14px; }
  .progress-fill { height: 100%; background: linear-gradient(90deg, #3b82f6, #22c55e); width: 0%; transition: width 0.25s ease; }
  .prompt-box {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 16px; margin-bottom: 14px;
  }
  .prompt-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 4px; }
  .prompt-text { font-size: 15px; line-height: 1.45; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }
  @media (max-width: 780px) { .grid { grid-template-columns: 1fr; } }
  .vid-card {
    background: var(--card); border: 2px solid var(--border); border-radius: 12px;
    padding: 10px; text-align: center; cursor: pointer;
    transition: border-color 0.14s ease, box-shadow 0.14s ease, background 0.14s ease, transform 0.12s ease;
    user-select: none; -webkit-tap-highlight-color: transparent;
  }
  .vid-card:hover { border-color: var(--accent); transform: translateY(-1px); }
  .vid-card.selected {
    border-color: var(--good);
    background: rgba(34, 197, 94, 0.09);
    box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.25);
  }
  .vid-head {
    display: flex; justify-content: space-between; align-items: center;
    margin: 0 2px 8px 2px;
  }
  .vid-card h2 { margin: 0; font-size: 13px; color: var(--muted); letter-spacing: 0.06em; }
  .pick-pill {
    font-size: 11.5px; font-weight: 600; padding: 3px 10px; border-radius: 999px;
    border: 1px solid var(--border); color: var(--muted); background: #0f1420;
    transition: all 0.14s ease;
  }
  .vid-card.selected .pick-pill {
    background: var(--good); border-color: var(--good); color: #052e16;
  }
  video { width: 100%; border-radius: 8px; background: #000; display: block; aspect-ratio: 2/1; object-fit: contain; pointer-events: none; }
  .action-bar {
    display: flex; gap: 12px; justify-content: center; align-items: center;
    margin: 14px 0 12px; flex-wrap: wrap;
  }
  .controls {
    display: flex; gap: 8px; justify-content: center; align-items: center;
    margin-bottom: 8px; flex-wrap: wrap;
  }
  button {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 16px; font-size: 14px; font-weight: 500;
    cursor: pointer; transition: all 0.12s ease;
  }
  button.subtle { padding: 7px 12px; font-size: 12.5px; color: var(--muted); }
  button:hover:not(:disabled) { border-color: var(--accent); background: #1e2638; color: var(--text); }
  button:disabled { opacity: 0.4; cursor: not-allowed; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  button.tie-btn { min-width: 190px; padding: 13px 20px; font-size: 15px; border-width: 2px; }
  button.tie-btn.selected { border-color: var(--tie); background: rgba(234, 179, 8, 0.18); color: #fef08a; }
  .sub-label { font-size: 12px; color: var(--muted); margin-top: 6px; text-align: center; }
  .kbd { background: #0b0d12; border: 1px solid var(--border); border-radius: 4px; padding: 1px 6px; font-size: 11px; color: var(--muted); margin-left: 6px; }
  .login-card { max-width: 500px; margin: 55px auto; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 28px; }
  input[type=text] { width: 100%; padding: 11px 13px; border-radius: 8px; border: 1px solid var(--border); background: #0c0f16; color: var(--text); font-size: 15px; margin: 10px 0 16px; }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <div id="loginView" class="login-card">
    <h1 style="margin-bottom:10px; font-size:21px;">Quick Video Quality Check (~1 min)</h1>
    <p style="color:var(--muted); font-size:14px; line-height:1.55;">
      Thanks for helping out! You'll watch <b id="introCount">10</b> short 4-second AI video pairs side-by-side from the same prompt. Left/Right order is randomized and blinded.
    </p>
    <ul style="color:var(--muted); font-size:13.5px; line-height:1.6; padding-left:18px; margin:10px 0 18px;">
      <li>Just <b>click the video</b> that looks better overall (or hit <b>Tie</b> if they look equal).</li>
      <li>Takes <b>~45–60 seconds</b> total — every vote saves automatically.</li>
      <li>Enter your name or initials below so each person gets a fresh set of clips.</li>
    </ul>
    <label style="font-size:13px; color:var(--muted);">Your Name or Initials</label>
    <input id="raterInput" type="text" placeholder="e.g., Alex or rater_01" />
    <button class="primary" style="width:100%; padding:13px;" onclick="startStudy()">Start 10-Pair Check</button>
  </div>

  <div id="studyView" class="hidden">
    <header>
      <h1>Blind Video A/B Check</h1>
      <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
        <span id="raterBadge" class="badge"></span>
        <span id="progressBadge" class="badge"></span>
      </div>
    </header>
    <div class="progress-track"><div id="progressFill" class="progress-fill"></div></div>

    <div class="prompt-box">
      <div class="prompt-label" id="catLabel">Prompt</div>
      <div class="prompt-text" id="promptText"></div>
    </div>

    <div class="sub-label" style="margin:0 0 10px; font-size:13px;">
      Click the better video directly — or choose <b>Tie</b> below
    </div>

    <div class="grid">
      <div id="cardA" class="vid-card" onclick="pickOverall('A')" ondblclick="pickAndNext('A')">
        <div class="vid-head">
          <h2>VIDEO A <span class="kbd">A</span></h2>
          <span id="pillA" class="pick-pill">Click to pick</span>
        </div>
        <video id="vidA" loop muted playsinline autoplay preload="auto"></video>
      </div>
      <div id="cardB" class="vid-card" onclick="pickOverall('B')" ondblclick="pickAndNext('B')">
        <div class="vid-head">
          <h2>VIDEO B <span class="kbd">B</span></h2>
          <span id="pillB" class="pick-pill">Click to pick</span>
        </div>
        <video id="vidB" loop muted playsinline autoplay preload="auto"></video>
      </div>
    </div>

    <div class="action-bar">
      <button id="ovT" class="tie-btn" onclick="pickOverall('tie')">Tie / Look Equal <span class="kbd">T</span></button>
      <button id="submitBtn" class="primary" style="min-width:200px; padding:13px 24px; font-size:15px;" onclick="submitVote()" disabled>Save &amp; Next <span class="kbd">Enter</span></button>
    </div>

    <div class="controls">
      <button class="subtle" onclick="togglePlay()">Play / Pause <span class="kbd">Space</span></button>
      <button class="subtle" onclick="restartBoth()">Sync Restart <span class="kbd">R</span></button>
      <button class="subtle" id="speedBtn" onclick="toggleSpeed()">Speed: 1.0x</button>
    </div>
    <div class="sub-label">Double-blind: method identities are hidden and left/right order is randomized per pair.</div>
  </div>

  <div id="doneView" class="login-card hidden" style="max-width:520px; text-align:center;">
    <h1 id="doneTitle" style="margin-bottom:10px;">All Done — Thank You!</h1>
    <p id="doneMsg" style="color:var(--muted); font-size:14.5px; line-height:1.6;">
      Your ratings are saved. Thanks so much for spending a minute helping with our research!
    </p>
    <div id="moreWrap" style="margin-top:20px;" class="hidden">
      <button class="primary" style="padding:12px 22px;" onclick="rateMore()">Have another minute? Rate 10 more</button>
      <div id="moreSub" class="sub-label" style="margin-top:8px;">Completely optional — you can close this tab now!</div>
    </div>
  </div>
</div>

<script>
const urlParams = new URLSearchParams(window.location.search);
const parsedN = parseInt(urlParams.get("n") || "10", 10);
const sessionLimit = Number.isFinite(parsedN) && parsedN > 0 ? Math.min(60, parsedN) : 10;

let rater = "";
let queue = [];
let totalAll = 60;
let completedTotal = 0;
let remainingTotal = 0;
let idx = 0;
let sessionVoted = 0;
let overallChoice = null;
let slowMode = false;
let pairStartMs = 0;
let submitting = false;

// Update intro copy if ?n= is customized
document.getElementById("introCount").textContent = String(sessionLimit);
const startBtn = document.querySelector("#loginView button.primary");
if (startBtn) startBtn.textContent = `Start ${sessionLimit}-Pair Check`;

// Pre-fill rater from ?rater= or localStorage
const urlRater = (urlParams.get("rater") || "").trim();
const savedRater = localStorage.getItem("openvsqa_rater");
if (urlRater) {
  document.getElementById("raterInput").value = urlRater;
} else if (savedRater) {
  document.getElementById("raterInput").value = savedRater;
}

async function fetchBatch() {
  const resp = await fetch(
    "/api/queue?rater=" + encodeURIComponent(rater) + "&limit=" + encodeURIComponent(sessionLimit)
  );
  const data = await resp.json();
  queue = data.remaining;
  totalAll = data.total;
  completedTotal = data.completed;
  remainingTotal = data.remaining_total;
  idx = 0;
  sessionVoted = 0;
}

async function startStudy() {
  const val = document.getElementById("raterInput").value.trim();
  if (!val) { alert("Please enter your name or initials."); return; }
  rater = val;
  localStorage.setItem("openvsqa_rater", rater);
  await fetchBatch();
  document.getElementById("loginView").classList.add("hidden");
  document.getElementById("raterBadge").textContent = "Rater: " + rater;
  if (queue.length === 0) {
    showDoneScreen(true);
    return;
  }
  document.getElementById("studyView").classList.remove("hidden");
  loadPair();
}

async function rateMore() {
  document.getElementById("doneView").classList.add("hidden");
  await fetchBatch();
  if (queue.length === 0) {
    showDoneScreen(true);
    return;
  }
  document.getElementById("studyView").classList.remove("hidden");
  loadPair();
}

function showDoneScreen(allComplete) {
  document.getElementById("studyView").classList.add("hidden");
  document.getElementById("doneView").classList.remove("hidden");
  const totalDoneNow = completedTotal + sessionVoted;
  const leftAfter = Math.max(0, totalAll - totalDoneNow);
  if (allComplete || leftAfter === 0) {
    document.getElementById("doneTitle").textContent = `Legend! All ${totalAll} Pairs Complete`;
    document.getElementById("doneMsg").textContent =
      `You rated every single pair (${totalDoneNow}/${totalAll})! Huge thanks for helping with our research.`;
    document.getElementById("moreWrap").classList.add("hidden");
  } else {
    document.getElementById("doneTitle").textContent = `All Done — Thank You!`;
    document.getElementById("doneMsg").textContent =
      `Your ${sessionVoted} ratings are saved (${totalDoneNow} total). Thanks so much for spending a minute helping with our research!`;
    const nextBatch = Math.min(sessionLimit, leftAfter);
    const moreBtn = document.querySelector("#moreWrap button.primary");
    if (moreBtn) moreBtn.textContent = `Have another minute? Rate ${nextBatch} more`;
    document.getElementById("moreSub").textContent =
      `Completely optional (${leftAfter} fresh pairs still available) — feel free to close this tab now!`;
    document.getElementById("moreWrap").classList.remove("hidden");
  }
}

function prefetchNext() {
  if (idx + 1 >= queue.length) return;
  const nxt = queue[idx + 1];
  for (const fn of [nxt.file_A, nxt.file_B]) {
    fetch("/videos/" + encodeURIComponent(fn), { priority: "low" }).catch(() => {});
  }
}

function loadPair() {
  if (idx >= queue.length) {
    showDoneScreen(false);
    return;
  }
  const p = queue[idx];
  overallChoice = null;
  submitting = false;
  pairStartMs = performance.now();
  updateSelectionUI();

  const batchTotal = queue.length;
  document.getElementById("progressBadge").textContent = `Pair ${idx + 1} of ${batchTotal}`;
  document.getElementById("progressFill").style.width = `${Math.round(100 * idx / Math.max(1, batchTotal))}%`;
  document.getElementById("catLabel").textContent = `Scene: ${p.category.toUpperCase()}`;
  document.getElementById("promptText").textContent = p.prompt;
  document.getElementById("submitBtn").innerHTML =
    idx + 1 === batchTotal
      ? 'Save &amp; Finish <span class="kbd">Enter</span>'
      : 'Save &amp; Next <span class="kbd">Enter</span>';

  const vA = document.getElementById("vidA");
  const vB = document.getElementById("vidB");
  vA.src = "/videos/" + encodeURIComponent(p.file_A);
  vB.src = "/videos/" + encodeURIComponent(p.file_B);
  vA.load(); vB.load();
  const rate = slowMode ? 0.5 : 1.0;
  vA.playbackRate = rate; vB.playbackRate = rate;
  Promise.all([vA.play().catch(()=>{}), vB.play().catch(()=>{})]);
  prefetchNext();
}

function updateSelectionUI() {
  const isA = overallChoice === "A";
  const isB = overallChoice === "B";
  document.getElementById("cardA").classList.toggle("selected", isA);
  document.getElementById("cardB").classList.toggle("selected", isB);
  document.getElementById("pillA").textContent = isA ? "✓ Selected" : "Click to pick";
  document.getElementById("pillB").textContent = isB ? "✓ Selected" : "Click to pick";
  document.getElementById("ovT").classList.toggle("selected", overallChoice === "tie");
  document.getElementById("submitBtn").disabled = !overallChoice || submitting;
}

function pickOverall(c) { overallChoice = c; updateSelectionUI(); }
function pickAndNext(c) { overallChoice = c; updateSelectionUI(); submitVote(); }

function togglePlay() {
  const vA = document.getElementById("vidA"), vB = document.getElementById("vidB");
  if (vA.paused) { vA.play(); vB.play(); } else { vA.pause(); vB.pause(); }
}
function restartBoth() {
  const vA = document.getElementById("vidA"), vB = document.getElementById("vidB");
  vA.currentTime = 0; vB.currentTime = 0; vA.play(); vB.play();
}
function toggleSpeed() {
  slowMode = !slowMode;
  const r = slowMode ? 0.5 : 1.0;
  document.getElementById("vidA").playbackRate = r;
  document.getElementById("vidB").playbackRate = r;
  document.getElementById("speedBtn").textContent = "Speed: " + r.toFixed(1) + "x";
}

async function submitVote() {
  if (!overallChoice || submitting) return;
  submitting = true;
  updateSelectionUI();
  const p = queue[idx];
  const elapsed_s = (performance.now() - pairStartMs) / 1000.0;
  try {
    const res = await fetch("/api/vote", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        rater, pair_id: p.pair_id, overall: overallChoice,
        sharpness: null, elapsed_s: Math.round(elapsed_s * 100) / 100
      }),
    });
    if (!res.ok) throw new Error("Save failed");
    sessionVoted += 1;
    idx += 1;
    loadPair();
  } catch (e) {
    submitting = false;
    updateSelectionUI();
    alert("Network hiccup saving vote — please click Save & Next again.");
  }
}

document.addEventListener("keydown", (e) => {
  if (document.getElementById("studyView").classList.contains("hidden")) {
    if (e.key === "Enter" && !document.getElementById("loginView").classList.contains("hidden")) startStudy();
    return;
  }
  const k = e.key.toLowerCase();
  if (k === "a" || e.key === "ArrowLeft") pickOverall("A");
  else if (k === "t") pickOverall("tie");
  else if (k === "b" || e.key === "ArrowRight") pickOverall("B");
  else if (k === " ") { e.preventDefault(); togglePlay(); }
  else if (k === "r") restartBoth();
  else if (k === "enter" && overallChoice) submitVote();
});
</script>
</body>
</html>
"""


@app.function(
    image=image,
    cpu=2.0,
    memory=1024,
    volumes={"/cache": vol},
    max_containers=1,          # single writer guarantees clean append + zero race conditions!
    scaledown_window=300,      # stays warm 5 min while friends rate, $0 when idle!
)
@modal.concurrent(max_inputs=64)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse

    # Extract 60 blinded pairs once per container boot (~1.5s from local volume!)
    if not (EXTRACT_DIR / "manifest.json").exists():
        EXTRACT_DIR.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(BUNDLE_TAR, "r:gz") as tar:
            tar.extractall(EXTRACT_DIR.parent)

    manifest: List[Dict[str, Any]] = json.loads((EXTRACT_DIR / "manifest.json").read_text())
    by_id = {m["pair_id"]: m for m in manifest}
    vote_lock = threading.Lock()

    def _read_votes() -> List[Dict[str, Any]]:
        vol.reload()
        if not VOTES_PATH.exists():
            return []
        rows = []
        for line in VOTES_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        return rows

    fapp = FastAPI(title="Open-VSQA Blinded Human A/B Evaluation")

    @fapp.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse(HTML_PAGE)

    @fapp.get("/api/queue")
    def get_queue(rater: str = "anon", limit: int = DEFAULT_SESSION_SIZE):
        rater_clean = rater.strip() or "anon"
        batch_limit = max(1, min(len(manifest), int(limit)))
        rows = _read_votes()
        done = set()
        global_counts: Counter[str] = Counter()
        for rec in rows:
            global_counts[rec.get("pair_id", "")] += 1
            if rec.get("rater") == rater_clean:
                done.add(rec.get("pair_id"))

        # Group remaining pairs by comparison so each 10-pair sprint covers both
        # comparisons equally (5 + 5), prioritizing the least-rated pairs globally
        # and avoiding repeating the same prompt twice in one session!
        seed = zlib.crc32(f"{rater_clean}:{len(done)}".encode("utf-8")) & 0xFFFFFFFF
        rng = random.Random(seed)
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        all_rem_count = 0
        for m in manifest:
            if m["pair_id"] not in done:
                buckets[m["comparison"]].append(m)
                all_rem_count += 1

        comp_keys = sorted(buckets.keys())
        rng.shuffle(comp_keys)
        for ck in comp_keys:
            rng.shuffle(buckets[ck])
            buckets[ck].sort(key=lambda item: global_counts[item["pair_id"]])

        picked: List[Dict[str, Any]] = []
        picked_ids = set()
        used_prompts = set()

        # Pass 1: round-robin across comparisons with unique prompts per batch
        while len(picked) < batch_limit:
            added_any = False
            for ck in comp_keys:
                if len(picked) >= batch_limit:
                    break
                for m in buckets[ck]:
                    if m["pair_id"] in picked_ids or m["prompt_id"] in used_prompts:
                        continue
                    picked.append(m)
                    picked_ids.add(m["pair_id"])
                    used_prompts.add(m["prompt_id"])
                    added_any = True
                    break
            if not added_any:
                break

        # Pass 2: if batch_limit > unique prompts left (e.g., ?n=60), fill remaining least-rated
        if len(picked) < batch_limit:
            leftovers = [
                m for ck in comp_keys for m in buckets[ck] if m["pair_id"] not in picked_ids
            ]
            leftovers.sort(key=lambda item: global_counts[item["pair_id"]])
            picked.extend(leftovers[: batch_limit - len(picked)])

        rng.shuffle(picked)

        # Strip ground truth & comparison identity so client is 100% double-blind!
        blind_batch = [
            {
                "pair_id": m["pair_id"],
                "category": m["category"],
                "prompt": m["prompt"],
                "file_A": m["file_A"],
                "file_B": m["file_B"],
            }
            for m in picked
        ]
        return {
            "total": len(manifest),
            "completed": len(done),
            "remaining_total": all_rem_count,
            "session_limit": batch_limit,
            "remaining": blind_batch,
        }

    @fapp.post("/api/vote")
    async def post_vote(req: Request):
        body = await req.json()
        pid = str(body.get("pair_id", ""))
        overall = str(body.get("overall", ""))
        if pid not in by_id or overall not in ("A", "B", "tie"):
            raise HTTPException(status_code=400, detail="Invalid vote payload")
        rec = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rater": str(body.get("rater", "anon")).strip()[:64] or "anon",
            "pair_id": pid,
            "overall": overall,
            "sharpness": body.get("sharpness") if body.get("sharpness") in ("A", "B", "tie") else None,
            "elapsed_s": body.get("elapsed_s"),
        }
        with vote_lock:
            with VOTES_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            vol.commit()
        return {"ok": True}

    @fapp.get("/videos/{fname}")
    def serve_video(fname: str, request: Request):
        safe = os.path.basename(fname)
        fpath = EXTRACT_DIR / safe
        if not fpath.exists() or fpath.suffix.lower() != ".mp4":
            raise HTTPException(status_code=404, detail="Video not found")
        file_size = fpath.stat().st_size
        range_hdr = request.headers.get("range")
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[6:].split(",")[0]
            start_s, _, end_s = spec.partition("-")
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else file_size - 1
            end = min(end, file_size - 1)
            length = max(0, end - start + 1)
            with fpath.open("rb") as f:
                f.seek(start)
                chunk = f.read(length)
            return Response(
                content=chunk,
                status_code=206,
                media_type="video/mp4",
                headers={
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(length),
                    "Cache-Control": "public, max-age=86400",
                },
            )
        return Response(
            content=fpath.read_bytes(),
            status_code=200,
            media_type="video/mp4",
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
                "Cache-Control": "public, max-age=86400",
            },
        )

    @fapp.get("/admin/results")
    def admin_results(key: str = ""):
        if key != ADMIN_KEY:
            raise HTTPException(status_code=403, detail="Invalid admin key")
        rows = _read_votes()
        latest: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for rec in rows:
            latest[(rec["rater"], rec["pair_id"])] = rec

        by_comp: Dict[str, Dict[str, int]] = defaultdict(lambda: {"win": 0, "tie": 0, "loss": 0, "total": 0})
        sh_comp: Dict[str, Dict[str, int]] = defaultdict(lambda: {"win": 0, "tie": 0, "loss": 0, "total": 0})
        covered_by_comp: Dict[str, set] = defaultdict(set)
        covered_all = set()
        rater_counts: Counter[str] = Counter()

        for (rater, pid), rec in latest.items():
            if pid not in by_id:
                continue
            rater_counts[rater] += 1
            m = by_id[pid]
            comp = m["comparison"]
            covered_all.add(pid)
            covered_by_comp[comp].add(pid)

            def _tally(choice: Optional[str], bucket: Dict[str, int]):
                if choice == "tie":
                    bucket["tie"] += 1
                    bucket["total"] += 1
                elif choice in ("A", "B"):
                    picked = m["ground_truth_A"] if choice == "A" else m["ground_truth_B"]
                    if picked == comp:
                        bucket["win"] += 1
                    else:
                        bucket["loss"] += 1
                    bucket["total"] += 1

            _tally(rec.get("overall"), by_comp[comp])
            if rec.get("sharpness"):
                _tally(rec.get("sharpness"), sh_comp[comp])

        summary = {}
        latex_rows = []
        for comp, st in sorted(by_comp.items()):
            w, t, l, tot = st["win"], st["tie"], st["loss"], st["total"]
            dec = w + l
            p_val = _exact_two_sided_binomial_p(w, dec)
            ci_lo, ci_hi = _wilson_ci95(w, dec) if dec > 0 else (0.0, 1.0)
            sh = sh_comp[comp]
            sh_dec = sh["win"] + sh["loss"]
            summary[comp] = {
                "pairs_covered": len(covered_by_comp[comp]),
                "overall": {
                    "open_vsqa_win": w, "tie": t, "bf16_sla_win": l, "total": tot,
                    "win_or_tie_pct": round(100.0 * (w + t) / tot, 1) if tot else 0.0,
                    "non_tie_win_pct": round(100.0 * w / dec, 1) if dec else 0.0,
                    "non_tie_ci95_pct": [round(100.0 * ci_lo, 1), round(100.0 * ci_hi, 1)],
                    "binomial_p_two_sided": round(p_val, 4),
                },
                "sharpness": {
                    "open_vsqa_win": sh["win"], "tie": sh["tie"], "bf16_sla_win": sh["loss"], "total": sh["total"],
                    "non_tie_win_pct": round(100.0 * sh["win"] / sh_dec, 1) if sh_dec else 0.0,
                    "binomial_p_two_sided": round(_exact_two_sided_binomial_p(sh["win"], sh_dec), 4),
                },
            }
            lbl = comp.replace("_", r"\_")
            o = summary[comp]["overall"]
            latex_rows.append(
                f"{lbl} & {w} / {t} / {l} & {o['win_or_tie_pct']:.1f}\\% & "
                f"{o['non_tie_win_pct']:.1f}\\% & [{o['non_tie_ci95_pct'][0]:.1f}, {o['non_tie_ci95_pct'][1]:.1f}]\\% & {o['binomial_p_two_sided']:.4f} \\\\"
            )

        return JSONResponse({
            "n_raters": len(rater_counts),
            "per_rater_votes": dict(rater_counts),
            "total_votes": len(latest),
            "unique_pairs_covered": f"{len(covered_all)}/{len(manifest)}",
            "comparisons": summary,
            "latex_rows": latex_rows,
        })

    return fapp
