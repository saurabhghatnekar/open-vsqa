#!/usr/bin/env python3
"""
Open-VSQA Blinded Human A/B Video Evaluation Tool
=================================================
Zero-dependency local web application + statistical analyzer for genuine,
double-blind human preference evaluation of generated 14B videos.

Usage:
  1. Download & extract the blinded MP4 bundle from Modal volume (kept gitignored):
       mkdir -p data/human_ab
       modal volume get --profile ghatnekar-saurabh stream-renders-itself-cache \
           human_ab_bundle.tar.gz data/human_ab/human_ab_bundle.tar.gz
       tar -xzf data/human_ab/human_ab_bundle.tar.gz -C data/human_ab/

  2. Launch the blinded A/B evaluation server:
       python3 scripts/human_ab_study.py --bundle-dir data/human_ab/human_ab_pairs --port 8765

  3. Analyze collected votes & generate exact binomial p-values + LaTeX table:
       python3 scripts/human_ab_study.py --bundle-dir data/human_ab/human_ab_pairs --analyze
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import parse_qs, urlparse


def exact_two_sided_binomial_p(k: int, n: int) -> float:
    """Exact two-sided binomial p-value under H0: p = 0.5 (no scipy required)."""
    if n <= 0:
        return 1.0
    lo = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(0, lo + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def analyze_votes(manifest_path: Path, votes_path: Path) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    by_id = {m["pair_id"]: m for m in manifest}

    # Keep latest vote per (rater, pair_id)
    latest: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if votes_path.exists():
        for line in votes_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            latest[(rec["rater"], rec["pair_id"])] = rec

    by_comp: Dict[str, Dict[str, int]] = defaultdict(lambda: {"win": 0, "tie": 0, "loss": 0, "total": 0})
    sharp_by_comp: Dict[str, Dict[str, int]] = defaultdict(lambda: {"win": 0, "tie": 0, "loss": 0, "total": 0})
    raters = set()

    for (rater, pid), rec in latest.items():
        if pid not in by_id:
            continue
        raters.add(rater)
        m = by_id[pid]
        comp = m["comparison"]

        def _tally(choice: str, bucket: Dict[str, int]):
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

        _tally(rec.get("overall", ""), by_comp[comp])
        if rec.get("sharpness"):
            _tally(rec["sharpness"], sharp_by_comp[comp])

    report: Dict[str, Any] = {
        "n_raters": len(raters),
        "raters": sorted(raters),
        "total_votes": len(latest),
        "comparisons": {},
    }

    for comp, stats in sorted(by_comp.items()):
        w, t, l, tot = stats["win"], stats["tie"], stats["loss"], stats["total"]
        decisive = w + l
        win_or_tie = w + t
        p_dec = exact_two_sided_binomial_p(w, decisive)
        ci_lo, ci_hi = wilson_ci95(w, decisive) if decisive > 0 else (0.0, 1.0)
        sh = sharp_by_comp.get(comp, {"win": 0, "tie": 0, "loss": 0, "total": 0})
        sh_dec = sh["win"] + sh["loss"]
        report["comparisons"][comp] = {
            "overall": {
                "method_win": w,
                "tie": t,
                "bf16_win": l,
                "total": tot,
                "win_or_tie_pct": round(100.0 * win_or_tie / tot, 1) if tot else 0.0,
                "non_tie_win_pct": round(100.0 * w / decisive, 1) if decisive else 0.0,
                "non_tie_ci95_pct": [round(100.0 * ci_lo, 1), round(100.0 * ci_hi, 1)],
                "binomial_p_two_sided": round(p_dec, 4),
            },
            "sharpness": {
                "method_win": sh["win"],
                "tie": sh["tie"],
                "bf16_win": sh["loss"],
                "total": sh["total"],
                "non_tie_win_pct": round(100.0 * sh["win"] / sh_dec, 1) if sh_dec else 0.0,
                "binomial_p_two_sided": round(exact_two_sided_binomial_p(sh["win"], sh_dec), 4),
            },
        }
    return report


def format_latex_table(report: Dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Double-blind human A/B preference study against native BF16 SLA ($n="
        + str(report["total_votes"])
        + r"$ judgments across "
        + str(report["n_raters"])
        + r" raters). Two-sided exact binomial $p$-value tests $H_0$: 50\% non-tie preference.}",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Method vs.\ BF16 SLA & Win / Tie / Loss & Win+Tie (\%) & Non-Tie Win (\%) & 95\% CI & $p$-value \\",
        r"\midrule",
    ]
    for comp, d in report["comparisons"].items():
        o = d["overall"]
        lbl = comp.replace("_", r"\_")
        lines.append(
            f"{lbl} & {o['method_win']} / {o['tie']} / {o['bf16_win']} & "
            f"{o['win_or_tie_pct']:.1f}\\% & {o['non_tie_win_pct']:.1f}\\% & "
            f"[{o['non_tie_ci95_pct'][0]:.1f}, {o['non_tie_ci95_pct'][1]:.1f}]\\% & {o['binomial_p_two_sided']:.4f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Open-VSQA Blinded Human A/B Video Evaluation</title>
<style>
  :root {
    --bg: #0f1117; --card: #181c26; --border: #2a3142;
    --text: #e8ecf5; --muted: #8e98ad; --accent: #4f8cff;
    --good: #22c55e; --tie: #eab308;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    background: var(--bg); color: var(--text); padding: 20px;
  }
  .wrap { max-width: 1320px; margin: 0 auto; }
  header {
    display: flex; justify-content: space-between; align-items: center;
    padding-bottom: 14px; border-bottom: 1px solid var(--border); margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 19px; font-weight: 600; }
  .badge { background: #1e293b; border: 1px solid var(--border); border-radius: 999px; padding: 5px 12px; font-size: 13px; color: var(--muted); }
  .prompt-box {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 18px; margin-bottom: 16px;
  }
  .prompt-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 4px; }
  .prompt-text { font-size: 15px; line-height: 1.45; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
  .vid-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px; text-align: center;
  }
  .vid-card h2 { margin: 0 0 8px 0; font-size: 14px; color: var(--muted); letter-spacing: 0.04em; }
  video { width: 100%; border-radius: 6px; background: #000; display: block; }
  .controls {
    display: flex; gap: 10px; justify-content: center; align-items: center;
    margin-bottom: 16px; flex-wrap: wrap;
  }
  button {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 18px; font-size: 14px; font-weight: 500;
    cursor: pointer; transition: all 0.12s ease;
  }
  button:hover { border-color: var(--accent); background: #212838; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  button.vote-btn { min-width: 190px; padding: 14px 20px; font-size: 15px; }
  button.vote-btn.selected { border-color: var(--good); background: rgba(34, 197, 94, 0.16); color: #bbf7d0; }
  button.tie-btn.selected { border-color: var(--tie); background: rgba(234, 179, 8, 0.16); color: #fef08a; }
  .vote-panel {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px; text-align: center;
  }
  .vote-row { display: flex; gap: 12px; justify-content: center; margin: 10px 0 14px; flex-wrap: wrap; }
  .sub-label { font-size: 12px; color: var(--muted); margin-top: 8px; }
  .kbd { background: #0b0d12; border: 1px solid var(--border); border-radius: 4px; padding: 1px 6px; font-size: 11px; color: var(--muted); margin-left: 6px; }
  .login-card { max-width: 480px; margin: 70px auto; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 28px; }
  input[type=text] { width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border); background: #0f1117; color: var(--text); font-size: 15px; margin: 10px 0 16px; }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <div id="loginView" class="login-card">
    <h1 style="margin-bottom:8px;">Open-VSQA Blinded A/B Video Study</h1>
    <p style="color:var(--muted); font-size:14px; line-height:1.5;">
      You will watch side-by-side pairs of generated 14B videos (randomized Left/Right order, method identities hidden) and judge which video looks better overall and which preserves finer sharpness/detail.
    </p>
    <label style="font-size:13px; color:var(--muted);">Rater ID / Initials</label>
    <input id="raterInput" type="text" placeholder="e.g., rater_01" />
    <button class="primary" style="width:100%;" onclick="startStudy()">Start Blinded Evaluation</button>
  </div>

  <div id="studyView" class="hidden">
    <header>
      <h1>Open-VSQA Double-Blind A/B Evaluation</h1>
      <div style="display:flex; gap:10px; align-items:center;">
        <span id="raterBadge" class="badge"></span>
        <span id="progressBadge" class="badge"></span>
      </div>
    </header>

    <div class="prompt-box">
      <div class="prompt-label" id="catLabel">Prompt</div>
      <div class="prompt-text" id="promptText"></div>
    </div>

    <div class="grid">
      <div class="vid-card">
        <h2>VIDEO A (LEFT)</h2>
        <video id="vidA" loop muted playsinline preload="auto"></video>
      </div>
      <div class="vid-card">
        <h2>VIDEO B (RIGHT)</h2>
        <video id="vidB" loop muted playsinline preload="auto"></video>
      </div>
    </div>

    <div class="controls">
      <button onclick="togglePlay()">Play / Pause <span class="kbd">Space</span></button>
      <button onclick="restartBoth()">Sync Restart <span class="kbd">R</span></button>
      <button id="speedBtn" onclick="toggleSpeed()">Speed: 1.0x</button>
    </div>

    <div class="vote-panel">
      <div class="prompt-label">1. Overall Visual Quality & Prompt Faithfulness (Required)</div>
      <div class="vote-row">
        <button id="ovA" class="vote-btn" onclick="pickOverall('A')">Prefer Video A <span class="kbd">A</span></button>
        <button id="ovT" class="vote-btn tie-btn" onclick="pickOverall('tie')">Tie / Indistinguishable <span class="kbd">T</span></button>
        <button id="ovB" class="vote-btn" onclick="pickOverall('B')">Prefer Video B <span class="kbd">B</span></button>
      </div>

      <div class="prompt-label">2. Fine Edge Sharpness & Texture Detail (Optional)</div>
      <div class="vote-row">
        <button id="shA" onclick="pickSharp('A')">A Sharper <span class="kbd">1</span></button>
        <button id="shT" onclick="pickSharp('tie')">Equal Sharpness <span class="kbd">2</span></button>
        <button id="shB" onclick="pickSharp('B')">B Sharper <span class="kbd">3</span></button>
      </div>

      <div style="margin-top:12px;">
        <button id="submitBtn" class="primary" onclick="submitVote()" disabled>Save Vote & Next Pair <span class="kbd">Enter</span></button>
      </div>
      <div class="sub-label">Double-blind protocol: left/right assignment is randomized per pair and hidden until the session finishes.</div>
    </div>
  </div>

  <div id="doneView" class="login-card hidden" style="max-width:640px;">
    <h1>Session Complete!</h1>
    <p style="color:var(--muted); font-size:14px;">All blinded judgments have been saved to disk. Run <code>python3 scripts/human_ab_study.py --analyze</code> in the terminal to compute exact unblinded win/tie/loss statistics, binomial $p$-values, and the LaTeX paper table.</p>
  </div>
</div>

<script>
let rater = "";
let queue = [];
let idx = 0;
let overallChoice = null;
let sharpChoice = null;
let slowMode = false;
let pairStartMs = 0;

async function startStudy() {
  const val = document.getElementById("raterInput").value.trim();
  if (!val) { alert("Please enter a rater ID."); return; }
  rater = val;
  const resp = await fetch("/api/queue?rater=" + encodeURIComponent(rater));
  const data = await resp.json();
  queue = data.remaining;
  document.getElementById("loginView").classList.add("hidden");
  document.getElementById("raterBadge").textContent = "Rater: " + rater;
  if (queue.length === 0) {
    document.getElementById("doneView").classList.remove("hidden");
    return;
  }
  document.getElementById("studyView").classList.remove("hidden");
  idx = 0;
  loadPair();
}

function loadPair() {
  if (idx >= queue.length) {
    document.getElementById("studyView").classList.add("hidden");
    document.getElementById("doneView").classList.remove("hidden");
    return;
  }
  const p = queue[idx];
  overallChoice = null;
  sharpChoice = null;
  pairStartMs = performance.now();
  updateSelectionUI();
  document.getElementById("progressBadge").textContent = `Pair ${idx + 1} / ${queue.length} remaining`;
  document.getElementById("catLabel").textContent = `Category: ${p.category.toUpperCase()}`;
  document.getElementById("promptText").textContent = p.prompt;
  const vA = document.getElementById("vidA");
  const vB = document.getElementById("vidB");
  vA.src = "/videos/" + encodeURIComponent(p.file_A);
  vB.src = "/videos/" + encodeURIComponent(p.file_B);
  vA.playbackRate = slowMode ? 0.5 : 1.0;
  vB.playbackRate = slowMode ? 0.5 : 1.0;
  Promise.all([vA.play().catch(()=>{}), vB.play().catch(()=>{})]);
}

function updateSelectionUI() {
  for (const [id, v] of [["ovA","A"],["ovT","tie"],["ovB","B"]]) {
    document.getElementById(id).classList.toggle("selected", overallChoice === v);
  }
  for (const [id, v] of [["shA","A"],["shT","tie"],["shB","B"]]) {
    document.getElementById(id).classList.toggle("selected", sharpChoice === v);
  }
  document.getElementById("submitBtn").disabled = !overallChoice;
}

function pickOverall(c) { overallChoice = c; updateSelectionUI(); }
function pickSharp(c) { sharpChoice = c; updateSelectionUI(); }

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
  if (!overallChoice) return;
  const p = queue[idx];
  const elapsed_s = (performance.now() - pairStartMs) / 1000.0;
  await fetch("/api/vote", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      rater, pair_id: p.pair_id, overall: overallChoice,
      sharpness: sharpChoice, elapsed_s: Math.round(elapsed_s * 100) / 100
    }),
  });
  idx += 1;
  loadPair();
}

document.addEventListener("keydown", (e) => {
  if (document.getElementById("studyView").classList.contains("hidden")) return;
  const k = e.key.toLowerCase();
  if (k === "a") pickOverall("A");
  else if (k === "t") pickOverall("tie");
  else if (k === "b") pickOverall("B");
  else if (k === "1") pickSharp("A");
  else if (k === "2") pickSharp("tie");
  else if (k === "3") pickSharp("B");
  else if (k === " ") { e.preventDefault(); togglePlay(); }
  else if (k === "r") restartBoth();
  else if (k === "enter" && overallChoice) submitVote();
});
</script>
</body>
</html>
"""


def run_server(bundle_dir: Path, votes_path: Path, host: str, port: int):
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"manifest.json not found in {bundle_dir}. Extract human_ab_bundle.tar.gz first."
        )
    manifest = json.loads(manifest_path.read_text())
    votes_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def _completed_ids(rater: str) -> set[str]:
        done = set()
        if votes_path.exists():
            for line in votes_path.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("rater") == rater:
                    done.add(rec["pair_id"])
        return done

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, obj: Any, code: int = 200):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/queue":
                qs = parse_qs(parsed.query)
                rater = (qs.get("rater", ["anon"])[0]).strip() or "anon"
                done = _completed_ids(rater)
                # Strip ground-truth labels so client is strictly double-blind!
                rem = [
                    {
                        "pair_id": m["pair_id"],
                        "category": m["category"],
                        "prompt": m["prompt"],
                        "file_A": m["file_A"],
                        "file_B": m["file_B"],
                    }
                    for m in manifest
                    if m["pair_id"] not in done
                ]
                # Deterministic per-rater shuffle order
                rng = random.Random(hash(rater) & 0xFFFFFFFF)
                rng.shuffle(rem)
                self._send_json({"total": len(manifest), "completed": len(done), "remaining": rem})
                return

            if parsed.path.startswith("/videos/"):
                fname = os.path.basename(parsed.path[len("/videos/"):])
                fpath = bundle_dir / fname
                if not fpath.exists() or fpath.suffix.lower() != ".mp4":
                    self.send_error(404)
                    return
                data = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404)

        def do_POST(self):
            if self.path == "/api/vote":
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                rec = {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "rater": str(body["rater"]).strip(),
                    "pair_id": str(body["pair_id"]),
                    "overall": str(body["overall"]),
                    "sharpness": body.get("sharpness"),
                    "elapsed_s": body.get("elapsed_s"),
                }
                with lock:
                    with votes_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                self._send_json({"ok": True})
                return
            self.send_error(404)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Open-VSQA Blinded A/B Study running at http://{host}:{port}")
    print(f"Bundle: {bundle_dir} ({len(manifest)} pairs) | Votes log: {votes_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")


def main():
    ap = argparse.ArgumentParser(description="Open-VSQA Blinded Human A/B Evaluation Tool")
    ap.add_argument("--bundle-dir", type=Path, default=Path("data/human_ab/human_ab_pairs"))
    ap.add_argument("--votes", type=Path, default=Path("data/human_ab/human_ab_votes.jsonl"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--analyze", action="store_true", help="Analyze votes and print stats + LaTeX table")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path for analysis")
    args = ap.parse_args()

    if args.analyze:
        rep = analyze_votes(args.bundle_dir / "manifest.json", args.votes)
        print(json.dumps(rep, indent=2))
        print("\n--- LaTeX Table ---")
        print(format_latex_table(rep))
        if args.json_out:
            args.json_out.write_text(json.dumps(rep, indent=2))
    else:
        run_server(args.bundle_dir, args.votes, args.host, args.port)


if __name__ == "__main__":
    main()
