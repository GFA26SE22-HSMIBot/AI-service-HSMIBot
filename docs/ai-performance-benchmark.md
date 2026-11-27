# AI Performance Benchmark Report

**Status:** Baseline (SCRFD-10G) + **P1 rebench (SCRFD-2.5G)** MEASURED 2026-11-26.  
**Hardware (declared):** VPS 5 cores / 6 GB; AI container **3.0 CPU / 2 GB**; Pi 5 8 GB; Aurora ~640×400 @ ~15 FPS MJPEG.

---

## 1. Methodology (required for all future runs)

1. Warm-up: ≥30s inference after model load.  
2. Duration: **60–120s** per cell.  
3. Prefer **fixed JPEG replay** or recorded MJPEG segment for fair compares.  
4. Hold Docker CPU/RAM limits constant.  
5. Record: configured FPS, achieved FPS, P50/P95/P99 stage latency, CPU%, RSS, queue depth, drops, HTTP errors.  
6. **No face embeddings in logs.**  
7. Tag each row: `MEASURED` | `HISTORICAL` | `NOT_RUN`.

Tooling: `scripts/audit_effective_runtime.py`, `scripts/benchmark_live_matrix.py`.

---

## 2. Runtime snapshot at audit (2026-11-26 ~10:16 UTC)

| Metric | Value | Tag |
|--------|-------|-----|
| AI container CPU | ~1.6% | MEASURED (idle) |
| AI RSS | ~377 MiB / 2 GiB | MEASURED |
| BE RSS | ~935 MiB | MEASURED |
| Track relay / Recognized / Fire ingest (30m) | 0 / 0 / 0 | MEASURED (idle / no faces) |
| Models | SCRFD-10G + MBF + YOLOv8n 640 | MEASURED |
| Threads SCRFD / MBF / YOLO | 1 / 2 / 1 | MEASURED |
| LIVE_SAMPLE_FPS / FIRE_FPS | 2 / 2 | MEASURED |

Idle snapshot **cannot** be used as load benchmark.

---

## 3. Historical measurements (prior work)

### 3.1 P2 soak 2026-11-25 (~30 min) — `docs/p2-fps-soak.md`

| Metric | Value | Tag |
|--------|-------|-----|
| Config | SAMPLE_FPS=2, FIRE_FPS=2, IDLE=1 | HISTORICAL |
| face-ai CPU avg / max | ~183% / 257% of process (quota 3 CPUs) | HISTORICAL |
| face-ai RSS | ~400–420 MiB | HISTORICAL |
| Verdict | Keep FPS=2; do not raise to 3 until avg CPU &lt;~150% | HISTORICAL |
| Open | Fire media ownership; MP4 attach mutex/401 | HISTORICAL |

### 3.2 Live diagnose 2026-11-26 (same session as smoke/face debug)

| Metric | Value | Tag |
|--------|-------|-----|
| Face heartbeat measured FPS | ~0.3–0.5 under load | HISTORICAL |
| Faces present | yes (2–5) | HISTORICAL |
| Gallery entries | 11 | HISTORICAL |
| Recognition outcomes sampled | UNKNOWN sim≈0.05–0.08 (not KNOWN) | HISTORICAL |
| Track relay 400 | heavy before restart; cleared after | HISTORICAL |
| SCRFD-2.5G / 500M | — | **NOT_RUN** |
| Thread matrix A–E | — | **NOT_RUN** |
| Fire resolution 320/416/640/native | — | **NOT_RUN** |
| Fire conf sweep | — | **NOT_RUN** |
| Match threshold sweep / FAR-FRR | — | **NOT_RUN** |
| Matrix A–F (this doc §4) | — | **NOT_RUN** |

---

## 4. Matrix A–F — MEASURED 2026-11-26 (VPS offline replay)

**Method:** `scripts/benchmark_live_matrix.py` in sibling container `--cpus=3.0 --memory=2g`, same limits as prod AI.  
**Frames:** 11 JPEGs under `/opt/hsmibot-face-ai/bench_frames` (live UI captures + FE samples + InsightFace `t1.jpg`). **Pi MJPEG was down** (connection refused) — not a live patrol recording.  
**Caveats:** Sequential face→fire in one process (prod runs parallel workers). Mode B still **loads** MBF weights at startup (FaceEngine) but does not embed. Raw JSON: `docs/bench_results_20261126/`.

| Test | Face Det | Recog | Fire | Evidence | Achieved FPS | Face det P50/P95 ms | Embed P50/P95 ms | Fire P50/P95 ms | Faces/FireHits | Status |
|------|----------|-------|------|----------|-------------:|---------------------:|-----------------:|----------------:|---------------:|--------|
| A | OFF | OFF | OFF | OFF | 96.7 | — | — | — | 0/0 | **MEASURED** |
| B | ON | OFF | OFF | OFF | **0.41** | 2486 / 2879 | — | — | 14/0 | **MEASURED** |
| C | ON | ON | OFF | OFF | **0.38** | 2606 / 3030 | **83 / 98** | — | 14/0 (4 embeds) | **MEASURED** |
| D | OFF | OFF | ON | OFF | **0.84** | — | — | 1200 / 1483 | 0/9 | **MEASURED** |
| E | ON | ON | ON | OFF | **0.28** | 2374 / 3274 | 121 / 264 | 1019 / 1608 | 8/3 | **MEASURED** |
| F | ON | ON | ON | JPEG | **0.27** | 2460 / 2848 | 69 / 322 | 1192 / 1418 | 8/3 | **MEASURED** |

**Read-out vs targets (≥3 FPS face/fire):** offline SCRFD-10G@640 alone ≈ **0.4 FPS**; fire YOLO@640 alone ≈ **0.84 FPS**; concurrent ≈ **0.28 FPS**. Bottleneck is **SCRFD-10G detection (~2.4–3.3s P95)**, not MBF embed (~70–100ms typical) or JPEG evidence (~17ms).

Warm-up 15s; timed window 60s (A=20s).

---

## 4b. Matrix A–F — MEASURED 2026-11-26 P1 (SCRFD-2.5G production)

**Change:** Detector swapped to **SCRFD-2.5G** (`scrfd_2.5g_bnkps.onnx` + MBF); TTL/sticky/runtime knobs applied. Same frames + `--cpus=3.0 --memory=2g`. Warm-up 10s; timed **45s**. Raw: `docs/bench_results_20261126_p1/`.

| Test | Face Det | Recog | Fire | Evidence | Achieved FPS | Face det P50/P95 ms | Embed P50/P95 ms | Fire P50/P95 ms | Faces/FireHits | Status |
|------|----------|-------|------|----------|-------------:|---------------------:|-----------------:|----------------:|---------------:|--------|
| A | OFF | OFF | OFF | OFF | 96.9 | — | — | — | 0/0 | **MEASURED** |
| B | ON | OFF | OFF | OFF | **2.16** | 405 / 730 | — | — | 63/0 | **MEASURED** |
| C | ON | ON | OFF | OFF | **2.12** | 431 / 672 | **118 / 170** | — | 57/0 | **MEASURED** |
| D | OFF | OFF | ON | OFF | **0.90** | — | — | 1120 / 1284 | 0/7 | **MEASURED** |
| E | ON | ON | ON | OFF | **0.62** | 385 / 749 | 119 / 155 | 1170 / 1413 | 15/5 | **MEASURED** |
| F | ON | ON | ON | JPEG | **0.67** | 367 / 664 | 116 / 159 | 1042 / 1301 | 21/5 | **MEASURED** |

**Delta vs §4 (10G):** Mode B **0.41 → 2.16 FPS** (~5.3×); det P50 **2486 → 405 ms**. Fire YOLO unchanged (~0.9 FPS). Concurrent E/F still &lt;1 FPS — next bottleneck is **fire@640**, not SCRFD.

**Gallery note:** Detector file change updates ONNX fingerprint. BE **lazy re-embeds** from private enrollment photos (no user re-upload). P1b verified: FP `08bd6e72…` READY 10 members + 1 visitor; prior FP rows retained. See `docs/p1b-post-deploy-report.md`.

---

## 5. Model comparison templates

### 5.1 Face detector @ DET_SIZE=640

| Model | Infer ms P50/P95 | Achieved FPS | CPU | RAM | Small-face recall bins | Status |
|-------|------------------|--------------|-----|-----|------------------------|--------|
| SCRFD-10G-KPS (pre-P1) | 2020 / 2602 (bake-off B) | 0.50 | — | — | same-set faces/frame ≈0.61 | **MEASURED** bake-off |
| SCRFD-2.5G-KPS (**prod**) | 545 / 829 (bake-off); 405 / 730 (matrix B) | 1.84–2.16 | — | — | same-set faces/frame ≈0.60 | **MEASURED** + deployed |
| SCRFD-500M-KPS | | | | | | NOT_RUN |

Size bins: &lt;24, 24–31, 32–39, 40–59, 60–79, ≥80 px (short side).

### 5.2 Fire input

| Input | Latency P50 | FPS | CPU | Small-fire recall | Status |
|-------|------------:|----:|-----|-------------------|--------|
| 320 letterbox (`*_320.onnx`) | 224 ms | **4.40** | — | NOT_RUN (no labeled set) | **MEASURED** P1b |
| 416 letterbox | | | | | NOT_RUN (no ONNX) |
| 640 letterbox (current) | 1058 ms | **0.94** | — | NOT_RUN labeled | **MEASURED** P1b |
| Native pad 640×416 | | | | | NOT_RUN (fixed 640 ONNX) |

### 5.3 Thread matrix (container 3 CPU)

| Test | SCRFD | MBF | YOLO | Face FPS | Fire FPS | CPU throttle | Status |
|------|------:|----:|-----:|----------|----------|--------------|--------|
| A | 1 | 1 | 1 | | | | NOT_RUN |
| B | 2 | 1 | 1 | | | | NOT_RUN |
| C | 1 | 2 | 1 | | | | NOT_RUN (≈current) |
| D | 1 | 1 | 2 | | | | NOT_RUN |
| E | 2 | 2 | 2 | | | | NOT_RUN |

---

## 6. Accuracy (not claimed PASS)

| Dataset | Metric | Result | Status |
|---------|--------|--------|--------|
| Live members | Known recall | | NOT_RUN |
| Strangers | Unknown recall / FA alert rate | | NOT_RUN |
| Quality rejects | UNVERIFIED rate | | NOT_RUN |
| Fire true/false set | Precision/recall @ conf | | NOT_RUN |

Partial historical: sampled live UNKNOWN with **very low similarity (~0.05)** — suggests non-member or bad crop, not calibrated FAR/FRR.

---

## 7. How to run next (no prod policy change)

```bash
# Inside AI container or venv with app on PYTHONPATH
python scripts/audit_effective_runtime.py
# Replay directory of JPEGs; toggles via env for A–F (see script help)
python scripts/benchmark_live_matrix.py --help
```

P1 detector + overlay knobs are already deployed (2026-11-26). Raise `LIVE_SAMPLE_FPS` only after a loaded soak shows CPU headroom.
