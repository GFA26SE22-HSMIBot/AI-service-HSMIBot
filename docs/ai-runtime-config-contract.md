# AI Runtime Config Contract

**Purpose:** Single table of Face / Fire / Overlay / Alert / Evidence knobs.  
**As of:** 2026-11-26 **P1 applied** (SCRFD-2.5G + overlay/TTL knobs + MP4 ownership fix).

Legend for Proposed: `KEEP` | `DEPLOYED` | `CANDIDATE` | `FORBIDDEN` until data.

| Parameter | Current runtime (VPS) | Proposed | Reason | Benchmark evidence | Impact |
|-----------|----------------------|----------|--------|--------------------|--------|
| Detector | **SCRFD-2.5G-KPS** | `DEPLOYED` | Bake-off vs 10G | Mode B 0.50→1.84–2.16 FPS | FPS; new fingerprint |
| Recognizer | MobileFaceNet W600K | `KEEP` | Task constraint; no dual ArcFace | — | — |
| `DET_SIZE` | 640 | `KEEP` | Far-face budget | Prior far-range notes | Latency |
| `MIN_FACE_SIZE` | 24 | `KEEP` baseline then sweep | Detection floor ≠ recognition | NOT_RUN sweep | Overlay density |
| `MIN_RECOGNITION_SIZE` | 32 | `KEEP` then sweep 32/40/48 | Do not use to hide boxes | NOT_RUN | UNKNOWN vs UNVERIFIED |
| `MIN_QUALITY_SCORE` | 0.30 | `KEEP` then 0.25–0.40 | Avoid lowering only for UNKNOWN volume | NOT_RUN | False strangers |
| `LIVE_SAMPLE_FPS` | 2 | `CANDIDATE` 3 if soak CPU OK | Target face FPS ≥3 | P1 offline B≈2.2; soak pending | CPU |
| `LIVE_IDLE_FPS` | 1 | `KEEP` | Idle waste | — | CPU |
| `LIVE_FIRE_FPS` | 2 | `CANDIDATE` after fire latency work | Concurrent budget | P1 D≈0.9 | CPU |
| `LIVE_KNOWN_MIN_SIMILARITY` | **0.40** (profile) | `KEEP` then sweep 0.35–0.55 | Env 0.45 is misleading | NOT_RUN FAR/FRR | Identity errors |
| `LIVE_KNOWN_MIN_MARGIN` | **0.06** | `KEEP` then 0.04–0.10 | Between distinct identities | NOT_RUN | Ambiguous band |
| `LIVE_UNKNOWN_MAX_SIMILARITY` | **0.22** | `KEEP` then 0.15–0.30 | Must stay &lt; known | NOT_RUN | Stranger FA |
| `LIVE_UNKNOWN_CONFIRM_VOTES` | 1 | `KEEP` | Business rule | Measure FA rate | Alert latency |
| `LIVE_UNKNOWN_STABLE_SEC` | 0 | `KEEP` | No extra gate without approval | — | — |
| `LIVE_RECOGNITION_JOB_MAX_AGE_SEC` | **2** | `DEPLOYED` | Prefer fresh faces | P1 applied | Dropped jobs |
| `LIVE_RECOGNITION_REVERIFY_SEC` | **2** | `DEPLOYED` | Label freshness | P1 applied | CPU |
| `LIVE_RECOGNITION_RETRY_SEC` | **1** | `DEPLOYED` | UNVERIFIED recovery | P1 applied | Queue pressure |
| `LIVE_RECOGNITION_CACHE_TTL_SEC` | **3** | `DEPLOYED` | Stale names | P1 applied | Flicker vs wrong name |
| `LIVE_TRACK_TTL_SEC` | **2** | `DEPLOYED` | Align with mobile camera | P1 applied | Ghost boxes |
| `LIVE_ACTIVE_HOLD_SEC` | **1** | `DEPLOYED` | Idle FPS switch | P1 applied | CPU |
| FE `TRACK_STALE_MS` | **1000** | `DEPLOYED` | Task §9 | P1 FE image | Overlay UX |
| `LIVE_FIRE_ALERT_LABELS` | **`fire`** | `DEPLOYED` | Smoke vision removed | Runtime check | Smoke=0 |
| `LIVE_FIRE_CONFIDENCE_THRESHOLD` | 0.1 | `CANDIDATE` sweep 0.1–0.6 | FP vs miss | NOT_RUN | Fire FA/FN |
| `LIVE_FIRE_FIRE_CONFIRM_HITS` | 1 | `KEEP` (plan A) until data | Fast fire alert | NOT_RUN plan B | Latency |
| `LIVE_FIRE_INPUT_SIZE` / mode | 640 letterbox | `CANDIDATE` 320/416/native | Detail vs FPS | P1 fire still ~1.1s | Small fire |
| `ONNX_INTRA_OP_THREADS` | 1 | Matrix A–E | Contention | NOT_RUN | Throughput |
| `ONNX_RECOGNITION_THREADS` | 2 | Matrix A–E | Contention | NOT_RUN | Throughput |
| `FIRE_ONNX_THREADS` | 1 | Matrix A–E | Contention | NOT_RUN | Throughput |
| Face alert cooldown (BE) | PT60S | `KEEP` audit stacking | Dedup | — | Missed alerts? |
| Fire alert cooldown (BE) | PT120S | `KEEP` audit stacking | Dedup | — | Same |
| AI evidence interval face/fire | 30s / 60s | Audit multi-layer cooldown | — | — | Block new? |
| BE track stale window | [-30s,+5s] | `FORBIDDEN` widen without root-cause | Masks backlog | — | Overlay spam |
| JPEG-first / async MP4 | on | `DEPLOYED` + ownership fix | Alert-first | V76 `video_media_id` | Evidence integrity |
| Gallery refresh | **5s** | `DEPLOYED` | Revoke latency | P1 applied | Stale VISITOR |

### Priority cleanup (ops)

1. Remove stale `.env` R100 filenames / unused smoke confirm once fire-only deployed.  
2. Document that **profile thresholds win** over `LIVE_KNOWN_*` env when `RECOGNIZER_PROFILE` set.  
3. Prefer quoting **loaded fingerprint** from `/internal/v1/models`, not settings name-hash.  
4. After SCRFD-2.5G fingerprint change: **lazy rebuild from enrollment photos** (P1b READY). Keep old FP rows for rollback.

### Rollback

- Detector: restore `/opt/hsmibot-face-ai/models/_rollback/scrfd_10g_bnkps.onnx` into `antelopev2_mbf`, revert profile to `scrfd_10g_bnkps.onnx`, recreate face-ai.  
- Overlay: FE `TRACK_STALE_MS=20000`; AI `LIVE_TRACK_TTL_SEC=15`.  
- BE: `hsmibot-be-prev-p1` / prior `fireonly` image.  
