# P1b Post-Deploy Report (no-robot pass)

**Date:** 2026-11-26  
**Scope:** Tasks that do **not** require Pi/robot live stream. Robot-dependent E2E deferred.

---

## 1. Gallery restore — MEASURED

### Fingerprint root cause

Loaded fingerprint (`FaceEngine.load`) =  
`sha256( sha256(detector.onnx) + "|" + sha256(recognizer.onnx) )`.

| Included | Not included |
|----------|--------------|
| Detector ONNX bytes (SCRFD-2.5G vs 10G) | Alignment math / `det_size` |
| Recognizer ONNX bytes (MBF unchanged) | Preprocess thresholds (`MIN_FACE_SIZE`, quality) |
| | `face_model_version` string (settings name-hash only) |

P1 detector swap changed detector bytes → fingerprint changed even though **MBF weights unchanged**.  
Settings `effective_model_fingerprint` (name-string hash) is **not** what gallery uses.

### Restore mechanism (already in BE)

`FaceGallery.load(houseId, fingerprint)` and visitor path in `LiveGalleryService`:

1. Resolve **current** fingerprint from AI `/internal/v1/models` (via `FaceAiClient.modelFingerprint()`).
2. For each registered enrollment image / active visitor without a row for that fingerprint → `ai.analyze(stored JPEG)` → insert embedding.
3. **Old fingerprint rows kept** (composite key includes fingerprint) → rollback-safe.

### Measured restore (VPS)

| Check | Result | Tag |
|-------|--------|-----|
| Gateway gallery `GET …/robots/9/live-recognition/gallery` | HTTP 200 in ~1s | MEASURED |
| New FP `08bd6e72…` member READY | **10** | MEASURED |
| New FP visitor READY | **1** (ACTIVE only) | MEASURED |
| Old FP `55338652…` member READY | **15** retained | MEASURED |
| Readiness API | `READY`, expected 10/10 + 1/1 | MEASURED |
| `match_gallery([])` | `UNVERIFIED` / `GALLERY_EMPTY` (not UNKNOWN) | MEASURED |
| Failed refresh (`gallery_available=False`) | `UNVERIFIED` / `GALLERY_UNAVAILABLE` | MEASURED (unit + code) |

**No user re-upload required.** Lazy rebuild from private storage enrollment photos.

### Deployed hardening (this pass)

- Gallery response: `readiness`, `memberImagesExpected/Ready`, `visitorsExpected/Ready`.
- AI: distinguish unavailable vs empty; never alert UNKNOWN on unavailable/empty gallery (`live_report_unverified=false`).
- Ops fix: `LIVE_BACKEND_URL` → `http://hsmibot-be:8080` (bridge `172.17.0.1` broke gallery refresh after BE recreate).

### Deferred (needs robot / live faces)

KNOWN / VISITOR / UNKNOWN / UNVERIFIED **live** overlay + alert paths — gallery is ready; recognition E2E when stream is up.

---

## 2. Concurrent FPS root cause — MEASURED / code audit

### What Mode E/F actually measure

`scripts/benchmark_live_matrix.py` `one_cycle()` runs **sequentially in one process**:

1. SCRFD detect  
2. MBF embed (≤1 face)  
3. YOLO fire  
4. (F) JPEG encode  

`achieved_fps = frames_processed / wall_time` = **full pipeline cycles / sec**, not parallel worker FPS.

### Numbers (P1, SCRFD-2.5G, same 11 JPEGs, 45s)

| Mode | Achieved FPS | Face det P50 | Embed P50 | Fire P50 | Interpretation |
|------|-------------:|-------------:|----------:|---------:|----------------|
| B | **2.16** | 405 ms | — | — | Face detect only |
| C | **2.12** | 431 ms | 118 ms | — | Detect + embed |
| D | **0.90** | — | — | 1120 ms | Fire only |
| E | **0.62** | 385 ms | 119 ms | 1170 ms | Sequential B+C+D |
| F | **0.67** | 367 ms | 116 ms | 1042 ms | E + JPEG ~17 ms |

**Arithmetic check (E):** ~385 + 119 + 1170 ≈ **1674 ms/cycle** → ~0.60 FPS ≈ measured **0.62**.  
So E/F are **not** “face FPS while fire runs in parallel”; they are **serial sum**.

### Production vs offline harness

| | Offline E/F | Production |
|--|-------------|------------|
| Face worker | same process | `live-tracking` + `live-arcface` threads |
| Fire worker | same process after face | **separate** `live-fire` thread |
| Shared | one ONNX runtime contention if co-located | **same 3 CPUs** — real contention exists |
| Frame buffer | local JPEG loop | shared MJPEG `LatestFrameBuffer` |

**Conclusion:** Do **not** treat E/F 0.6 FPS as production concurrent face FPS.  
Independent budgets: face detect ~2.1 FPS offline; fire ~0.9 FPS offline; concurrent **CPU contention** still real but must be measured with dual-worker soak (deferred / NOT_RUN this pass).

### Not measured this pass

Queue wait, CPU steal, ONNX thread matrix A–E, gateway/evidence blocking under load → **NOT_RUN** (need instrumented soak with robot or dual-process harness).

---

## 3. Detector comparison (already P1)

| Detector | Mode B FPS | Det P50 | Status |
|----------|-----------:|--------:|--------|
| SCRFD-10G | 0.41–0.50 | ~2.0–2.5 s | MEASURED (pre-P1 / bake-off) |
| SCRFD-2.5G (**prod**) | 1.84–2.16 | ~0.40–0.55 s | MEASURED + deployed |

---

## 4. YOLO input comparison — MEASURED / NOT_RUN

Conf held at **0.1**. Sibling container `--cpus=3 --memory=2g`. Frames: same `bench_frames` (mostly non-fire UI crops → hit counts **not** used for recall).

| Case | FPS | Latency P50 | Fire hits (this set) | Tag |
|------|----:|------------:|---------------------:|-----|
| letterbox **640** (`fire_smoke_yolov8n.onnx`) | **0.94** | 1058 ms | (see JSON) | MEASURED |
| letterbox **320** (`fire_smoke_yolov8n_320.onnx`) | **4.40** | 224 ms | (see JSON) | MEASURED |
| letterbox **416** | — | — | — | **NOT_RUN** (no ONNX on disk) |
| native **640×416** | — | — | — | **NOT_RUN** (prod ONNX fixed 640×640; `supports_native=false`) |

**Production unchanged.** Candidate for approval later: try 320 pack only after small-fire recall set is measured.

Raw: `docs/bench_results_20261126_p1b/fire_input.json`.

---

## 5. ONNX threads

**NOT_RUN** this pass (no thread matrix re-run).

---

## 6. FPS / latency before → after (face)

| | Before (10G) | After (2.5G) |
|--|-------------:|-------------:|
| Mode B FPS | 0.41 | 2.16 |
| Det P50 | ~2486 ms | ~405 ms |
| Mode D fire FPS | 0.84 | 0.90 |
| Offline E “FPS” | 0.28 | 0.62 (still serial) |

---

## 7. Accuracy trade-offs

| Item | Status |
|------|--------|
| Gallery rebuild from enrollment | PASS (counts + readiness) |
| Live KNOWN/VISITOR/UNKNOWN | **NOT_RUN** (robot) |
| SCRFD-2.5G small-face recall bins | **NOT_RUN** |
| Fire 320 vs 640 small-fire recall | **NOT_RUN** (need labeled fire set) |
| Threshold sweeps | **NOT_RUN** (deferred; no prod change) |

---

## 8. Regression (no-robot)

| Item | Status |
|------|--------|
| Smoke-only vision | PASS (prior deploy) |
| Gallery READY after FP change | PASS |
| Old embeddings retained | PASS |
| UNKNOWN suppressed on empty/unavailable gallery | PASS (code + unit) |
| MP4 V76 / attachVideo | code PASS prior; **live E2E NOT_RUN** |
| Overlay flicker / stale 400 / identity swap | **NOT_RUN** (robot) |
| 60 min soak | **NOT_RUN** |

---

## 9. Proposed next production config (needs your approval)

| Knob | Current | Proposal | Blocked on |
|------|---------|----------|------------|
| Fire letterbox size / pack | 640 | Candidate **320** only after recall bench | Fire labeled set |
| Native 640×416 | N/A | Export **dynamic** ONNX first | Export + bench |
| FE sticky | 1 s | Candidate **2–3 s** if live face FPS &lt;1 under real dual workers — **not** 20 s | Live overlay observe |
| `LIVE_SAMPLE_FPS` | 2 | Keep until soak CPU | Soak |
| Face thresholds | profile 0.40/0.06/0.22 | Keep until gallery+live FAR/FRR | Live set |
| Fire conf | 0.1 | Keep until FP sweep | Fire set |

---

## 10. Rollback

| Layer | Action |
|-------|--------|
| Detector | Restore `_rollback/scrfd_10g_bnkps.onnx` into `antelopev2_mbf`, revert profile filename, recreate face-ai |
| Gallery | Old FP embeddings still in DB; AI fingerprint rollback auto-selects them |
| BE | `hsmibot-be-prev-gallery` / prior tags |
| FE sticky | Revert `TRACK_STALE_MS` if needed |

---

## Task 5 overlay — code audit only (no robot)

| Topic | Finding |
|-------|---------|
| FE sticky 1 s vs offline concurrent ~0.6 Hz | Inter-update ~1.7 s → **boxes can clear before next track batch** (flicker risk). Do **not** jump to 20 s; candidate 2–3 s after live observe. |
| Empty track batch | FE **keeps** last boxes until sticky expiry (does not wipe on empty). |
| AI track TTL 2 s | Independent of FE sticky; holds track state server-side. |
| Stale overwrite | ArcFace drops result if `gallery_version` changes mid-job. |
| TRACK_FRAME_STALE 400 | BE window [-30s,+5s]; needs live relay to measure rate → NOT_RUN. |

---

## Deferred until robot on

- Live overlay flicker / identity swap / stale 400 rate  
- Threshold FAR/FRR + fire FP sweep  
- Dual-worker concurrent FPS instrumentation  
- Full E2E matrix + 60 min soak  
- Async MP4 attach under real fire alert  
