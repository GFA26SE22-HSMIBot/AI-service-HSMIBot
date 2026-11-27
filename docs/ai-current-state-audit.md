# HSMIBot AI — Current State Audit (P0)

**Audit date:** 2026-11-26 (UTC)  
**Scope:** Face Detection / Recognition + Fire Detection (vision). No Person Detection, no smoke vision product.  
**Method:** Source review (AI / BE / FE / deploy) + readonly probe of VPS effective runtime.  
**Status:** Audit only — no production model/threshold deploy in this step.

---

## 1. Architecture (confirmed from code)

```
Aurora 930 → Pi MJPEG (:8081/stream)
    → AI MjpegClient → LatestFrameBuffer (single shared buffer)
        → FaceWorker  (live-tracking thread + RecognitionWorker + outbound pool)
        → FireWorker  (live-fire thread + outbound/encode pools)
    → BE gateway (/api/gateway/robots/{id}/live-recognition|live-fire/…)
    → STOMP house channel → FE overlay + Incidents
```

| Piece | Location | Notes |
|-------|----------|--------|
| MJPEG pull | `app/live_stream.py` `MjpegClient` | One stream; reconnect loop |
| Shared buffer | `LatestFrameBuffer` | Latest JPEG only; `take_if_newer(seq)` |
| Face worker | `LiveStreamWorker` | Thread `live-tracking` |
| Recognition | `RecognitionWorker` | Thread `live-arcface`; queue capacity 4 |
| Fire worker | `FireLiveWorker` | Thread `live-fire` |
| Face engine | `FaceEngine` + InsightFace | SCRFD + MobileFaceNet sessions |
| Fire engine | `FireSmokeEngine` | YOLOv8n ONNX; smoke class dropped in local tree (not yet on VPS) |
| Lifespan wiring | `app/main.py` | Face starts first (owns MJPEG); fire reuses `frame_buffer` |

**Confirmed:** Face and Fire do **not** open a second MJPEG stream when `LIVE_STREAM_ENABLED=true`.

---

## 2. Effective runtime configuration (VPS 2026-11-26)

**Container:** `hsmibot-face-ai-face-ai-1` — healthy; Docker **cpus=3.0**, **mem=2GiB**.  
**Clocks:** Host / AI / BE UTC aligned at probe time (no skew observed in this sample).

### 2.1 Models (loaded)

| Role | Effective | Source |
|------|-----------|--------|
| Detector | `scrfd_10g_kps` / `scrfd_10g_bnkps.onnx` | `RECOGNIZER_PROFILE=mobilefacenet_w600k` |
| Recognizer | `mobilefacenet_w600k` / `w600k_mbf.onnx` | Profile (env still lists stale `glintr100` / `arcface_r100` filenames) |
| Face version string | `insightface-antelopev2-scrfd_10g_kps-mobilefacenet_w600k` | `/ready` |
| **Loaded fingerprint** | `55338652fa1b1e95…` | `/internal/v1/models` (hash of ONNX bytes) |
| Settings “effective_model_fingerprint” | `3caa007b7e5ac04e…` | Name-string hash — **≠ loaded**; gallery must use AI models API fingerprint |
| Fire model | `fire_smoke/fire_smoke_yolov8n.onnx` | Env + loaded |
| Provider | `CPUExecutionProvider` | Runtime |

### 2.2 Parameter table (priority: Docker override / `.env` / profile / code default)

| Parameter | Code default | MBF profile | Deploy override / `.env` | **Effective runtime** | Winning source |
|-----------|-------------|-------------|--------------------------|----------------------|----------------|
| `RECOGNIZER_PROFILE` | `""` | — | `mobilefacenet_w600k` | `mobilefacenet_w600k` | env |
| `DET_SIZE` | 640 | — | 640 | **640** | override |
| `MIN_FACE_SIZE` | 24 | — | 24 | **24** | override |
| `MIN_RECOGNITION_SIZE` | 32 | — | 32 | **32** | override |
| `MIN_QUALITY_SCORE` | 0.30 | — | 0.30 | **0.30** | override |
| `ONNX_INTRA_OP_THREADS` | 0 | — | 1 | **1** | env |
| `ONNX_RECOGNITION_THREADS` | 0 | — | 2 | **2** | env |
| `FIRE_ONNX_THREADS` | 1 | — | 1 | **1** | override |
| `LIVE_SAMPLE_FPS` | 1.0 | — | 2 | **2** | override |
| `LIVE_IDLE_FPS` | 0.7 | — | 1 | **1** | override |
| `LIVE_GALLERY_REFRESH_SEC` | 30 | — | 5 | **5** | override (P1) |
| `LIVE_KNOWN_MIN_SIMILARITY` | 0.45 | **0.40** | env 0.45 | **0.40** | **profile overwrites env** |
| `LIVE_KNOWN_MIN_MARGIN` | 0.08 | **0.06** | env 0.08 | **0.06** | profile |
| `LIVE_UNKNOWN_MAX_SIMILARITY` | 0.25 | **0.22** | env 0.25 | **0.22** | profile |
| `LIVE_UNKNOWN_CONFIRM_VOTES` | 1 | — | 1 | **1** | override |
| `LIVE_UNKNOWN_MIN_HITS` | 1 | — | 1 | **1** | override |
| `LIVE_UNKNOWN_STABLE_SEC` | 0 | — | 0 | **0** | override |
| `LIVE_RECOGNITION_JOB_MAX_AGE_SEC` | 5 | — | 2 | **2** | override (P1) |
| `LIVE_RECOGNITION_REVERIFY_SEC` | 20 | — | 2 | **2** | override (P1) |
| `LIVE_RECOGNITION_RETRY_SEC` | 5 | — | 1 | **1** | override (P1) |
| `LIVE_RECOGNITION_CACHE_TTL_SEC` | 30 | — | 3 | **3** | override (P1) |
| `LIVE_RECOGNITION_QUEUE_SIZE` | 4 | — | (unset) | **4** | code |
| `LIVE_TRACK_TTL_SEC` | 2.0 | — | **2** | **2** | override (P1; was `.env` 15) |
| `LIVE_ACTIVE_HOLD_SEC` | 5 | — | 1 | **1** | override (P1) |
| `LIVE_REPORT_UNVERIFIED` | false | — | false | **false** | override |
| `LIVE_FIRE_FPS` | 1 | — | 2 | **2** | override |
| `LIVE_FIRE_CONFIDENCE_THRESHOLD` | 0.1 | — | 0.1 | **0.1** | override |
| `LIVE_FIRE_FIRE_CONFIRM_HITS` | 1 | — | 1 | **1** | override |
| `LIVE_FIRE_ALERT_LABELS` | `fire` | — | `fire` | **`fire`** | override + `.env` (deployed 2026-11-26) |
| `LIVE_FIRE_JPEG_FIRST` / `ASYNC_MP4` | true/true | — | true/true | **true/true** | override |
| `LIVE_FIRE_INPUT_MODE` | letterbox | — | letterbox | **letterbox 640** | override |
| Detector (MBF profile) | SCRFD-10G | **SCRFD-2.5G** | pack file | **`scrfd_2.5g_bnkps.onnx`** | profile + pack (P1) |
| FE overlay sticky | — | — | code | **1_000 ms** | `useLiveRecognition.ts` / `useLiveFire.ts` (P1) |
| BE face alert cooldown | PT60S | — | default | **PT60S** | `application.properties` |
| BE fire alert cooldown | PT120S | — | code default | **PT120S** | `LiveFireIngestService` |
| BE track stale window | [-30s,+5s] | — | code | **[-30s,+5s]** | `validateTrackBatch` |

### 2.3 Config conflicts / debt (confirmed)

1. **Stale env vs profile:** `.env` still has R100 filenames + `LIVE_KNOWN_*=0.45/0.08/0.25`; profile correctly wins for thresholds, but ops can misread env as truth.
2. ~~`LIVE_TRACK_TTL_SEC=15`~~ **Resolved P1:** override forces **2s**; FE sticky **1s**.
3. ~~Smoke still enabled on VPS~~ **Resolved 2026-11-26:** AI/BE/FE fire-only deployed; smoke ingest returns 400.
4. **Two fingerprints:** settings name-hash ≠ loaded ONNX hash; gallery refresh compares to **engine** fingerprint (correct path via gallery API). **P1 detector swap** issued a new fingerprint — re-enroll / rebuild gallery required.
5. **`capturedAt` for face tracks** is set as `datetime.now(timezone.utc)` at AI process time (`live_stream.py`), **not** camera capture time — frame-age / stale analysis must treat this carefully (see §4).
6. ~~Async fire MP4 ownership / `@Transactional` admit~~ **Fixed P1:** `video_media_id` + admit outside txn (V76 applied on Supabase).
6. Unused / misleading: `LIVE_FIRE_SMOKE_CONFIRM_HITS` still on VPS env; local Settings field removed (extra ignored).

---

## 3. Data flows (confirmed)

### 3.1 Camera → AI

| Step | File / symbol | Sync | Drop / skip |
|------|---------------|------|-------------|
| HTTP MJPEG GET | `MjpegClient._run` | blocking read in daemon thread | reconnect on error |
| Parse JPEG SOI/EOI | same | — | incomplete buffer waits |
| Store latest | `LatestFrameBuffer.offer` | lock | older frames discarded by design |

### 3.2 Face Detection → Recognition

| Step | File / symbol | Sync | Notes |
|------|---------------|------|-------|
| Sample interval | `_frame_interval` | sleep | idle vs active FPS |
| Decode + SCRFD | `FaceEngine.detect` | **blocks tracking thread** | no ArcFace here |
| Tracker update | `FaceTracker.update` | sync | IoU + motion gate |
| Relay overlay | `_outbound` → `_relay_tracks` | async pool | BE `TRACK_FRAME_STALE` if `capturedAt` outside window |
| Schedule recog | `_schedule_recognition` | queue | skip if `priority is None` (low quality / below recog size / pending) |
| Embed + match | `RecognitionWorker` → `_recognize` → `match_gallery` | dedicated thread | job max age 5s |
| Alert-first emit | `_emit_events_for_track` after apply | async ingest | UNKNOWN needs `confirmations >= votes` (1) |

**Business gates (confirmed):**

- Display UNVERIFIED if pending / below quality / below `MIN_RECOGNITION_SIZE`.
- UNKNOWN alert only after ArcFace/MBF result `UNKNOWN` + votes=1; **not** from overlay cache.
- `LIVE_REPORT_UNVERIFIED=false` → no stranger alert from AMBIGUOUS/NO_USABLE_FACE.

### 3.3 Fire Detection → Alert

| Step | File / symbol | Sync | Notes |
|------|---------------|------|-------|
| YOLO letterbox+infer | `FireSmokeEngine.detect_frame` | blocks fire thread | conf live **0.1** |
| Episode confirm | `EpisodeTracker.update` | sync | fire hits default **1** |
| Relay `fire.tracks` | outbound | async | |
| Ingest JPEG-first | `_ingest` | async | alert before MP4 |
| MP4 encode/attach | encode pool | async | historically 401/ownership errors |

### 3.4 Enrollment → Gallery

BE enroll → AI `/v1/faces/enroll` → store embedding + fingerprint → gallery snapshot versioned → FaceWorker refresh every 10s (force on start). Mismatch fingerprint → gallery cleared (`ValueError`).

### 3.5 FE overlay

- STOMP `recognition.tracks` / `fire.tracks`.
- Sticky **20s** (`TRACK_STALE_MS`) — **overlay-only**; does not gate alerts (code comment confirmed).
- No MJPEG `frameId` shared with FE video element → **not frame-perfect** (confirmed limitation).

---

## 4. Bottlenecks & defects (severity)

| ID | Finding | Evidence | Type |
|----|---------|----------|------|
| B1 | Face achieved FPS historically ~0.3–0.5 under concurrent fire | Prior live diagnose + P2 soak CPU ~183% | Confirmed historical |
| B2 | SCRFD-10G + MBF + YOLO on 3 CPUs contend | Thread env 1+2+1; soak CPU | Confirmed |
| B3 | Track relay HTTP 400 `TRACK_FRAME_STALE` under backlog | BE `validateTrackBatch`; AI logs | Confirmed (intermittent; 0 in last 30m idle probe) |
| B4 | FE sticky 20s + AI track TTL 15s → stale boxes/labels | FE + env | Confirmed |
| B5 | Faces &lt;32px never recognized → stay UNVERIFIED | `MIN_RECOGNITION_SIZE` | By design; recall gap |
| B6 | Label flicker UNKNOWN↔UNVERIFIED | cache TTL 30s / retry 5s / quality gate | Confirmed design tension |
| B7 | Smoke vision still on VPS | `LIVE_FIRE_ALERT_LABELS=fire,smoke` | Confirmed runtime |
| B8 | Fire conf 0.1 + 1-hit → high FP risk | runtime + episode | Confirmed policy risk; accuracy not fully measured this audit |
| B9 | MP4 async / media ownership failures | P2 soak log | Confirmed open |
| B10 | `capturedAt≈processedAt` | `live_stream.py` | Confirmed; weakens true frame-age metrics |
| B11 | Idle snapshot 2026-11-26: AI CPU ~1.6%, 0 track/recog logs /30m | docker stats/logs | Probe only — camera may be idle |

---

## 5. Unverified / not measured this pass

- SCRFD-2.5G / 500M comparison (models may not be present on VPS).
- Full A–F matrix (60–120s each) with replay set.
- FAR/FRR / confusion matrix on held-out enrollment vs live.
- Pi MJPEG FPS at this exact moment.
- End-to-end notification latency P95.
- Navigation/CPU impact on Pi under AI load (needs robot-side metrics).
- Whether smoke removal commit is deployed (runtime says **not**).

---

## 6. Constraints for next phases

- Do **not** change production detector/thresholds until benchmark report + approval (task §18 step 7).
- Instrumentation / benchmark scripts may land without changing alert policy.
- Keep: shared LatestFrameBuffer, MBF-only, UNKNOWN votes=1, alert-first, JPEG-first, async MP4.
- Smoke vision: finish deploy of already-merged fire-only code; do not touch hardware MQ-2.

---

## 7. References

- AI: `app/config.py`, `recognizer_profiles.py`, `live_stream.py`, `live_fire.py`, `tracking.py`, `recognition_worker.py`, `fire.py`, `fire_episode.py`, `main.py`
- Deploy: `deploy/docker-compose.vps.override.yml`, `deploy/deploy-vps.sh`, VPS `.env`
- BE: `LiveRecognitionIngestService`, `LiveFireIngestService`, `application.properties`
- FE: `useLiveRecognition.ts`, `useLiveFire.ts`, `FireOverlay.tsx`
- Prior soak: `docs/p2-fps-soak.md`
