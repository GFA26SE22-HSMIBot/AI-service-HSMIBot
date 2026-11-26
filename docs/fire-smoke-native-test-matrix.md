# Fire & Smoke — Native Frame + Lifecycle Test Matrix

Gate: `LIVE_FIRE_NATIVE_PIPELINE=true` on staging/lab only until this matrix + bench pass.

## A. Preprocess / model

| # | Case | Expect |
|---|------|--------|
| A1 | 640×400 frame, `input_mode=native` | `scale=1.0`, tensor ≈ 640×416 (pad stride 32), no content resize |
| A2 | Fixed 640 ONNX + native mode | Fail/log clearly; stay letterbox (no silent 320) |
| A3 | Dynamic ONNX missing | Same as A2; deploy refuses native |
| A4 | Letterbox rollback | `INPUT_MODE=letterbox` + `fire_smoke_yolov8n.onnx` works |

## B. Detection geometry

| # | Case | Expect |
|---|------|--------|
| B1 | Near / large fire | Detect ≥ conf 0.25, bbox remapped to source |
| B2 | Far / small fire | May still miss on 640×400; document; no crash |
| B3 | Edge of frame | Bbox stays in [0,1] after pad remap |
| B4 | Light smoke / dense smoke | Overlay + ingest when `ALERT_LABELS=fire,smoke` |
| B5 | FP lamp / warm light | Confirm window filters single-frame FP |

## C. Lifecycle / confirm

| # | Case | Expect |
|---|------|--------|
| C1 | 3 hits in 5 frames / 5s, IoU≥0.3 | NORMAL→SUSPECTED→CONFIRMED |
| C2 | Intermittent 2/5 only | Stays SUSPECTED; no alert |
| C3 | Gap > `RESOLVE_SEC` | RESOLVED; new episode allowed |
| C4 | Second fire elsewhere during old cooldown | New `episodeId` alerts (dedup by episode, not robot-global) |
| C5 | Sensor ACTIVE soft hint | Fewer hits (`SENSOR_CONFIRM_HITS`) may confirm earlier; no AI∩sensor AND |

## D. Evidence

| # | Case | Expect |
|---|------|--------|
| D1 | CONFIRMED | Thumbnail = hit JPEG; `frameId`/`capturedAt`/`detectedAt` set |
| D2 | MP4 | Clip `[t-pre, t+post]` around hit frame |
| D3 | `EVIDENCE_MAX_EDGE=0` | No forced 640 downscale |

## E. System

| # | Case | Expect |
|---|------|--------|
| E1 | Face + fire concurrent | Face overlay unaffected; fire on own thread |
| E2 | Busy drop | Metric/log when fire worker skips stale/busy |
| E3 | Stream health | `/health` reports `frameWidth`/`frameHeight` matching Aurora |
| E4 | Multi frame sizes | Native pads each size; letterbox still 640 square |

## F. FE / BE

| # | Case | Expect |
|---|------|--------|
| F1 | Overlay | Fire red / smoke amber; SUSPECTED dashed; CONFIRMED badge |
| F2 | Alerts | `FIRE_DETECTED` vs `SMOKE_DETECTED` |
| F3 | Incidents media | Hit thumbnail listed before/alongside video |

## Sign-off

- Bench CSV attached (or **chưa đủ dữ liệu** if frames unavailable)
- Staging override: native + dyn ONNX
- Production stays letterbox until this matrix is green
