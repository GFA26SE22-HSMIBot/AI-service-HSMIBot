# Test matrix — Intrusion & Fire critical path (P0 single-frame + alert-first)

## Fire

| # | Case | Expect | Verified |
|---|------|--------|----------|
| F1 | One FIRE frame ≥ conf (prod **0.1**) | Alert + JPEG; no wait for 3/5 or MP4 | unit: EpisodeTracker fire_confirm=1 |
| F2 | SMOKE intermittent 2/5 | No alert | unit |
| F3 | SMOKE 3/5 in window | SMOKE_DETECTED | unit |
| F4 | Same episode re-hit within cooldown | No spam alert | BE episode cooldown |
| F5 | New fire elsewhere during cooldown | New episode alerts (no shared `:na` bucket) | code: cooldown uses episodeId or `ek:{eventKey}` |
| F6 | JPEG upload slow/fails | Alert already dispatched; Media stays PENDING; retry independent | BE alert-before-upload |
| F7 | MP4 async not done | Alert already sent with JPEG | jpeg_first + async_mp4 |
| F8 | RESOLVED after quiet | STOMP observationEnded; FE “HẾT QUAN SÁT” — not “fire out” | FE FireOverlay |
| F9 | Far-TV fire conf ~0.017 vs thr 0.1 | Still miss — **scale/model**, not confirm gate | live bench (prior) |
| F10 | Restart BE while Media PENDING | resumeFireAlert without AVAILABLE; MediaUploadRecovery continues | code path |

## Intrusion

| # | Case | Expect | Verified |
|---|------|--------|----------|
| I1 | One trusted UNKNOWN ArcFace vote | UNKNOWN_PERSON + JPEG immediately (no next-frame wait) | unit: `test_stranger_alert_on_one_trusted_unknown…` |
| I2 | UNVERIFIED / AMBIGUOUS / low quality | No stranger alert (`LIVE_REPORT_UNVERIFIED=false`) | unit |
| I3 | Gallery empty / stale / sim floors | Not UNKNOWN alert | existing match_gallery rules |
| I4 | KNOWN / VISITOR | No alert | unit pipeline |
| I5 | Object leaves camera after vote | Alert already emitted; track TTL irrelevant | emit-after-recognition |
| I6 | JPEG upload slow/fails | Alert dispatched; private evidence key + PENDING Media | BE alert-first |

## Concurrent / resilience

| # | Case | Expect | Verified |
|---|------|--------|----------|
| C1 | Stranger + fire same time | Two independent alerts | workers share buffer; independent ingest |
| C2 | Face ArcFace busy | Fire JPEG alert still posts | separate FireWorker |
| C3 | Retry same eventKey | Idempotent; no duplicate alert | eventKey unique + resume |
| C4 | AI–BE disconnect temporary | AI retries POST; detected incident not dropped once accepted | AI outbound retry (existing) |

## Config defaults (P0)

| Key | Value |
|-----|-------|
| `LIVE_UNKNOWN_CONFIRM_VOTES` | **1** |
| `LIVE_FIRE_CONFIDENCE_THRESHOLD` | **0.1** |
| `LIVE_FIRE_FIRE_CONFIRM_HITS` | 1 |
| `LIVE_FIRE_SMOKE_CONFIRM_HITS` | 3 |
| `LIVE_FIRE_JPEG_FIRST` / `ASYNC_MP4` | true |
| `LIVE_BACKEND_URL` (VPS) | `http://172.17.0.1:8080` |

## Out of scope / do not mark pass without evidence

- Live p50/p95 capture→FE latency (needs instrumentation — P1)
- Far-fire recall after conf 0.1 on TV bench (re-measure before claiming)
- Prod FPS raise to 2–3 (P1/P2 budget)
