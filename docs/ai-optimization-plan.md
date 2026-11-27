# AI Optimization Plan (P0 / P1 / P2)

**Status:** Plan for approval. **No production detector/threshold deploy yet.**  
**Related:** `ai-current-state-audit.md`, `ai-runtime-config-contract.md`, `ai-performance-benchmark.md`.

---

## P0 — Foundation (in progress / this delivery)

| # | Problem | Root cause | Solution | Files | Business impact | Risk | Rollback | Acceptance |
|---|---------|------------|----------|-------|-----------------|------|----------|------------|
| P0.1 | Unknown effective config | Env vs profile vs override | Runtime audit + contract table | docs + `scripts/audit_effective_runtime.py` | Ops clarity | Low | N/A | Table matches `get_settings()` + `/models` |
| P0.2 | No repeatable bench | Ad-hoc logs | Matrix script A–F + warm-up | `scripts/benchmark_live_matrix.py` | Evidence-based opts | Low | N/A | Script runs offline/container; docs mark NOT_RUN where unmeasured |
| P0.3 | Weak stage latency | Only sparse `latency_probe` | Optional metrics flag (no policy change) | `scripts/` + optional `LIVE_PIPELINE_METRICS` later | Bottleneck ID | Low | Disable flag | P50/P95 fields without PII |
| P0.4 | Smoke still on VPS | Deploy lag | Deploy fire-only already in repo | AI/BE/FE + override | Smoke overlay/alert = 0 | Low | Revert labels | Runtime `ALERT_LABELS=fire` |
| P0.5 | Docs sprawl | Many bao-cao | This contract set | `docs/ai-*.md` | Single source | Low | N/A | Linked from README |

---

## P1 — After baseline bench + approval

### P1.A Frame processing

| # | Problem | Root cause | Solution | Files | Impact | Risk | Rollback | Acceptance |
|---|---------|------------|----------|-------|--------|------|----------|------------|
| P1.A1 | Stale track 400 | Outbound backlog + process-time `capturedAt` | Fix backlog (FPS/threads); optional true receive timestamp for metrics only — **do not fake now to pass validation** | `live_stream.py`, BE validate | Overlay reliability | Med | Revert | Track 400 rate ↓; no widened stale window |
| P1.A2 | No shared frame metadata to FE | MJPEG lacks frameId | Document limit; optional sidecar timestamp later | FE/AI | Honest sync | Low | N/A | Docs state non-frame-perfect |
| P1.A3 | Double work | Verify no double JPEG decode | Audit+fix | workers | CPU | Low | — | One decode path per worker read |

### P1.B Face detection

| # | Problem | Root cause | Solution | Files | Impact | Risk | Rollback | Acceptance |
|---|---------|------------|----------|-------|--------|------|----------|------------|
| P1.B1 | SCRFD-10G too heavy | Model cost | Bench 10G vs 2.5G vs 500M @640 | models + engine loader | FPS | High if wrong pick | Keep 10G | Latency/recall table; **no prod swap pre-approval** |
| P1.B2 | Sample FPS low | Budget | Raise sample only if CPU &lt;~150% of quota | override | Overlay freshness | Med | FPS=2 | Achieved face FPS ≥3 |

### P1.C Face recognition

| # | Problem | Root cause | Solution | Files | Impact | Risk | Rollback | Acceptance |
|---|---------|------------|----------|-------|--------|------|----------|------------|
| P1.C1 | Publish waits feel coupled | Tracking already relays pre-name; verify | Keep emit-after-detect; ensure FE shows UNVERIFIED | FE/AI | Overlay before name | Low | — | Box before KNOWN |
| P1.C2 | Queue staleness | max_age 5s | Bench 0.5/1/2s | config | Fresh embeds | Med | 5s | Drop vs apply rates |
| P1.C3 | Slow reverify/retry/TTL | Conservative defaults | Candidates 1–2s / 0.5–1s / 2–3s **after** FPS | config | Label stability | Med | Prior values | Flicker metrics |
| P1.C4 | Threshold confusion | Env vs profile | Clean env; sweep on real set | profiles + env | FAR/FRR | High | Profile band | Confusion matrix |
| P1.C5 | Quality gates | Size/quality | Sweep sizes/qualities; UNVERIFIED ≠ UNKNOWN | tracking/config | Alert quality | Med | 32/0.30 | Gate report |

### P1.D Tracking / overlay

| # | Problem | Root cause | Solution | Files | Impact | Risk | Rollback | Acceptance |
|---|---------|------------|----------|-------|--------|------|----------|------------|
| P1.D1 | Ghost boxes | FE 20s + track TTL 15s | Split TTLs; sticky ~1s when FPS≥3 | FE hooks, `LIVE_TRACK_TTL_SEC` | UX | Med | 20s/15s | Box gone ≤~1–2s after leave |
| P1.D2 | Identity swap | Weak association | Harden IoU/center/size/generation | `tracking.py` | Wrong name | High | Prior | 0 wrong-track on regression |
| P1.D3 | Cached UNKNOWN display | Need short hold | Display hold ≠ alert vote | FE/AI | UX | Med | Off | No alert from cache |

### P1.E Fire

| # | Problem | Root cause | Solution | Files | Impact | Risk | Rollback | Acceptance |
|---|---------|------------|----------|-------|--------|------|----------|------------|
| P1.E1 | Smoke product | Labels | Deploy fire-only | AI/BE/FE | Smoke=0 | Low | — | Runtime check |
| P1.E2 | Conf 0.1 FP | Threshold | Sweep; prefer Plan A (1-hit + calibrated thr) before Plan B | config | FA/FN | High | 0.1/1 | Safe video set metrics |
| P1.E3 | Resolution | 640 cost | Bench 320/416/640/native | fire engine | Small fire | Med | 640 | Latency vs recall |
| P1.E4 | MP4 401/ownership | BE media admission | Fix attach path | BE media + live fire | Evidence | Med | JPEG-only | Async MP4 success |

### P1.F ONNX threads

| # | Problem | Root cause | Solution | Files | Impact | Risk | Rollback | Acceptance |
|---|---------|------------|----------|-------|--------|------|----------|------------|
| P1.F1 | Contention | 1+2+1 on 3 CPUs | Thread matrix A–E | env | Throughput | Med | Prior | Best FPS without throttle |

### P1.G Alert / evidence

| # | Problem | Root cause | Solution | Files | Impact | Risk | Rollback | Acceptance |
|---|---------|------------|----------|-------|--------|------|----------|------------|
| P1.G1 | Multi-layer cooldown | AI interval + BE cooldown | Map keys; ensure new episodes not blocked | BE/AI | Missed alerts | Med | Prior | Doc + tests |
| P1.G2 | Evidence≠detection frame | Upload-time frame risk | Bind JPEG/ring frameId to event | AI/BE | Forensics | Med | — | Event.frameId match |

---

## P2 — Hardening / soak

- 60+ min soak with face+fire+evidence ON.  
- Full regression matrix (`ai-regression-test-report.md`).  
- E2E notify latency instrumentation (camera observe → user notification).  
- Confirm Navigation/Patrol unaffected (Pi CPU/MQTT).  

---

## Implementation order (after approval)

1. ~~Deploy smoke-off (P0.4 / P1.E1).~~ **DONE** 2026-11-26.  
2. ~~Run baseline matrix~~ **DONE** (SCRFD-10G A–F). Thread matrix still open.  
3. ~~Sticky/TTL knobs~~ **DONE** (FE 1s, AI TTL 2 / hold 1, job age 2, …).  
4. ~~Detector bake-off + swap~~ **DONE** (SCRFD-2.5G prod; Mode B ~5×).  
5. Threshold sweeps on frozen datasets.  
6. Fire conf / resolution decision (**next bottleneck** after 2.5G).  
7. ~~Media ownership fix~~ **DONE** (V76 + admit outside txn).  
8. P2 soak + regression sign-off + **gallery re-enroll**.

---

## Explicit non-goals (this program)

- Person / body / following / behavior AI.  
- Smoke vision alerts.  
- Dual ArcFace+MBF runtime.  
- Raising VPS CPU/RAM before bench proves need.  
- Widening BE stale window to hide backlog.  
- Auto production deploy / restart without permission.
