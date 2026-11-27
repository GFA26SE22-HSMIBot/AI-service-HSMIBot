# AI Regression Test Report

**Program:** Face + Fire optimization  
**Date opened:** 2026-11-26  
**Rule:** No PASS without actual execution. Default = **NOT_RUN**.

---

## 1. Automated unit tests (local)

| Suite | Command | Result | Notes |
|-------|---------|--------|-------|
| Fire parse / fire-only filter | `pytest tests/test_fire.py` | **PASS** (2026-11-26) | Smoke boxes discarded |
| Episode fire-only | `pytest tests/test_fire_native_preprocess.py` | **PASS** | Smoke ignored |
| Far-range defaults | `pytest tests/test_far_range_config.py` | **PASS** | `ALERT_LABELS=fire` |
| Live pipeline / tracking / gallery | other `tests/test_*.py` | NOT_RUN this pass | Run before P1 merge |

---

## 2. Face cases (task §14.1)

| ID | Case | Expected | Actual | Status |
|----|------|----------|--------|--------|
| F01 | Member recognized | KNOWN + name | | NOT_RUN |
| F02 | Visitor valid | VISITOR | | NOT_RUN |
| F03 | Visitor expired | not VISITOR | | NOT_RUN |
| F04 | Visitor revoked | gallery drop + no VISITOR cache | | NOT_RUN |
| F05 | Stranger short appear | UNKNOWN alert once | | NOT_RUN |
| F06 | Stranger while robot turns | alert if quality OK | | NOT_RUN |
| F07 | Far face | detect; recog if ≥32px | | NOT_RUN |
| F08 | Face &lt; recognition size | UNVERIFIED, no UNKNOWN alert | | NOT_RUN |
| F09 | Blur / dark / yaw | UNVERIFIED or gated | | NOT_RUN |
| F10 | Multi-face | fairness in queue | | NOT_RUN |
| F11 | Member + stranger | both correct | | NOT_RUN |
| F12 | Crossing tracks | no identity swap | | NOT_RUN |
| F13 | Track lost/reappear | new recog if gap | | NOT_RUN |
| F14 | Gallery unavailable | no mass UNKNOWN | | NOT_RUN |
| F15 | Fingerprint mismatch | gallery clear / no false KNOWN | | NOT_RUN |
| F16 | UNKNOWN→UNVERIFIED flicker | display hold OK; no new alert vote from cache | | NOT_RUN |
| F17 | No alert from UNVERIFIED | | | NOT_RUN |
| F18 | No alert from cached identity alone | | | NOT_RUN |

---

## 3. Fire cases (task §14.2)

| ID | Case | Expected | Actual | Status |
|----|------|----------|--------|--------|
| R01 | Small fire | detect + alert if gate OK | | NOT_RUN |
| R02 | Large fire | FIRE_DETECTED | | NOT_RUN |
| R03 | Far fire | | | NOT_RUN |
| R04 | Brief fire | 1-hit policy | | NOT_RUN |
| R05 | Moving robot | | | NOT_RUN |
| R06 | Multi regions | independent episodes | | NOT_RUN |
| R07–R10 | Lights/sun/reflect/red object | low FA | | NOT_RUN |
| R11 | No fire | no alert | | NOT_RUN |
| R12 | Smoke only (vision) | **no** smoke alert/box after deploy | BE ingest `label=smoke` → **400** `Live fire chỉ nhận label fire.`; AI `ALERT_LABELS=fire` | **PASS** (2026-11-26 deploy) |
| R13 | Fire leaves FOV | RESOLVED ≠ extinguished | | NOT_RUN |
| R14 | New fire in cooldown | new episode not blocked wrongly | | NOT_RUN |

---

## 4. Integration (task §14.3)

| ID | Case | Expected | Status |
|----|------|----------|--------|
| I01–I04 | Patrol + member/visitor/UNKNOWN/fire | continue patrol; alerts OK | NOT_RUN |
| I05 | UNKNOWN + FIRE concurrent | neither blocks other | NOT_RUN |
| I06 | Camera disconnect | reconnect; no crash | NOT_RUN |
| I07 | AI restart | recovery | NOT_RUN |
| I08 | BE timeout | retry/idempotent | NOT_RUN |
| I09–I10 | Evidence / MP4 fail | alert kept | **PARTIAL** — P1 removed `@Transactional` + `video_media_id` ownership; live MP4 E2E still NOT_RUN |
| I11 | Duplicate retry | 0 duplicate alerts | NOT_RUN |
| I12–I14 | FE out-of-order / old session / leave FOV | overlay correct | NOT_RUN |
| I15 | Nav not blocked by AI | | NOT_RUN |
| I16 | 60 min soak | stable | NOT_RUN (30m historical only) |

---

## 5. Acceptance targets (task §15) — tracking

| Metric | Target | Latest evidence | Status |
|--------|--------|-----------------|--------|
| Face achieved FPS | ≥3 (aim 5) | P1 offline Mode B **2.16** (SCRFD-2.5G); concurrent E **0.62** | **IMPROVED** still &lt;3 under concurrent fire |
| Fire achieved FPS | ≥3 (aim 5) | P1 Mode D **0.90** | **FAIL vs target** (YOLO@640) |
| Recog P95 | &lt;500 ms/face | P1 embed P95 ~155–170 ms | **PASS** (offline embed) |
| UNKNOWN→notify P95 | &lt;2s | NOT_RUN | OPEN |
| FIRE→notify P95 | &lt;1s | NOT_RUN | OPEN |
| Overlay sticky | ~1s | FE **1000 ms** + AI TTL **2s** deployed | **PASS** (code/runtime) |
| Smoke vision alerts | 0 | AI labels=`fire`; BE rejects smoke ingest | **PASS** (deploy verified) |
| Duplicate alerts | 0 | NOT_RUN | OPEN |
| Alert blocked by evidence | 0 | Alert-first OK; MP4 ownership fixed in code | PARTIAL (E2E pending) |
| Wrong-track identity | 0 on set | NOT_RUN | OPEN |
| Nav blocked | 0 | NOT_RUN | OPEN |
| AI RAM | &lt;2 GB | ~0.4 GB | PASS (idle/soak hist) |
| 60 min soak | pass | 30 min hist | PARTIAL |
| Gallery after detector swap | usable | Lazy rebuild READY 10+1; old FP retained | **PASS** (P1b) |

---

## 6. Open defects linked to tests

1. ~~FE sticky 20s / track TTL 15s~~ **Fixed P1** (1s / 2s).  
2. ~~Fire media ownership / MP4 attach txn~~ **Fixed P1** (code + V76); E2E clip attach still to verify.  
3. ~~Smoke labels on VPS~~ **Fixed** (R12 PASS).  
4. Track relay stale under load → overlay reliability.  
5. Concurrent face+fire FPS still &lt;1 — fire@640 next.  
6. ~~Re-enroll gallery after SCRFD-2.5G~~ **Done via lazy rebuild** (P1b); live KNOWN E2E still pending robot.

Update this file after each bench/regression run; never invent PASS.
