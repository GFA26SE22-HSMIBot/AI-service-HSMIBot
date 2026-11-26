# P2 — FPS budget + soak

## Deployed knobs (VPS face-ai override)

| Key | Prior | P2 experiment |
|-----|-------|---------------|
| `LIVE_FIRE_FPS` | 1 | **2** |
| `LIVE_SAMPLE_FPS` | 1 | **2** |
| `LIVE_IDLE_FPS` | 0.7 | **1** |
| Face evidence ring | none | **3s** JPEG ring fallback |

Rollback if face-ai CPU sustained >~250% of 3.0 cpus quota or MQTT/nav on Pi degrades:

```yaml
LIVE_FIRE_FPS: "1"
LIVE_SAMPLE_FPS: "1"
LIVE_IDLE_FPS: "0.7"
```

## Robot camera→MJPEG (measure, no AI refactor)

On Pi 5 (when teleop active):

```bash
# Approx publish rate from MJPEG endpoint
curl -sN --max-time 10 "http://<pi>:8081/stream" | grep -c $'\r\n\r\n' || true
# Or journal: journalctl -u hsmibot-robot -n 100 --no-pager | grep -i mjpeg
```

Document observed FPS under idle vs teleop before raising AI sample rates further.

## Soak

VPS: `/tmp/hsmibot-p2-soak.sh 1800` → log `/tmp/hsmibot-p2-soak-20261125T094949Z.log`

### Result 2026-11-25 (30 min, ~09:49–10:19 UTC)

| Metric | Value |
|--------|-------|
| face-ai CPU avg / max | **~183% / 257%** (quota 3.0 CPUs → headroom OK, but tight) |
| face-ai RSS | ~400–420 MiB / 2 GiB |
| BE CPU | mostly 10–40% |
| `/ready` | READY toàn bộ ticks |
| `latency_probe` samples | 0 trong cửa sổ (ingest log thưa; fire vẫn tạo media) |
| FPS=2 verdict | **giữ tạm**; không nâng 3 cho đến khi CPU avg <~150% |

### Open issues seen during soak (not closed)

1. Live fire **thumbnail/JPEG durable upload**: `Không xác minh được quan hệ ownership của media` → Media PENDING, alert vẫn tạo (alert-first OK; evidence retry broken for ownership).
2. Async **MP4 attach**: `Admission must acquire mutex before starting transaction` inside `@Transactional attachVideo` → AI đôi khi thấy HTTP 401/5xx; JPEG alert không bị chặn.
3. Cutover đầu soak: `ConnectionError` AI→BE vài phút khi BE recreate — sau đó ổn (`172.17.0.1:8080`).
