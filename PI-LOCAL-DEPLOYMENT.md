# Raspberry Pi 5 local deployment

Verified on 2026-11-10. Source base: `b04bfef83fb6e02eb5cb04cc00fce3f6f7e9d359`.
The setup shell script was normalized to LF; `.gitattributes` now preserves LF for shell scripts.

## Installed service

- Host: `hsmibot@100.101.138.78` (Linux ARM64).
- Source: `/home/hsmibot/AI-service-HSMIBot` on the Pi NVMe filesystem.
- Image: `hsmibot-face-ai:pi5-b04bfef83fb6`.
- Container: `hsmibot-face-ai-face-ai-1`.
- Endpoint on Pi: `http://127.0.0.1:8100`.
- Private `.env` contains the generated `SERVICE_TOKEN`; do not share or commit it.
- `compose.local.json` selects the image and limits the service to 2 CPUs.
- Memory limit: 2 GiB. Models are mounted read-only; container filesystem is read-only.
- Restart policy: `unless-stopped`. No Pi reboot was performed during acceptance.

## Operations on Pi

```bash
cd /home/hsmibot/AI-service-HSMIBot
docker compose -p hsmibot-face-ai -f docker-compose.pi.yml -f compose.local.json ps
docker compose -p hsmibot-face-ai -f docker-compose.pi.yml -f compose.local.json logs --tail 100 face-ai
curl --fail http://127.0.0.1:8100/ready
```

Start or stop only this AI service:

```bash
docker compose -p hsmibot-face-ai -f docker-compose.pi.yml -f compose.local.json up -d --no-build
docker compose -p hsmibot-face-ai -f docker-compose.pi.yml -f compose.local.json stop
```

For access from a development machine, forward the loopback port:

```bash
ssh -N -L 8100:127.0.0.1:8100 hsmibot@100.101.138.78
```

Authenticated endpoints require `Authorization: Bearer <SERVICE_TOKEN>`.
`POST /v1/faces/analyze` accepts raw JPEG bytes with `Content-Type: image/jpeg`.
Loopback on the Pi is not the loopback of a separate Robot container; container networking and token delivery must be configured explicitly when integrating the caller.

## Acceptance evidence

- Container healthy, restart count 0; `/health` and `/ready` returned HTTP 200.
- Authenticated `/internal/v1/models`: loaded true, CPUExecutionProvider.
- Missing and incorrect tokens: HTTP 401.
- Real detector HTTP inference on a synthetic 640 x 480 JPEG: HTTP 200, zero faces, approximately 0.191 seconds.
- Real recognizer ONNX inference on a synthetic tensor: 512 finite outputs, approximately 0.039 seconds.
- Observed memory after smoke tests: 180.8 MiB. This is not a load benchmark.
- All three existing Robot containers retained their original IDs and start times.
- Dedicated build container stopped after image creation; build cache remains available.

Model files in `models/buffalo_sc`:

| File | SHA-256 |
| --- | --- |
| det_500m.onnx | 5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a |
| w600k_mbf.onnx | 9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f |

Private build logs and smoke evidence are under `/home/hsmibot/.local/state/hsmibot-face-ai`.

## Remaining integration

Robot Media worker integration, real camera recognition quality, RGB-D input and sustained concurrent inference have not been accepted by these smoke tests. The service does not yet automatically consume the Robot media journal or upload results to Backend. No Backend or navigation configuration was changed.
