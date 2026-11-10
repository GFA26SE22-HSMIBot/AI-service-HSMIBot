# Raspberry Pi 5 local deployment

Updated and verified on 2026-11-10. Source: `a6349ee8bb81171a2fe99405e130b0727a2943a9`.
The previous buffalo_sc deployment was replaced after candidate-container acceptance.

## Installed service

- Host: `hsmibot@100.101.138.78` (Linux ARM64).
- Source: `/home/hsmibot/AI-service-HSMIBot` on the Pi NVMe filesystem.
- Image: `hsmibot-face-ai:pi5-a6349ee8bb81`.
- Container: `hsmibot-face-ai-face-ai-1`.
- Endpoint on Pi: `http://127.0.0.1:8100`.
- Private `.env` applies the updated local configuration, including its `SERVICE_TOKEN`; do not share or commit it.
- The private Robot face-capture client configuration was synchronized to that token.
- Models: antelopev2, SCRFD 10G KPS and ArcFace R100; CPUExecutionProvider.
- Additional Pi thread settings: OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1.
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

- Container healthy, restart count 0; `/ready` returned HTTP 200 with the new model version.
- Authenticated `/internal/v1/models`: loaded true, expected filenames and CPUExecutionProvider.
- Missing token: HTTP 401.
- API regression in ARM64 Docker: 6 passed, 0 failures, 0 errors, 0 skipped.
- Official model archive passed the checksum pinned by the setup script.
- Synthetic 640 x 480 JPEG inference: HTTP 200, zero faces, approximately 0.971 seconds.
- Two concurrent requests using the previously captured real JPEG: both HTTP 200, nonempty detections, approximately 9.318 and 9.807 seconds. Returned embeddings, when quality passed, contained 512 finite floats.
- The Robot's actual LocalAi client authenticated with the updated token and detected faces in that JPEG in approximately 6.035 seconds.
- Observed memory after startup: 474.9 MiB. This is not peak memory or a sustained load benchmark.
- Concurrent inference is close to the configured 10-second timeout; sustained-load acceptance remains pending.
- All three existing Robot containers retained their original IDs and start times.
- Dedicated build container stopped after image creation; build cache remains available.

Model files in `models/antelopev2`:

| File | SHA-256 |
| --- | --- |
| scrfd_10g_bnkps.onnx | 5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91 |
| glintr100.onnx | 4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf |

Private build logs and smoke evidence are under `/home/hsmibot/.local/state/hsmibot-face-ai`.
The previous image, model pack and private configuration backups are retained for rollback.

## Remaining integration

These checks replayed an existing camera JPEG; they did not start another live capture/upload session. Real camera recognition quality, RGB-D input, compatibility with previously enrolled templates and sustained concurrent inference remain unverified for this model change. The opt-in Robot face-capture client remains separately operated; the AI container does not itself manage the Robot journal or upload to Backend. No Backend or navigation configuration was changed.
