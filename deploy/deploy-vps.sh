#!/usr/bin/env bash
# Deploy AI-service-HSMIBot (face-ai) to the VPS. Does not touch hsmibot-be / frontend.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE_HOST="${VPS_HOST:-100.118.254.28}"
REMOTE_PORT="${VPS_PORT:-6266}"
REMOTE_USER="${VPS_USER:-root}"
REMOTE_DIR="${VPS_FACE_AI_DIR:-/opt/hsmibot-face-ai}"
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p "$REMOTE_PORT")
RSYNC=(rsync -az --delete)
[[ -n "${VPS_SSH_KEY:-}" ]] && SSH+=( -i "$VPS_SSH_KEY" ) && RSYNC+=( -e "ssh -o BatchMode=yes -p $REMOTE_PORT -i $VPS_SSH_KEY" ) || RSYNC+=( -e "ssh -o BatchMode=yes -p $REMOTE_PORT" )

echo "Syncing sources → ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}"
"${SSH[@]}" "${REMOTE_USER}@${REMOTE_HOST}" "mkdir -p '$REMOTE_DIR/models/antelopev2' '$REMOTE_DIR/models/fire_smoke'"
"${RSYNC[@]}" \
  --exclude '.git' --exclude '.venv' --exclude '__pycache__' --exclude '.env' \
  --exclude 'models/' --exclude 'bin/' --exclude '.pytest_cache' --exclude 'tests/' \
  "$ROOT/" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/"

if [[ -d "${FACE_MODELS_DIR:-/tmp/hsmibot-antelopev2}" ]]; then
  "${RSYNC[@]}" "${FACE_MODELS_DIR}/" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/models/antelopev2/"
fi
if [[ -d "${FIRE_MODELS_DIR:-/tmp/hsmibot-fire}" ]]; then
  "${RSYNC[@]}" "${FIRE_MODELS_DIR}/" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/models/fire_smoke/"
fi

echo "Building and starting face-ai on VPS"
"${SSH[@]}" "${REMOTE_USER}@${REMOTE_HOST}" bash -s -- "$REMOTE_DIR" <<'REMOTE'
set -euo pipefail
DIR="$1"
cd "$DIR"
if [[ ! -f .env ]]; then
  TOKEN="$(openssl rand -base64 32 | tr -d '\n')"
  umask 077
  cat > .env <<EOF
APP_ENV=production
HOST=0.0.0.0
PORT=8100
SERVICE_TOKEN=${TOKEN}
MODEL_NAME=antelopev2
DETECTOR_MODEL=scrfd_10g_kps
RECOGNIZER_MODEL=arcface_r100
DETECTOR_FILENAME=scrfd_10g_bnkps.onnx
RECOGNIZER_FILENAME=glintr100.onnx
MODEL_ROOT=/app
FACE_MODEL_VERSION=insightface-antelopev2-scrfd_10g_kps-arcface_r100
PROVIDERS=CPUExecutionProvider
MAX_IMAGE_SIZE_MB=5
REQUEST_TIMEOUT_SECONDS=10
MAX_CONCURRENT_INFERENCES=2
MATCH_THRESHOLD=0.42
UNCERTAIN_THRESHOLD=0.34
MIN_FACE_SIZE=24
MIN_QUALITY_SCORE=0.25
DET_SIZE=640
LOG_LEVEL=INFO
FIRE_ENABLED=true
FIRE_MODEL_ROOT=/app
FIRE_MODEL_NAME=fire_smoke
FIRE_MODEL_FILENAME=fire_smoke_yolov8n.onnx
FIRE_MODEL_VERSION=rabahdev-fire-smoke-yolov8n-dfire
FIRE_CONFIDENCE_THRESHOLD=0.35
FIRE_IOU_THRESHOLD=0.45
FIRE_INPUT_SIZE=640
FIRE_DEBUG=false
LIVE_STREAM_ENABLED=false
LIVE_STREAM_URL=
LIVE_STREAM_KEY=
LIVE_BACKEND_URL=http://172.17.0.1:8080
LIVE_GATEWAY_KEY=
LIVE_ROBOT_ID=0
LIVE_SAMPLE_FPS=1
LIVE_GALLERY_REFRESH_SEC=30
LIVE_RECONNECT_SEC=3
LIVE_REPORT_UNVERIFIED=false
LIVE_KNOWN_MIN_SIMILARITY=0.45
LIVE_KNOWN_MIN_MARGIN=0.08
LIVE_UNKNOWN_MAX_SIMILARITY=0.25
LIVE_FIRE_ENABLED=false
LIVE_FIRE_FPS=1
LIVE_FIRE_INPUT_SIZE=640
LIVE_FIRE_MODEL_FILENAME=fire_smoke_yolov8n.onnx
LIVE_FIRE_CONFIDENCE_THRESHOLD=0.1
LIVE_FIRE_CONFIRM_HITS=3
LIVE_FIRE_FIRE_CONFIRM_HITS=1
LIVE_UNKNOWN_CONFIRM_VOTES=1
LIVE_FIRE_EVIDENCE_INTERVAL_SEC=60
LIVE_FIRE_ALERT_LABELS=fire
EOF
  echo "Created $DIR/.env (SERVICE_TOKEN generated; LIVE_STREAM_ENABLED=false)"
fi

# Stop any mistaken vision-worker leftovers from earlier experiments.
docker rm -f hsmibot-vision-worker 2>/dev/null || true
docker rmi hsmibot-vision-worker:latest 2>/dev/null || true

COMPOSE=(docker compose -p hsmibot-face-ai -f docker-compose.yml -f deploy/docker-compose.vps.override.yml)
if docker network inspect hsmibot-vision >/dev/null 2>&1; then
  COMPOSE+=(-f deploy/docker-compose.vision.override.yml)
fi
if [[ -f /srv/hsmibot/ai-fire-mqtt-password ]]; then
  COMPOSE+=( -f deploy/docker-compose.fire-alarm.override.yml )
fi
"${COMPOSE[@]}" build
"${COMPOSE[@]}" up -d --force-recreate
sleep 5
"${COMPOSE[@]}" ps
curl -fsS --max-time 5 http://127.0.0.1:8100/health || true
echo
# Ready may take until model load finishes.
for i in $(seq 1 36); do
  if curl -fsS --max-time 3 http://127.0.0.1:8100/ready >/dev/null 2>&1; then
    echo "READY ok"
    curl -fsS http://127.0.0.1:8100/ready
    echo
    docker inspect hsmibot-face-ai-face-ai-1 --format '{{range .Config.Env}}{{println .}}{{end}}' | grep -E '^(LIVE_FIRE_CONFIDENCE|LIVE_FIRE_CONFIRM|LIVE_FIRE_INPUT|MIN_FACE|MIN_RECOGNITION)=' || true
    exit 0
  fi
  sleep 5
done
echo "WARN: /ready not up yet; check logs: docker compose -p hsmibot-face-ai logs --tail 100 face-ai"
"${COMPOSE[@]}" logs --tail 80 face-ai || true
exit 1
REMOTE
