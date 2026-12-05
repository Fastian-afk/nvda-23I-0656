set -e
IMAGE_TAG="${1:-latest}"
export NVDA_IMAGE="ghcr.io/fastian-afk/nvda-23i-0656:${IMAGE_TAG}"
docker compose pull nvda-app || true
docker compose up -d --remove-orphans
docker compose ps
