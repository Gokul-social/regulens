#!/usr/bin/env bash
# Builds the ReguLens API image for linux/amd64, pushes it to Artifact
# Registry, and deploys it to Cloud Run.
#
# [MANUAL ACTION REQUIRED before running this script]
#   1. gcloud auth login && gcloud config set project <PROJECT_ID>
#   2. Create the two secrets once (values from your own environment):
#        printf '%s' "$GOOGLE_API_KEY" | gcloud secrets create regulens-google-api-key --data-file=-
#        printf '%s' "$DATABASE_URL"   | gcloud secrets create regulens-database-url   --data-file=-
#   3. export PROJECT_ID=<your-gcp-project> before running this script.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:?Set PROJECT_ID, e.g. export PROJECT_ID=my-gcp-project}"
REGION="${REGION:-us-central1}"
REPO="${REPO:-regulens}"
SERVICE="${SERVICE:-regulens-api}"
TAG="$(git rev-parse --short HEAD 2>/dev/null || date +%s)"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:${TAG}"

echo "==> Enabling required APIs"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com \
  --project "${PROJECT_ID}"

echo "==> Ensuring Artifact Registry repo exists"
if ! gcloud artifacts repositories describe "${REPO}" --location "${REGION}" --project "${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${REPO}" \
    --repository-format=docker \
    --location "${REGION}" \
    --project "${PROJECT_ID}"
fi

echo "==> Authenticating Docker to Artifact Registry"
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet --project "${PROJECT_ID}"

echo "==> Building and pushing linux/amd64 image: ${IMAGE}"
docker buildx build --platform=linux/amd64 -t "${IMAGE}" --push .

echo "==> Deploying to Cloud Run"
gcloud run deploy "${SERVICE}" \
  --image "${IMAGE}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --platform managed \
  --cpu 2 \
  --memory 2Gi \
  --concurrency 10 \
  --min-instances 0 \
  --max-instances 5 \
  --timeout 300 \
  --port 8080 \
  --set-secrets "GOOGLE_API_KEY=regulens-google-api-key:latest,DATABASE_URL=regulens-database-url:latest" \
  --no-allow-unauthenticated

echo "==> Done. Service URL:"
gcloud run services describe "${SERVICE}" --project "${PROJECT_ID}" --region "${REGION}" --format='value(status.url)'
