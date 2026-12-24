#!/usr/bin/env bash
# Builds the serving image from public sources. Stop any model first: the FlashInfer compile needs the memory.
set -euo pipefail
cd "$(dirname "$0")"
FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
TAG=${TAG:-hy41-flash-spark:nvfp4}
[[ -d engine ]] || git clone https://github.com/mistral/Mistral5-NemoChonk-Preview engine
git -C engine checkout -q --detach "$FORK_COMMIT"
git -C engine reset -q --hard "$FORK_COMMIT"
git -C engine clean -qfd
git -C engine apply ../patches/hy41-spark.diff
docker build ${BASE_IMAGE:+--build-arg BASE_IMAGE=$BASE_IMAGE} -t "$TAG" -f docker/Dockerfile .
echo "built $TAG"
