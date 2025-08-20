#!/bin/bash
set -euo pipefail

# Load environment variables from a .env file if present
if [ -f ".env" ]; then
  # shellcheck disable=SC1091
  source .env
fi

REMOTE_USER=${REMOTE_USER:?REMOTE_USER not set}
REMOTE_HOST=${REMOTE_HOST:?REMOTE_HOST not set}
REMOTE_PORT=${REMOTE_PORT:-22}
REMOTE_PATH=${REMOTE_PATH:?REMOTE_PATH not set}
CONTAINER_NAME=${CONTAINER_NAME:-mil_pipeline}
IMAGE_NAME=${IMAGE_NAME:-mil_pipeline_image}
SSH_KEY=${SSH_KEY:?SSH_KEY not set}
RSYNC_PATH=${RSYNC_PATH:-$(which rsync)}
SSH_PATH=${SSH_PATH:-$(which ssh)}
DATA_DIR=${DATA_DIR:?DATA_DIR not set}

TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")

echo "🔄 Haciendo commit y push a Git..."
git add .
git commit -m "Deploy $TIMESTAMP" || echo "No changes to commit"
git push origin main
echo "✅ Git actualizado."

echo "🔄 Sincronizando archivos con rsync..."
$RSYNC_PATH -zar -e "$SSH_PATH -p $REMOTE_PORT -i $SSH_KEY" \
  --exclude=.svn --exclude=.cvs --exclude=.idea --exclude=.DS_Store --exclude=.git --exclude=.hg --exclude=*.hprof --exclude=*.pyc \
  ./ ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PATH}
echo "✅ Sincronización completada."

echo "🚀 Desplegando en Docker remoto..."
$SSH_PATH -p $REMOTE_PORT -i $SSH_KEY ${REMOTE_USER}@${REMOTE_HOST} <<EOF_DEPLOY
  cd ${REMOTE_PATH}
  docker stop ${CONTAINER_NAME} 2>/dev/null && docker rm ${CONTAINER_NAME} 2>/dev/null
  docker rmi -f ${IMAGE_NAME} 2>/dev/null

  docker build --no-cache -t ${IMAGE_NAME} .

  docker run --name ${CONTAINER_NAME} \
    -v \$(pwd)/output:/app/output \
    -v ${DATA_DIR}:/app/data \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    --gpus device=0 \
    -i \
    --rm ${IMAGE_NAME}
EOF_DEPLOY

echo "✅ Despliegue completado con éxito."

