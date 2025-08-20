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
LOCAL_PATH=${LOCAL_PATH:-./}
SSH_KEY=${SSH_KEY:?SSH_KEY not set}
RSYNC_PATH=${RSYNC_PATH:-$(which rsync)}
SSH_PATH=${SSH_PATH:-$(which ssh)}


# Sincronizar toda la carpeta desde la máquina remota a la local
$RSYNC_PATH -avz --exclude='~$*' -e "$SSH_PATH -p $REMOTE_PORT -i $SSH_KEY" \
  ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PATH}/ ${LOCAL_PATH}

echo "Sincronización completada. Todo el contenido remoto se ha actualizado en la máquina local."
