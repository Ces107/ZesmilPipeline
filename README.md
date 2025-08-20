# Pre - alpha: zesMilPipeline

zesMilPipeline is a research pipeline for multiple instance learning applied to skin classification. It includes infrastructure and deployment scripts so you can reproduce the training and evaluation results.

## Features
- Docker-based environment with `Dockerfile` and `docker-compose.yml` for reproducible runs.
- Experiment runner supporting configurable datasets and embeddings.
- Training, validation and reporting utilities with export to text and Excel.

## Quickstart
```bash
# clone repository
# copy environment template and adjust
cp .env.example .env

# build and run
docker-compose up --build

# or run directly
python -m pipeline.main --train_csv <path> --val_csv <path> --test_csv <path>
```

## Configuration
All sensitive or configurable values are provided through environment variables loaded from a `.env` file.  This file is ignored by git; copy the provided template and fill in your own values:

```
cp .env.example .env
# edit .env and set paths/credentials
```

Recommended practice is to keep `.env` outside version control and, if needed, use tools such as [direnv](https://direnv.net/) or secret managers in CI pipelines.

### Important variables

```
# dataset path mounted into the container
DATA_DIR=/absolute/path/to/dataset

# remote deployment (used by deploy.sh and fetch.sh)
REMOTE_USER=your_user
REMOTE_HOST=server.example.com
REMOTE_PORT=22
REMOTE_PATH=/remote/workdir
SSH_KEY=~/.ssh/id_ed25519
CONTAINER_NAME=mil_pipeline
IMAGE_NAME=mil_pipeline_image
# optional overrides
LOCAL_PATH=./
RSYNC_PATH=/usr/bin/rsync
SSH_PATH=/usr/bin/ssh
```

## Deployment
Use `deploy.sh` for remote deployment or `fetch.sh` to gather experiment artifacts. Both scripts read their configuration from the environment variables defined above so that no sensitive data (hosts, usernames, keys) is stored in the repository.

The compose setup exposes the service for local experimentation.

## Contributing
Pull requests and issues are welcome. Please open a discussion before major changes.

## License
Released under the MIT License. See [LICENSE](LICENSE).
