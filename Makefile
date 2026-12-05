# Single-command entry points. `make test` and `make train` run inside the deployed app container;
# the *-local variants run on the host with uv for development.

COMPOSE ?= docker compose
LOCAL_ENV = ROLL_NO=$${ROLL_NO:-23I-0652} DATA_MODE=offline EVIDENCE_PATH=runtime/evidence \
            MODELS_PATH=runtime/models MLFLOW_TRACKING_URI=file:./runtime/mlruns DATASET_PATH=data/nvda.csv

.PHONY: help up up-mock down ps logs test train test-local train-local train-v1-local select-model data mock-local agent-local api-local \
        api-mock-local

help:
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

up: ## build and start the deployment (offline or replay, from .env)
	$(COMPOSE) up --build -d

up-mock: ## start the deployment plus the local mock of the central API
	$(COMPOSE) --profile mock up --build -d

down: ## stop everything; named volumes (state, models, MLflow) are kept
	$(COMPOSE) --profile mock down

ps: ## container status
	$(COMPOSE) --profile mock ps

logs: ## follow the app log
	$(COMPOSE) logs -f app

test: ## run the test suite inside the deployed app container
	$(COMPOSE) exec app python -m pytest -q -p no:cacheprovider

train: ## train + quality gate inside the deployment (CSV offline, visible data in replay)
	$(COMPOSE) exec app python -m nvda.train

test-local: ## run tests on the host
	uv run pytest -q

data: ## restore the versioned dataset from the packaged DVC remote
	uv run dvc pull

train-local: data ## train on the current DVC snapshot (v2) on the host
	$(LOCAL_ENV) uv run python -m nvda.train --dvc-rev $$(git log -n1 --format=%h -- data/nvda.csv.dvc)

train-v1-local: ## train on DVC snapshot v1 (initial training snapshot)
	mkdir -p runtime
	uv run dvc get . data/nvda.csv --rev c2d75b0 -o runtime/nvda_v1.csv --force
	git show c2d75b0:data/nvda.csv.dvc > runtime/nvda_v1.csv.dvc
	$(LOCAL_ENV) uv run python -m nvda.train --data runtime/nvda_v1.csv --dvc-rev c2d75b0

select-model: data ## walk-forward comparison of candidate models -> evidence/model_selection.json
	uv run python scripts/model_selection.py data/nvda.csv evidence/model_selection.json

mock-local: data ## run the central-API mock on http://127.0.0.1:8080 (token dev-token, session mock-01)
	MOCK_DATASET=data/nvda.csv uv run uvicorn mock_server.app:app --host 127.0.0.1 --port 8080

agent-local: ## run the agent (no HTTP API) in replay mode against `make mock-local`; state in runtime/mock-evidence
	$(LOCAL_ENV) DATA_MODE=replay MARKET_API_URL=http://127.0.0.1:8080 MARKET_API_TOKEN=dev-token SESSION_ID=mock-01 \
	  EVIDENCE_PATH=runtime/mock-evidence MODELS_PATH=runtime/mock-models uv run python -m nvda.agent

api-local: ## run the API + agent offline on http://127.0.0.1:8000 (state in runtime/)
	$(LOCAL_ENV) API_HOST=127.0.0.1 uv run python -m nvda.api

api-mock-local: ## API + agent in replay mode with NO credentials: connect to `make mock-local` from http://127.0.0.1:8000
	$(LOCAL_ENV) DATA_MODE=replay EVIDENCE_PATH=runtime/mock-evidence MODELS_PATH=runtime/mock-models \
	  API_HOST=127.0.0.1 uv run python -m nvda.api
