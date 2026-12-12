.PHONY: init build up health smoke smoke-mock smoke-rag smoke-memory smoke-stream smoke-traces metrics storage-ready seed reindex test-storage test dev down clean

init:
	python3 tools/init_env.py

build: init
	docker compose build agent

up: build
	docker compose up -d --no-build --wait --wait-timeout 150

health:
	docker compose run --rm --no-deps -T agent python -m app.health

smoke-mock: build
	docker compose run --rm --no-deps -T -v ./tests:/srv/tests:ro agent python -m unittest discover -s tests -p test_model_api.py -v

smoke: smoke-mock
	docker compose run --rm --no-deps -T agent python -m app.smoke

storage-ready: build
	docker compose up -d --wait db

seed: storage-ready
	docker compose run --rm --no-deps -T -v ./data:/srv/data:ro agent python -m app.seed

reindex: storage-ready
	docker compose run --rm --no-deps -T agent python -m app.memory

metrics:
	docker compose run --rm --no-deps -T agent python -m app.metrics

smoke-traces: storage-ready
	docker compose up -d --wait phoenix
	docker compose run --rm --no-deps -T -v ./data:/srv/data:ro -v ./tests:/srv/tests:ro agent \
		python -m unittest discover -s tests -p 'smoke_traces.py' -v

test-storage: TEST_PATTERN = test_storage.py
test: TEST_PATTERN = test_*.py
smoke-rag: TEST_PATTERN = smoke_rag.py
smoke-memory: TEST_PATTERN = smoke_memory.py
smoke-stream: TEST_PATTERN = smoke_stream.py
dev: TEST_PATTERN = dev_agent.py
test-storage test smoke-rag smoke-memory smoke-stream dev: storage-ready
	docker compose run --rm --no-deps -T -v ./data:/srv/data:ro -v ./tests:/srv/tests:ro agent \
		python -m unittest discover -s tests -p '$(TEST_PATTERN)' -v

down:
	docker compose --profile ollama down

clean:
	docker compose --profile ollama down --volumes
