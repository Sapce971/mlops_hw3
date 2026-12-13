.PHONY: init build up health smoke smoke-mock smoke-rag smoke-memory smoke-stream smoke-traces smoke-agent smoke-experiment metrics storage-ready seed reindex test-storage test dev dev-extra freeze down clean

EVAL_RUN = docker compose run --rm --no-deps -T -v ./data:/srv/data:ro -v ./evaluation:/srv/evaluation:ro
TEST_RUN = $(EVAL_RUN) -v ./tests:/srv/tests:ro -v ./tools:/srv/tools:ro agent
ATTEMPT ?= 1
CONFIG ?= baseline
export NIMBUSDESK_CONFIG = $(CONFIG)
RUN ?=
PUBLISHED_RUN = experiment-03
QUALITY_RUN = $(EVAL_RUN) --user "$$(id -u):$$(id -g)" -v ./results:/srv/results agent python -u -m

.DEFAULT_GOAL := init
.PHONY: bootstrap bootstrap-health bootstrap-down bootstrap-clean
bootstrap bootstrap-health bootstrap-down bootstrap-clean:
	@python3 -u -m tools.bootstrap $@

.PHONY: eval eval-all judge compare sensitivity verify-archive
eval-all: ALL_BLOCKS = --all
eval eval-all: storage-ready
	$(QUALITY_RUN) evaluation.quality --run "$(RUN)" $(ALL_BLOCKS)

judge compare sensitivity: RUN = $(PUBLISHED_RUN)
judge compare sensitivity: build
	$(QUALITY_RUN) evaluation.$@ --run "$(RUN)"

.PHONY: load load-all rollout release-check verify-release
CONCURRENCY ?= 1
load load-all rollout verify-release demo: RUN = $(PUBLISHED_RUN)
load-all: CONCURRENCY = 1 4 8
load load-all: storage-ready
	$(QUALITY_RUN) evaluation.load --run "$(RUN)" --concurrency $(CONCURRENCY)

rollout: storage-ready
	$(QUALITY_RUN) evaluation.rollout --run "$(RUN)"

release-check: test
	$(TEST_RUN) python -m unittest discover -s tests -p 'release_smoke.py' -v

verify-release: build
	$(EVAL_RUN) -v ./results:/srv/results:ro agent python -m evaluation.verify_release --run "$(RUN)"

verify-archive: build
	python3 tools/verify_archive.py $(if $(RUN),--run "$(RUN)")

.PHONY: demo
demo: verify-release
	docker compose up -d --wait db phoenix
	$(EVAL_RUN) --user "$$(id -u):$$(id -g)" -v ./results:/srv/results -v ./tests:/srv/tests:ro \
		-e PYTHONPATH=/srv/tests -e DEMO_RUN="$(RUN)" -e EXPORT_DEMO_TRACES=1 agent python -m unittest -fv \
		smoke_traces.LiveTraces.test_traces smoke_rag.LiveRetrieval.test_corpus_update
	$(QUALITY_RUN) evaluation.rollout --run "$(RUN)"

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
	$(TEST_RUN) python -m unittest discover -s tests -p 'smoke_traces.py' -v

test-storage: TEST_PATTERN = test_storage.py
test: TEST_PATTERN = test_*.py
smoke-rag: TEST_PATTERN = smoke_rag.py
smoke-memory: TEST_PATTERN = smoke_memory.py
smoke-stream: TEST_PATTERN = smoke_stream.py
.PHONY: smoke-recovery
smoke-recovery: TEST_PATTERN = smoke_recovery.py
smoke-agent: TEST_PATTERN = dev_agent.py
smoke-experiment: TEST_PATTERN = smoke_experiment.py
test-storage test smoke-rag smoke-memory smoke-stream smoke-agent smoke-experiment smoke-recovery: storage-ready
	$(TEST_RUN) python -m unittest discover -s tests -p '$(TEST_PATTERN)' -v

dev: SUITE = dev
dev-extra: SUITE = extra
dev dev-extra: storage-ready
	@set -e; mkdir -p results; \
		path=$$(mktemp results/$(SUITE)-XXXXXXXX); \
		echo "Attempt file: $$path.jsonl"; \
		mv "$$path" "$$path.jsonl"; \
		$(TEST_RUN) python -u -m evaluation.run $(SUITE) --attempt $(ATTEMPT) > "$$path.jsonl"; \
		python3 -m evaluation.grade $(SUITE) "$$path.jsonl"

freeze: build
	mkdir -p results
	$(QUALITY_RUN) evaluation.quality --freeze-only --run "$(RUN)"

down:
	docker compose --profile ollama down

clean:
	docker compose --profile ollama down --volumes
