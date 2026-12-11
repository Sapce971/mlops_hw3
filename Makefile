.PHONY: init up health down clean

init:
	python3 tools/init_env.py

up: init
	docker compose build agent
	docker compose up -d --no-build --wait --wait-timeout 150

health:
	docker compose run --rm --no-deps -T agent python -m app.health

down:
	docker compose --profile ollama down

clean:
	docker compose --profile ollama down --volumes
