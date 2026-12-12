.PHONY: init up health smoke smoke-mock down clean

init:
	python3 tools/init_env.py

up: init
	docker compose build agent
	docker compose up -d --no-build --wait --wait-timeout 150

health:
	docker compose run --rm --no-deps -T agent python -m app.health

smoke-mock: init
	docker compose build agent
	docker compose run --rm --no-deps -T -v ./tests:/srv/tests:ro agent python -m unittest discover -s tests -p test_model_api.py -v

smoke: smoke-mock
	docker compose run --rm --no-deps -T agent python -m app.smoke

down:
	docker compose --profile ollama down

clean:
	docker compose --profile ollama down --volumes
