.PHONY: ingest index eval-dev smoke test up

ingest:
	uv run python -m lexrag.ingest.parse --all

index:
	uv run python -m lexrag.index --strategy section --model bge --header off

eval-dev:
	uv run python -m eval.run_eval --split dev --config configs/baseline.json --retrieval-only

smoke:
	uv run python -m eval.smoke_eval --mode cached --threshold 0.6333

test:
	uv run pytest -q

up:
	docker compose up --build
