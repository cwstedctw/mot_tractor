.PHONY: help install test format lint clean run-track run-eval

help:
	@echo "YOLO Tracker Project - Available Commands"
	@echo "=========================================="
	@echo "install      - Install dependencies using uv"
	@echo "test         - Run test suite"
	@echo "format       - Format code with black"
	@echo "lint         - Run flake8 linter"
	@echo "clean        - Remove generated files"
	@echo "run-track    - Run tracking on example video"
	@echo "run-eval     - Run evaluation on MOT17"

install:
	uv python install 3.12
	uv sync --all-extras
	mkdir -p models data/raw data/processed data/results

test:
	uv run pytest tests/ -v

format:
	uv run black src/ tests/ main.py

lint:
	uv run flake8 src/ tests/ main.py --max-line-length=100

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	rm -rf .pytest_cache htmlcov .coverage
	rm -rf build/ dist/ *.egg-info/

run-track:
	uv run python main.py --track \
		--video data/raw/MOT17/train/MOT17-02-DPM/img1/%06d.jpg \
		--output data/results/MOT17-02-DPM.mp4

run-eval:
	uv run python main.py --evaluate \
		--dataset data/raw/MOT17 \
		--results data/results
