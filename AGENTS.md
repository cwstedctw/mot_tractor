# Repository Guidelines

## Project Structure & Module Organization
Core tracking logic lives in `src/` with dedicated packages for detection, tracking, evaluation, and shared utilities; keep new modules inside the closest matching package and expose public entry points via the package `__init__.py`. Runtime configuration is stored in `configs/`, while reusable scripts and dataset helpers sit in `scripts/`. Persistent artifacts such as YOLO weights belong in `models/`, and experiment outputs should stay under `data/results/`. Keep CLI entry points concentrated in `main.py` and mirror any new API surface with regression coverage in `tests/`.

## Build, Test, and Development Commands
Create an isolated environment with `uv python install 3.12 && uv sync --all-extras`. Use `uv run python main.py --track --config configs/default_config.yaml` for end-to-end smoke runs and `uv run python main.py --evaluate --dataset data/raw/MOT17` for metric checks. Run the focused test suite with `uv run env PYTHONPATH=. pytest tests/` and fast iteration via `uv run env PYTHONPATH=. pytest tests/test_tracking.py -k MyTracker`. Format and lint before pushing: `uv run black src/ tests/` and `uv run flake8 src/ tests/`.

## Coding Style & Naming Conventions
Follow Black's default formatting (88-char lines, double quotes) and PEP8 naming. Modules and packages use snake_case, classes use CapWords, and CLI arguments stay in kebab-case. Prefer type hints in public functions, keep configuration keys lowercase with underscores, and store experiment configs as YAML under `configs/`. Avoid committing large binaries outside `models/` and `data/results/`.

## Testing Guidelines
Use pytest fixtures to stub heavy models; lightweight samples can live in `data/processed/fixtures/`. Name files `test_<module>.py` and test functions `test_<behavior>__<condition>` to align with current coverage. Add regression tests whenever you touch detection parsing, tracker updates, or evaluation metrics, and include one integration test whenever changing `main.py`.

## Commit & Pull Request Guidelines
Repository history is currently minimal, so adopt Conventional Commit prefixes (e.g., `feat:`, `fix:`, `docs:`) to keep logs searchable. Commits should isolate logical changes and include updates to configs or docs when behavior shifts. Pull requests need a short summary, reproduction or test commands in a checklist, and links to relevant issues or MOT experiments; add before/after metrics or screenshots for tracking or visualization changes.
