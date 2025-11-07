# Repository Guidelines

> **Single-User Resolve Assistant:** This repository only supports one operator driving DaVinci Resolve 20.2.2 via Python and Lua scripts validated in `RESOLVE_API_COMPLETE_VERIFIED.md`. Never introduce authentication, collaboration, or multi-user state.

## Project Structure & Module Organization
- `src/` contains the FastAPI backend, pipeline stages, and shared utilities.
- `tests/` mirrors runtime domains (services, v5, ai, integration, ops); place new suites in the matching subtree.
- `scripts/` stores safe runners and coverage helpers; extend automation here instead of adding ad-hoc shell scripts.
- `docs/` collects architecture, CI, and testing briefs—review the relevant note before large refactors.
- `artifacts/`, `datasets/`, `logs/`, and `uploads/` are generated assets; exclude them from commits.

## Build, Test, and Development Commands
- `make install` or `make install-dev` install runtime or developer dependencies.
- `make run` starts the backend with reload; `make run-prod` enables a higher-performance loop on the same single-user workstation (no multi-user scaling).
- `./scripts/run_tests_safe.sh fast|unit|integration|v5` runs curated pytest selections for rapid feedback.
- `./scripts/run_coverage.sh [true]` emits `htmlcov/`, `coverage.xml`, and enforces the 80% coverage gate.
- `python -m src.eval.gates --verify` or `make verify-gates` validates performance and reliability guardrails.

## Coding Style & Naming Conventions
- Target Python 3.12, 4-space indents, and 100-character lines; format with `black .` followed by `isort .`.
- Modules stay lowercase_with_underscores; classes use PascalCase; functions, variables, and tests use snake_case.
- Run `pylint`, `mypy`, and `bandit` before PRs; mypy treats `src/backend/pipeline/*` and `src/ops/timeline_manager` as strict.
- Prefer dataclasses or `pydantic` models from `src/schemas` and avoid new module-level side effects.

## Testing Guidelines
- Pytest drives all suites with strict markers (`unit`, `integration`, `slow`, `performance`) and naming (`test_*.py`, `test_*`).
- Mirror runtime placement: services under `tests/services/`, AI models under `tests/ai/`, operations under `tests/ops/`.
- Maintain ≥80% coverage (CI threshold) and pursue the documented 90% target; stash new coverage artifacts in `artifacts/`.
- Record reproduction commands in PRs, e.g., `./scripts/run_tests_safe.sh unit` or `pytest -k "auth"`.

## Commit & Pull Request Guidelines
- Use the observed convention `type(scope): subject`, e.g., `test(ci): add marker gating`, in present tense ≤72 characters.
- Each commit should pass relevant tests and linters; squash fixups locally before raising a PR.
- PRs need a focused summary, linked issue or tracker ID, command checklist, and evidence (logs, JSON snippets, screenshots) when behaviour changes.
- Flag breaking changes, migrations, or new env vars, and update `env.example` or docs in the same PR.

## Security & Configuration Tips
- Base local settings on `env.example`; never commit real `API_KEY`, `JWT_SECRET`, or customer media.
- Set `VJEPA_MEMORY_SAFE=true` on machines with <32GB RAM and sanitize uploaded media before sharing artifacts externally.
- Treat every change as single-operator only; if you notice multi-user scope creep, stop and realign with `RESOLVE_API_COMPLETE_VERIFIED.md`.
