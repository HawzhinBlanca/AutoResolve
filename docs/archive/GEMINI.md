
# Gemini Code Assistant Context

This document provides a comprehensive overview of the AutoResolve project, to be used as instructional context for the Gemini Code Assistant.

## Project Overview

AutoResolve is an enterprise-grade, AI-powered video editing pipeline designed to automate the video editing process. It takes raw video footage and processes it through a series of stages, including silence removal, scene analysis, B-roll selection, and timeline generation.

**Core Technologies:**

*   **Backend:** Python 3.12+ with FastAPI
*   **AI/ML:** PyTorch, V-JEPA, CLIP, faster-whisper
*   **Data Processing:** NumPy, SciPy, Librosa
*   **Deployment:** Docker, Nginx, Prometheus, Grafana

**Architecture:**

The application follows a modular, service-oriented architecture. The main components are:

*   **API Layer (FastAPI):** Exposes a REST API and WebSocket endpoints for controlling the pipeline and receiving real-time updates.
*   **Pipeline Manager:** Orchestrates the video processing stages.
*   **Processing Modules:** A collection of modules for specific tasks like silence removal, scene analysis, and timeline generation.
*   **AI Embedders:** Uses V-JEPA and CLIP for video and text-image understanding.
*   **Infrastructure:** Includes a security layer, memory management, and caching.

## Building and Running

The project uses a `Makefile` for common development and operational tasks.

**Installation:**

```bash
# Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
make install
```

**Running the Application:**

```bash
# Start the development server (with auto-reload)
make run

# Start the production server
make run-prod
```

**Testing:**

```bash
# Run all tests with coverage
pytest --cov=src

# Run the full pipeline test
make test-pipeline

# Verify performance gates
make verify-gates
```

**Production Deployment:**

The project is designed for production deployment using Docker.

```bash
docker-compose -f docker-compose.production.yml up -d
```

## Development Conventions

**Code Style:**

The project enforces a strict code style using:

*   **`black`** for code formatting.
*   **`isort`** for import sorting.
*   **`flake8`** and **`pylint`** for linting.

These tools are configured in `pyproject.toml` and enforced via pre-commit hooks defined in `.pre-commit-config.yaml`.

**Testing:**

The project has a comprehensive testing strategy, with tests located in the `tests/` directory (including a `tests/performance/` subtree for stress and compliance suites). The tests are written using `pytest` and are categorized into:

*   **Unit tests**
*   **Integration tests**
*   **Performance tests**

Test coverage is measured using `pytest-cov`.

**Plugin System:**

The application features an extensible plugin system that allows for the dynamic loading of new functionalities. The plugin architecture is defined in `src/plugins/plugin_system.py` and supports features like hot-reloading and sandboxing.
