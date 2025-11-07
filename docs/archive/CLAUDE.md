# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**AutoResolve** (v3.2 stable, v5.0 in development) is an enterprise-grade AI-powered video editing pipeline that automatically processes videos through silence removal, scene analysis, B-roll selection, timeline generation, and intelligent automation. The system uses FastAPI for the backend API, V-JEPA and CLIP embedders for video understanding, and integrates with DaVinci Resolve 18+ API for professional editing workflows.

**Version Status:**
- **v3.2** - Production-ready core pipeline (silence removal, embeddings, B-roll)
- **v4.0** - Smart features (Resolve remote control, transcript director, beat sync, face framing, chapter generation, multi-cam)
- **v5.0** - In development (auto captions, Fairlight automation, smart reframe, text-based editor, color grading AI)

## Key Architecture Components

### 1. Backend Service (`backend_service_final.py`)
- Main FastAPI application serving REST APIs and WebSocket endpoints
- Handles video processing pipeline orchestration
- Manages authentication (JWT + API key), rate limiting, and security scanning
- Real-time progress tracking via WebSocket with guaranteed 1.5s heartbeats
- Export support for FCPXML, EDL, and MP4 formats

### 2. Pipeline Processing Flow
The video processing pipeline runs through these stages:
1. **Silence Detection** (30%) - `src/ops/silence.py` - Detects speech windows using RMS energy analysis
2. **Director Analysis** (30%) - `src/director/creative_director.py` - Orchestrates scene, emotion, rhythm, continuity analysis
3. **B-roll Selection** (20%) - `src/broll/selector.py` - Selects B-roll clips using embeddings
4. **Timeline Generation** (10%) - Combines keep windows with B-roll on V1/V2 tracks
5. **Finalization** (10%) - Performance metrics, export path generation

### 3. Video Embedders
- **V-JEPA Embedder** (`src/embedders/vjepa_embedder.py`) - TimeSformer-based video understanding with temporal attention
- **CLIP Embedder** (`src/embedders/clip_embedder.py`) - OpenCLIP for semantic video-text alignment
- Both support caching via `src/utils/cache.py` with hash-based keys

### 4. Director Modules (`src/director/`)
- `creative_director.py` - Orchestrator for all analysis modules
- `narrative.py` - Story beat detection
- `emotion.py` - Tension analysis
- `rhythm.py` - Pace detection
- `continuity.py` - Shot boundary detection
- `emphasis.py` - Saliency tracking

### 5. Service Layer (`src/services/`)
Refactored enterprise services with clean separation:
- **`security_service.py`** - Unified security validation (command injection, path traversal, script injection, size limits)
- **`auth_service.py`** - JWT authentication, user repository, password hashing (Bcrypt)
- **`rate_limit_service.py`** - Token bucket rate limiting with atomic operations
- **`export_service.py`** - Multi-format exports (EDL, FCPXML, MP4) with factory pattern
- **`planning_service.py`** - Future: AI-driven edit planning

### 6. Security & Validation
- `src/security/pytector_middleware.py` - ASGI middleware for request scanning
- `src/security/path_validator.py` - Path traversal prevention with allowlist
- `src/security/backend_security.py` - Backend-specific security utilities
- Multi-layer validation via `SecurityService` with pluggable validators
- Environment-based modes (strict in production via `PYTECTOR_STRICT=true`)

### 7. Memory Management
- `src/utils/memory.py` - Budget enforcement and RSS tracking
- `src/utils/memory_guard.py` - Automatic cleanup on OOM conditions
- Memory-safe modes for V-JEPA processing (`VJEPA_MEMORY_SAFE=true`)

## Common Development Commands

### Running the Backend
```bash
make run                    # Development server with auto-reload
make run-prod              # Production server with 4 workers
uvicorn backend_service_final:app --host 0.0.0.0 --port 8000 --reload
```

### Testing
```bash
make test-pipeline         # Test complete pipeline with 30min video
make verify-gates          # Verify performance gates (RTF, memory, latency)
pytest tests/integration/  # Run integration tests
pytest tests/              # Run all tests
```

### Benchmarking
```bash
make benchmark             # Run all benchmarks
make bench-vjepa          # Benchmark V-JEPA embedder only
make bench-clip           # Benchmark CLIP embedder only
python -m src.eval.gates --verify  # Verify performance SLAs
```

### Operations
```bash
make transcribe VIDEO=/path/to/video.mp4  # Transcribe video
make silence-cut VIDEO=/path/to/video.mp4 # Detect silence
make director-analyze VIDEO=/path/to/video.mp4  # Run creative director
make broll-select VIDEO=/path/to/video.mp4      # B-roll suggestions
```

### System Management
```bash
make health               # Check backend health
make status               # Show full system status
make stop                 # Stop all services
make clean                # Clean artifacts and caches
make verify-all          # Complete system verification
```

## Configuration Files

- `conf/embeddings.ini` - Embedder settings (V-JEPA, CLIP batch sizes, strategies)
- `conf/ops.ini` - Operation settings (silence thresholds, padding)
- `conf/director.ini` - Creative director parameters
- `requirements.txt` - Python dependencies (torch, transformers, fastapi, etc.)
- `Makefile` - All operational commands

## Environment Variables

### Required for Production
```bash
API_KEY=your-secret-api-key              # API authentication
JWT_SECRET=your-jwt-secret               # JWT token signing
USERS_CREDENTIALS_JSON='[{"username":"user","password_hash":"$2b$..."}]'
```

### Optional Configuration
```bash
BACKEND_PORT=8000                        # Server port
BACKEND_VERSION=3.2.0                    # Version string
AUTORESOLVE_ENV=dev|prod                 # Environment mode
ALLOWED_ORIGINS=http://localhost:3000    # CORS origins
EXPORT_DIR=/path/to/exports              # Export directory
TEMP_DIR=/path/to/temp                   # Temporary files
```

### Performance Tuning
```bash
VJEPA_MEMORY_SAFE=true                   # Enable memory-safe V-JEPA mode
CLIP_BATCH_SIZE=32                       # CLIP batch size
MAX_CONCURRENT_TASKS=4                   # Concurrent pipeline tasks
```

### Security
```bash
PYTECTOR_STRICT=true                     # Enable strict security scanning
```

## API Architecture

### Authentication
- **API Key**: `x-api-key` header (recommended for service-to-service)
- **JWT Bearer**: OAuth2-style tokens via `/auth/login` and `/auth/refresh`
- Both methods are supported; API key is checked first

### Key Endpoints
- `POST /api/pipeline/start` - Start video processing (rate limited: 10/min per IP)
- `GET /api/pipeline/status/{task_id}` - Get task status
- `POST /api/pipeline/cancel/{task_id}` - Cancel processing
- `WS /ws/status` - Real-time progress updates (1.5s heartbeat)
- `POST /api/export/edl` - Export EDL format
- `POST /api/export/fcpxml` - Export Final Cut Pro XML
- `POST /api/export/mp4` - Export rendered MP4

### Rate Limiting
- Pipeline start: 10 requests/minute per IP (atomic counter with thread lock)
- Login: 5 attempts/minute per IP
- Downloads: 5 requests/minute per IP

## Performance Requirements (Gates)

### Processing Speed
- **Target**: 900x realtime (30min video in <2s)
- **Typical**: 927x realtime achieved
- **Minimum**: 30x realtime

### Memory Limits
- **Peak**: <16GB during V-JEPA processing
- **Steady state**: <1GB
- **UI Memory**: <200MB

### API Response Times
- Health check: <50ms
- Pipeline start: <100ms
- Export operations: <2000ms
- Status queries: <100ms

### WebSocket Latency
- Progress updates: <100ms from generation to client delivery
- Heartbeat: Every 1.5s guaranteed

## v4.0 Smart Features (Implemented)

### Resolve Integration (`src/resolve/`)
- **`resolve_remote.py`** - DaVinci Resolve API control using **REAL API methods only**
- **`davinci_api.py`** - Alternative API wrapper (updated to remove unsupported features)
- **Features:** Timeline creation, media import, clip placement, markers, rendering, XML export
- **Limitations:** No direct transition, text overlay, or complex color grading support
- **Requirements:** DaVinci Resolve 18+ with external scripting enabled (Preferences > System > General)
- **Documentation:** See `RESOLVE_API_AUDIT.md` for detailed API capabilities

### AI Features (`src/ai/`, `src/director/`)
- **`face_framing.py`** - OpenCV DNN face detection + composition analysis
- **`chapter_generator.py`** - AI chapter detection from transcripts
- **`transcript_director.py`** - Content analysis (questions, emphasis, fillers, pauses)
- **`beat_detector.py`** (`src/audio/`) - Librosa-based beat sync and tempo detection
- **`multicam_sync.py`** (`src/ops/`) - Audio correlation multi-camera sync

**Note:** See `SMART_FEATURES.md` for detailed v4 feature documentation and examples.

## v5.0 Features (In Development)

Architecture defined in `AUTORESOLVE_V5_ARCHITECTURE.md`. **IMPORTANT:** All features now use **ONLY** real DaVinci Resolve API methods verified against v20.2.2 documentation (see `RESOLVE_API_AUDIT.md`).

### ✅ Supported v5 Features (Real API):
- **Auto Caption Generator** (`src/ai/auto_caption.py`) - Uses `Timeline.CreateSubtitlesFromAudio()`
- **Smart Reframe** (`src/ai/smart_reframe.py`) - Uses `TimelineItem.SmartReframe()`
- **Magic Mask** - Uses `TimelineItem.CreateMagicMask(mode)`
- **Stabilization** - Uses `TimelineItem.Stabilize()`
- **Scene Detection** - Uses `Timeline.DetectSceneCuts()`
- **Color Grading (Limited)** - Uses `Graph.SetLUT()`, `TimelineItem.SetCDL()`
- **Fairlight Presets** - Uses `Project.ApplyFairlightPresetToCurrentTimeline()`

### ⚠️ Partially Supported (Workarounds Required):
- **Text-Based Editor** (`src/director/text_based_editor.py`) - Uses markers + transcript analysis (no direct API)
- **Shot Classifier** (`src/ai/shot_classifier.py`) - Reads clip properties (no AI API)
- **Quality Analyzer** (`src/core/quality_analyzer.py`) - Analyzes via properties (no direct API)

### ❌ Not Supported by Resolve API (Removed/Deprecated):
- **Transitions** - No API for direct transition application
- **Audio Effects** - Limited to Fairlight presets only
- **Motion Tracking** - Requires manual Fusion page work
- **Speed Ramping** - Limited API support

**Requirements:** DaVinci Resolve 20.2.2+ for full v5 API support
**Documentation:** See `RESOLVE_API_AUDIT.md` for complete analysis of supported vs unsupported features

## Testing Strategy

### Test Organization
```
tests/
├── integration/              # End-to-end tests
│   ├── test_api.py          # REST API endpoints
│   ├── test_full_pipeline.py # Complete pipeline flow
│   ├── test_security_compliance.py # Security validation
│   ├── test_production_e2e.py # Production scenarios
│   ├── test_export_integration.py # Export service tests
│   ├── test_rate_limiter_integration.py # Rate limiting
│   └── test_services_live.py # Live service integration
├── services/                 # Service layer unit tests
│   ├── test_security_service.py
│   └── test_auth_service.py
├── v5/                       # v5 feature tests
│   └── test_v5_smoke.py
├── test_*.py                 # Unit tests (validators, memory, config, etc.)
└── run_tests_manual.py       # Manual test runner
```

### Running Tests
```bash
# All tests
pytest tests/

# Specific test suites
pytest tests/integration/              # Integration only
pytest tests/services/                 # Service layer only
pytest tests/v5/                       # v5 features only

# With coverage
pytest --cov=src --cov-report=html tests/

# Single test file
pytest tests/test_validators.py -v

# Single test function
pytest tests/test_validators.py::test_specific_function -v
```

### Performance & Evaluation
- `src/eval/gates.py` - Performance gate verification (make verify-gates)
- `src/eval/ablate_vjepa_vs_clip.py` - Embedder comparison
- `src/eval/eval_director.py` - Director module quality metrics

## Important Implementation Notes

### Memory Safety
- Always use `enforce_budget()` context manager for large operations
- V-JEPA processing can spike to 16GB; enable `VJEPA_MEMORY_SAFE=true` for constrained environments
- Memory guard automatically triggers cleanup on OOM conditions

### Security Considerations
- **Path validation is mandatory** for all file operations
  - Use `validate_input_path()` from `src/security/path_validator.py`
  - Paths must be within `ALLOWED_MEDIA_ROOTS` (configured via environment)
  - Default roots are user-specific in dev mode (see `path_validator.py:53-57`)
- **All user input validation** via `SecurityService`
  - `_pytector_scan()` delegates to `SecurityService.validate_all()`
  - Pluggable validators: command injection, path traversal, script injection, size limits
  - Backend uses `_security_service` singleton (initialized at startup)
- **Task ID validation**: Must match `[A-Za-z0-9._-]{1,64}` to prevent path traversal
- **Export paths**: Must stay within `EXPORT_DIR` (default: `./exports`)
- **Rate limiting**: Atomic counter with thread lock (not just SlowAPI decorator)
  - Pipeline: 10 req/min per IP
  - Auth: 5 req/min per IP
  - Downloads: 5 req/min per IP

### Caching Strategy
- Embeddings are cached in `artifacts/cache/` with hash-based keys
- Cache keys include: file path, content hash, parameters
- Use `src.utils.cache.key()`, `load()`, `save()` for consistent caching

### WebSocket Implementation
- Connection requires authentication (API key or JWT)
- Origin validation in production against `ALLOWED_ORIGINS`
- Guaranteed heartbeat every 1.5s with task snapshots
- Automatic reconnection handling for disconnected clients

### Timeline Architecture
- V1 track: Main video segments (from silence removal keep windows)
- V2 track: B-roll overlays (from selector)
- Clips stored as `{id, type, start, end/duration, track}`
- Timeline manager supports create, add, move, delete, export operations

## Common Patterns

### Running a Pipeline Task
```python
from src.ops.silence import SilenceRemover
from src.director.creative_director import analyze_video
from src.broll.selector import BrollSelector

# 1. Silence detection
remover = SilenceRemover()
cuts_data, metrics = remover.remove_silence(video_path)
keep_windows = cuts_data["keep_windows"]

# 2. Scene analysis
director_analysis = analyze_video(video_path)
scenes = director_analysis["scenes"]

# 3. B-roll selection
selector = BrollSelector()
selection_data, broll_metrics = selector.select_broll(video_path)
```

### Memory-Safe Processing
```python
from src.utils.memory import Budget, enforce_budget

with enforce_budget(Budget(max_rss_gb=14.0, warmup_gb=8.0)):
    # Memory-intensive operation
    embeddings = embedder.embed_segments(video_path)
```

### Caching Embeddings
```python
from src.utils.cache import key, load, save

cache_key = key(video_path, "vjepa", fps=1.0, window=16)
cached = load(cache_key)
if cached:
    return cached["embeddings"]

result = compute_embeddings(video_path)
save(cache_key, {"embeddings": result})
```

## Development Workflow

### Setting Up Development Environment
```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt  # Core v3.2 dependencies
pip install -r requirements_v5.txt  # v5 features (optional)
pip install -r requirements-dev.txt  # Development tools (optional)

# 3. Set PYTHONPATH (important!)
export PYTHONPATH=$PWD/src:$PYTHONPATH

# 4. Configure environment
cp env.example .env  # Create from example
# Edit .env with your settings (API_KEY, JWT_SECRET, etc.)

# 5. Verify setup
make verify-all
```

### Running Tests During Development
```bash
# Quick smoke test
pytest tests/test_validators.py -v

# Run tests for module you're working on
pytest tests/services/test_security_service.py -v

# Run integration tests (slower)
pytest tests/integration/ -v

# Watch mode (requires pytest-watch)
ptw tests/
```

### Code Quality Checks
```bash
# Linting
black src/ backend_service_final.py  # Auto-format
flake8 src/  # Check style

# Type checking (if mypy installed)
mypy src/

# Run quality verification script
bash scripts/quality_check.sh  # If exists
```

### Common Development Tasks

#### Adding a New API Endpoint
1. Add route to `backend_service_final.py`
2. Add request/response models (Pydantic `BaseModel`)
3. Add security validation via `_pytector_scan()`
4. Add rate limiting via `_rate_limiter.check_rate_limit()`
5. Add tests to `tests/integration/test_api.py`
6. Update API documentation

#### Adding a New AI Feature (v5 Pattern)
1. Create module in appropriate directory (`src/ai/`, `src/director/`, etc.)
2. Add configuration to `src/config/features_v5.py`
3. Add unit tests in `tests/v5/`
4. Add example to `examples/v5_demos/`
5. Update `SMART_FEATURES.md` documentation

#### Adding a New Security Validator
1. Create validator class implementing `Validator` interface in `src/services/security_service.py`
2. Register with `SecurityService` in `backend_service_final.py:69-76`
3. Add tests to `tests/services/test_security_service.py`

## Troubleshooting

### Common Issues

#### Memory Issues
```bash
# Enable memory-safe mode
export VJEPA_MEMORY_SAFE=true

# Check available memory
make check-memory

# Reduce batch sizes (edit conf/embeddings.ini)
[vjepa]
batch_size = 4  # Down from 16

[clip]
batch_size = 16  # Down from 32
```

#### Import Errors
```bash
# Most common fix: Add src to PYTHONPATH
export PYTHONPATH=/path/to/Hawedit/src:$PYTHONPATH

# Verify imports work
python -c "from src.ops.silence import SilenceRemover; print('OK')"
```

#### WebSocket Connection Issues
- **Wrong URL**: Use `ws://localhost:8000/ws/status` (NOT `/ws/progress` or `/ws/{task_id}`)
- **Authentication**: Must provide `x-api-key` header or JWT token
- **CORS**: In production, verify `ALLOWED_ORIGINS` includes your frontend origin
- **Heartbeat**: Client should expect message every 1.5s

#### Rate Limiting Errors
```bash
# Wait for counter reset (60 seconds)
# Or restart backend to clear in-memory counters

# Check current limits in backend logs
# Look for "Rate limit exceeded" messages

# Disable rate limiting temporarily (dev only)
# Comment out rate limit checks in backend_service_final.py
```

#### DaVinci Resolve Connection Failures
```bash
# 1. Verify Resolve is running
# 2. Enable external scripting:
#    Preferences > System > General > External scripting using: Local

# 3. Test connection
python -c "from src.resolve.resolve_remote import ResolveRemote; r = ResolveRemote(); print('Connected' if r.connect() else 'Failed')"
```

#### Performance Below Gates
```bash
# Check what's slow
make benchmark

# Common fixes:
# - Enable GPU acceleration (check PyTorch CUDA/MPS)
# - Increase batch sizes (if you have memory)
# - Clear cache: make clean-cache
# - Check if other processes are using resources
```

## Project-Specific Patterns & Conventions

### Code Organization
- **Service Layer Pattern**: Enterprise services in `src/services/` with dependency injection
  - Example: `AuthenticationService` receives `TokenManager`, `UserRepository`, `PasswordHasher`
  - Factory pattern for exports: `ExportServiceFactory.create(format)`
- **Validator Pattern**: Security validators implement common interface, registered with `SecurityService`
- **Context Managers**: Use for resource cleanup (e.g., `ResolveRemote()`, `enforce_budget()`)

### Important Technical Decisions
- **No LibROSA for silence detection** - Uses NumPy sliding windows for RMS energy analysis
  - LibROSA only used for beat detection (`src/audio/beat_detector.py`)
- **No mocks in production code** - All modules are real implementations (mocks only in tests)
- **Embedder caching is critical** - V-JEPA/CLIP are expensive; always check cache first
- **WebSocket heartbeat is mandatory** - Guaranteed 1.5s heartbeat with task snapshots
  - Endpoint: `/ws/status` (NOT `/ws/progress`)
- **Personal use mode available** - Authentication can be disabled for single-user deployments
  - See `DEPLOYMENT_CHECKLIST.md` and `PERSONAL_USE_README.md`

### Dependencies & Requirements
- **Python 3.12+** required (type hints, pattern matching)
- **FastAPI 0.111+** for async/await and modern features
- **PyTorch** for V-JEPA and CLIP embedders
- **FFmpeg** must be installed and in PATH
- **DaVinci Resolve 18+** for v4 features, 20.2.2+ for v5 features
- **No external API calls** - All processing is local (privacy-first design)

### File Naming Conventions
- Production backend: `backend_service_final.py` (not `app.py` or `main.py`)
- Config files: `conf/*.ini` (not YAML or JSON)
- Test files: `test_*.py` or `*_test.py`
- Documentation: Markdown with ALL_CAPS for major docs (e.g., `CLAUDE.md`, `SMART_FEATURES.md`)

## Key Documentation References

### Architecture & Planning

- **`AUTORESOLVE_V5_ARCHITECTURE.md`** - Complete v5.0 architecture, feature modules, API integration
- **`QUICK_START_V5.md`** - v5.0 quick start guide with examples
- **`README.md`** - Project overview, installation, quick start, API docs

### Feature Documentation

- **`SMART_FEATURES.md`** - Complete guide to v4.0 smart features (Resolve control, transcript director, beat sync, face framing, chapters, multi-cam)
- **`GUI_README.md`** - GUI documentation (if applicable)

### Deployment & Operations

- **`DEPLOYMENT_CHECKLIST.md`** - Production deployment checklist
- **`PERSONAL_USE_README.md`** - Personal/single-user deployment guide
- **`PRODUCTION_AUDIT_REPORT.md`** - Security and quality audit results
- **`PRINCIPAL_ENGINEER_REVIEW.md`** - Code review and architecture analysis

### Configuration

- **`conf/embeddings.ini`** - V-JEPA and CLIP embedder settings
- **`conf/ops.ini`** - Silence detection, transcription parameters
- **`conf/director.ini`** - Creative director module configuration
- **`env.example`** - Environment variable template

### Build & Operations

- **`Makefile`** - All operational commands (run, test, benchmark, etc.)
- **`requirements.txt`** - Core v3.2 dependencies
- **`requirements_v5.txt`** - v5.0 additional dependencies
- **`requirements-dev.txt`** - Development tools (pytest, black, etc.)
