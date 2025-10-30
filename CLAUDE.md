# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**AutoResolve v3.2** is an enterprise-grade AI-powered video editing pipeline that automatically processes videos through silence removal, scene analysis, B-roll selection, and timeline generation. The system uses FastAPI for the backend API, V-JEPA and CLIP embedders for video understanding, and integrates with DaVinci Resolve for professional editing workflows.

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

### 5. Security & Validation
- `src/security/pytector_middleware.py` - Request scanning for injection attacks
- `src/security/path_validator.py` - Path traversal prevention
- Multi-layer validation: command injection, script injection, size limits
- Environment-based security modes (strict in production)

### 6. Memory Management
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

## Testing Strategy

### Integration Tests
- `tests/integration/test_api.py` - API endpoint testing
- `tests/integration/test_full_pipeline.py` - End-to-end pipeline
- `tests/integration/test_security_compliance.py` - Security validation
- `tests/integration/test_production_e2e.py` - Production scenarios

### Performance Tests
- `src/tests/perf_sla_test.py` - SLA compliance verification
- `src/tests/memory_stress_test.py` - Memory leak detection
- `src/tests/memory_budget_test.py` - Budget enforcement

### Evaluation
- `src/eval/gates.py` - Performance gate verification
- `src/eval/ablate_vjepa_vs_clip.py` - Embedder comparison
- `src/eval/eval_director.py` - Director module quality metrics

## Important Implementation Notes

### Memory Safety
- Always use `enforce_budget()` context manager for large operations
- V-JEPA processing can spike to 16GB; enable `VJEPA_MEMORY_SAFE=true` for constrained environments
- Memory guard automatically triggers cleanup on OOM conditions

### Security Considerations
- Path validation is mandatory for all file operations (use `validate_input_path()`)
- All user input must pass through `_pytector_scan()` for injection detection
- Task IDs must match `[A-Za-z0-9._-]{1,64}` to prevent traversal
- Export paths must stay within `EXPORT_DIR`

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

## Troubleshooting

### Memory Issues
- Enable `VJEPA_MEMORY_SAFE=true`
- Reduce batch sizes in `conf/embeddings.ini`
- Check available memory with `make check-memory`

### Import Errors
```bash
export PYTHONPATH=/path/to/Hawedit/src:$PYTHONPATH
```

### WebSocket Connection Issues
- URL must be `ws://localhost:8000/ws/status` (not `/ws/progress`)
- Check CORS/Origin headers in production
- Verify authentication headers are present

### Rate Limiting
- Wait 60 seconds for counter reset
- Check `state.rate_limits` for current counts
- Old buckets are cleaned automatically (>1 minute old)

## Project Structure Notes

- **No LibROSA dependency** - Silence detection uses NumPy sliding windows for RMS calculation
- **No mocks in production** - All modules are real implementations
- **Security-first design** - Multiple validation layers on all inputs
- **Performance tracking** - All operations emit metrics and timing data
- **Docker support** - `Dockerfile` and `docker-compose.production.yml` available
