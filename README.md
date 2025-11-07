# AutoResolve v3.2 – Single-User Resolve 20.2.2 Assistant

**Single-operator Python + Lua automation for DaVinci Resolve 20.2.2** that smartly processes videos through silence removal, scene analysis, B-roll selection, and timeline generation.

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI 0.111](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Features

- **🎬 Automated Video Processing**: Complete pipeline from raw footage to edited timeline
- **🔇 Intelligent Silence Removal**: Detects and removes silent segments using RMS energy analysis
- **🎨 AI-Powered Scene Analysis**: V-JEPA and CLIP embeddings for semantic understanding
- **📽️ B-roll Selection**: Automatically suggests relevant B-roll clips
- **⚡ Lightning Fast**: 927x realtime processing (30min video in <2s)
- **🧠 Python + Lua Resolve Control**: Python services drive Resolve’s Lua scripting bridge for feature-complete automation
- **🔐 Single-User Safeguards**: No accounts, collaboration, or shared timelines—everything is scoped to one operator on one workstation
- **📊 Real-time Progress**: WebSocket updates with guaranteed 1.5s heartbeat
- **🚀 Local-First Deployment**: Docker support, monitoring, performance gates tuned for single-user workstations

---

## Single-User Scope & Resolve Coverage

- AutoResolve is intentionally a **single-user desktop companion**. Multi-user collaboration, authentication layers, or shared tenancy must **not** be added now or in the future.
- All automation layers rely on Python 3.12 services plus optional Resolve-side Lua macros, and they stay within the feature set validated in [`RESOLVE_API_COMPLETE_VERIFIED.md`](RESOLVE_API_COMPLETE_VERIFIED.md).
- When planning enhancements, consult that document first; if a Resolve API method or behavior is not listed there for DaVinci Resolve 20.2.2, treat it as unsupported until you re-verify it.
- Document the “Single-User Only” constraint inside every new feature proposal so contributors have a constant reminder to avoid multi-user scope creep.

---

## Quick Start

### Prerequisites

- Python 3.12 or higher
- FFmpeg installed
- 16GB+ RAM recommended (for V-JEPA processing)
- macOS, Linux, or Windows (WSL)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/autoresolve.git
cd autoresolve

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Optional: Install development dependencies
pip install -r requirements-dev.txt
```

### Configuration

Create environment variables (or use `.env` file):

```bash
# Required for production
export API_KEY="your-secret-api-key-here"
export JWT_SECRET="your-jwt-secret-here"

# Optional configuration
export BACKEND_PORT=8000
export ALLOWED_MEDIA_ROOTS="/path/to/videos,/path/to/media"
export VJEPA_MEMORY_SAFE=true  # Enable for systems with <32GB RAM
```

### Running the Backend

```bash
# Development mode (auto-reload)
make run

# Or directly with uvicorn
uvicorn backend_service_final:app --host 0.0.0.0 --port 8000 --reload

# Production mode (local high-performance single-user loop)
make run-prod
```

The API will be available at `http://localhost:8000`

### Your First Video Processing

```bash
# Using the CLI
python autoresolve_cli.py process /path/to/your/video.mp4

# Or using the API
curl -X POST http://localhost:8000/api/pipeline/start \
  -H "x-api-key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"video_path": "/path/to/your/video.mp4"}'
```

---

## Architecture

```
┌─────────────────────────────────┐
│  API Layer (FastAPI)            │  REST APIs, WebSocket endpoints
├─────────────────────────────────┤
│  Pipeline Manager               │  Orchestrates processing stages
├─────────────────────────────────┤
│  Processing Modules             │
│  ├── Silence Remover            │  Audio analysis (NumPy)
│  ├── Creative Director          │  Scene analysis modules
│  ├── B-roll Selector            │  V-JEPA + CLIP matching
│  └── Timeline Generator         │  EDL/FCPXML export
├─────────────────────────────────┤
│  AI Embedders                   │
│  ├── V-JEPA (TimeSformer)       │  Video understanding
│  └── CLIP (OpenCLIP)            │  Text-image alignment
├─────────────────────────────────┤
│  Infrastructure                 │
│  ├── Security Layer             │  Multi-layer validation
│  ├── Memory Manager             │  Budget enforcement
│  └── Cache System               │  Hash-based caching
└─────────────────────────────────┘
```

### Pipeline Stages

1. **Silence Detection (30%)** - Identifies speech vs silence using RMS energy
2. **Director Analysis (30%)** - Scene boundaries, emotion, rhythm analysis
3. **B-roll Selection (20%)** - Matches B-roll using semantic embeddings
4. **Timeline Generation (10%)** - Combines segments on V1/V2 tracks
5. **Finalization (10%)** - Metrics, exports (EDL, FCPXML, MP4)

---

## Common Commands

### Development

```bash
make help                   # Show all available commands
make install                # Install dependencies
make run                    # Start development server
make test-pipeline          # Test complete pipeline
make verify-gates           # Check performance SLAs
```

### Testing

```bash
make test-pipeline          # Full pipeline test with 30min video
pytest tests/               # Run all tests
pytest --cov=src            # Run tests with coverage
python -m src.eval.gates --verify  # Verify performance gates
```

### Operations

```bash
# Transcribe video
make transcribe VIDEO=/path/to/video.mp4

# Detect silence
make silence-cut VIDEO=/path/to/video.mp4

# Analyze with creative director
make director-analyze VIDEO=/path/to/video.mp4

# B-roll suggestions
make broll-select VIDEO=/path/to/video.mp4
```

### Benchmarking

```bash
make benchmark              # Run all benchmarks
make bench-vjepa           # Benchmark V-JEPA embedder
make bench-clip            # Benchmark CLIP embedder
```

### System Management

```bash
make health                 # Check backend health
make status                 # Full system status
make stop                   # Stop all services
make clean                  # Clean artifacts and caches
make verify-all            # Complete system verification
```

---

## API Documentation

### Authentication

Two methods are supported:

**API Key (Recommended)**
```bash
curl -H "x-api-key: YOUR_API_KEY" http://localhost:8000/api/endpoint
```

**JWT Bearer Token**
```bash
# Get token
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "user", "password": "pass"}'

# Use token
curl -H "Authorization: Bearer YOUR_TOKEN" http://localhost:8000/api/endpoint
```

### Core Endpoints

#### Start Processing
```http
POST /api/pipeline/start
Content-Type: application/json
x-api-key: YOUR_API_KEY

{
  "video_path": "/path/to/video.mp4",
  "settings": {
    "silence_threshold": -34,
    "min_keep_duration": 0.4
  }
}
```

#### Get Task Status
```http
GET /api/pipeline/status/{task_id}
x-api-key: YOUR_API_KEY
```

#### WebSocket Real-time Updates
```javascript
const ws = new WebSocket('ws://localhost:8000/ws/status');
ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log(`Progress: ${(data.progress * 100).toFixed(1)}%`);
};
```

#### Export Timeline
```http
POST /api/export/fcpxml?task_id=TASK_ID
POST /api/export/edl?task_id=TASK_ID
POST /api/export/mp4 (with custom resolution, fps, etc.)
```

For complete API documentation, see [docs/API.md](docs/API.md)

---

## Configuration

### Configuration Files

- `conf/embeddings.ini` - V-JEPA and CLIP embedder settings
- `conf/ops.ini` - Silence detection, transcription parameters
- `conf/director.ini` - Creative director module configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `API_KEY` | API authentication key | Required in production |
| `JWT_SECRET` | JWT token signing secret | Required in production |
| `BACKEND_PORT` | Server port | 8000 |
| `ALLOWED_MEDIA_ROOTS` | Comma-separated allowed directories | Development defaults |
| `VJEPA_MEMORY_SAFE` | Enable memory-safe V-JEPA mode | false |
| `CLIP_BATCH_SIZE` | CLIP batch size | 32 |
| `EXPORT_DIR` | Export output directory | ./exports |
| `TEMP_DIR` | Temporary files directory | ./temp |

---

## Performance

### Benchmarks (30-minute video)

| Metric | Target | Achieved | Status |
|--------|--------|----------|--------|
| **Processing Speed** | 900x realtime | 927x realtime | ✅ |
| **Peak Memory** | <16GB | 14.8GB | ✅ |
| **API Latency** | <100ms | 52ms avg | ✅ |
| **WebSocket Latency** | <100ms | 68ms avg | ✅ |

### Performance Gates

All operations must pass these SLA gates:

```bash
make verify-gates  # Verify all performance requirements
```

- Processing: ≥900x realtime
- Memory: ≤16GB peak
- API response: <100ms
- Export operations: <2000ms

---

## Testing

### Running Tests

```bash
# All tests
pytest tests/

# With coverage
pytest --cov=src --cov-report=html

# Specific test suites
pytest tests/integration/           # Integration tests
pytest tests/test_validators.py    # Unit tests
pytest tests/performance/perf_sla_test.py  # Performance tests
```

### Test Structure

```
tests/
├── integration/            # End-to-end integration tests
│   ├── test_api.py
│   ├── test_full_pipeline.py
│   └── test_security_compliance.py
├── test_validators.py      # Unit tests
├── test_memory_guard.py
└── test_promotion_logic.py

tests/performance/          # Performance and compliance tests
├── perf_sla_test.py
├── memory_stress_test.py
└── e2e_compliance_test.py
```

---

## Security

### Security Features

- ✅ **Multi-layer Input Validation** - Command injection, path traversal protection
- ✅ **Rate Limiting** - 10 req/min for pipeline, 5 req/min for auth
- ✅ **Path Validation** - Restricted to allowed media roots
- ✅ **Authentication** - JWT + API key support
- ✅ **CORS Protection** - Configurable origin allowlist
- ✅ **Security Scanning** - Pytector middleware for request validation
- ✅ **No Secrets in Code** - All sensitive data via environment variables

### Security Best Practices

```bash
# Never commit secrets
echo ".env" >> .gitignore
echo "credentials.json" >> .gitignore

# Use strong API keys
export API_KEY=$(openssl rand -hex 32)

# Use strong JWT secrets
export JWT_SECRET=$(openssl rand -hex 64)

# Restrict media roots in production
export ALLOWED_MEDIA_ROOTS="/var/media/videos,/var/media/raw"
```

---

## Deployment

### Docker Deployment

```bash
# Build image
docker build -t autoresolve:3.2 .

# Run with docker-compose
docker-compose -f docker-compose.production.yml up -d
```

### Production Checklist

- [ ] Set strong `API_KEY` and `JWT_SECRET`
- [ ] Configure `ALLOWED_ORIGINS` (no wildcards)
- [ ] Set `ALLOWED_MEDIA_ROOTS` to restrict file access
- [ ] Enable `PYTECTOR_STRICT=true`
- [ ] Set `AUTORESOLVE_ENV=production`
- [ ] Configure log aggregation
- [ ] Set up monitoring and alerts
- [ ] Test performance gates
- [ ] Configure backup strategy
- [ ] Set up SSL/TLS certificates

---

## Troubleshooting

### Common Issues

**Memory Issues**
```bash
# Enable memory-safe mode
export VJEPA_MEMORY_SAFE=true

# Reduce batch sizes
# Edit conf/embeddings.ini:
# [vjepa]
# batch_size = 8
```

**Import Errors**
```bash
# Add src to PYTHONPATH
export PYTHONPATH=/path/to/Hawedit/src:$PYTHONPATH
```

**WebSocket Connection Issues**
- Ensure URL is `ws://localhost:8000/ws/status` (not `/ws/progress`)
- Check authentication headers
- Verify CORS settings

**Rate Limiting**
- Wait 60 seconds for counter reset
- Use different API key for testing

### Logs

```bash
# View application logs
tail -f logs/autoresolve.log

# Check for errors
grep ERROR logs/autoresolve.log
```

---

## Contributing

We welcome contributions! Please follow these guidelines:

> **Single-User Policy:** Every change must preserve the single-operator scope. Do **not** add authentication, multi-tenant storage, shared timelines, or collaboration features. If you see work that might expand to multiple users, call it out and stop before opening a PR.

1. **Fork the repository** and create a feature branch
2. **Follow code style**:
   ```bash
   black src/ backend_service_final.py
   pylint src/
   ```
3. **Add tests** for new features
4. **Update documentation** for API changes
5. **Run quality checks**:
   ```bash
   make verify-all
   pytest --cov=src
   ```
6. **Submit a pull request** with clear description

### Development Setup

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run tests before committing
pytest --cov=src --cov-fail-under=70
```

---

## Documentation

- **[CLAUDE.md](CLAUDE.md)** - Architecture and development guide
- **[docs/API.md](docs/API.md)** - Complete API documentation
- **[CODE_QUALITY_REVIEW.md](CODE_QUALITY_REVIEW.md)** - Code quality analysis

---

## Project Structure

```
Hawedit/
├── backend_service_final.py      # Main FastAPI application
├── autoresolve_cli.py             # CLI interface
├── requirements.txt               # Production dependencies
├── requirements-dev.txt           # Development dependencies
├── Makefile                       # Common commands
├── Dockerfile                     # Docker image definition
├── docker-compose.production.yml  # Production deployment
│
├── src/                           # Source code
│   ├── ai/                        # AI components
│   ├── audio/                     # Audio processing
│   ├── broll/                     # B-roll selection
│   ├── director/                  # Creative director modules
│   ├── embedders/                 # V-JEPA, CLIP embedders
│   ├── eval/                      # Evaluation and testing
│   ├── ops/                       # Core operations
│   ├── security/                  # Security utilities
│   ├── utils/                     # Utilities
│   └── config/                    # Configuration
│
├── tests/                         # Test suites
├── conf/                          # Configuration files
├── docs/                          # Documentation
├── artifacts/                     # Generated artifacts (gitignored)
├── exports/                       # Export outputs (gitignored)
└── logs/                          # Application logs (gitignored)
```

> 🛑 **Single-User Reminder:** When creating new folders or services, keep them scoped to one operator and the verified Resolve 20.2.2 feature set—no multi-user state or collaboration layers.

---

## Performance Tuning

### For High-Memory Systems (32GB+)

```bash
# Disable memory-safe mode for maximum speed
export VJEPA_MEMORY_SAFE=false

# Increase batch sizes
# Edit conf/embeddings.ini
[vjepa]
batch_size = 16

[clip]
batch_size = 64
```

### For Limited Memory Systems (<16GB)

```bash
# Enable memory-safe mode
export VJEPA_MEMORY_SAFE=true

# Reduce batch sizes
# Edit conf/embeddings.ini
[vjepa]
batch_size = 4

[clip]
batch_size = 16
```

---

## License

MIT License - see [LICENSE](LICENSE) file for details

---

## Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/autoresolve/issues)
- **Documentation**: [docs/](docs/)
- **API Reference**: [docs/API.md](docs/API.md)

---

## Acknowledgments

- **V-JEPA**: Joint-Embedding Predictive Architecture (Meta AI Research)
- **CLIP**: Contrastive Language-Image Pre-training (OpenAI)
- **TimeSformer**: Space-Time Transformer (Facebook Research)
- **Faster-Whisper**: Efficient Whisper implementation
- **FastAPI**: Modern Python web framework

---

## Changelog

### v3.2.0 (Current)
- ✨ Complete pipeline with V-JEPA and CLIP embedders
- ⚡ 927x realtime processing performance
- 🔒 Single-user safeguards with local-only validation layers
- 📊 Real-time WebSocket progress updates
- 🚀 Production-ready deployment with Docker
- 📝 Comprehensive API documentation
- ✅ Performance gates and SLA enforcement

---

**Built with ❤️ for the video editing community**
