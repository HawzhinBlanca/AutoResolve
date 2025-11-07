# PROFESSIONAL REFACTORING & FIX PLAN - AutoResolve V5

**Date:** 2025-11-07
**Status:** COMPREHENSIVE EXECUTION PLAN
**Estimated Time:** 40 hours (1 week full-time)
**Risk Level:** MEDIUM (with proper testing)

---

## EXECUTIVE SUMMARY

This plan addresses all 4 major issues identified in the brutal reality check:

1. **186 dependency conflicts** (PyTorch corruption + version mismatches)
2. **9 test modules failing to import** (cascading dependency failures)
3. **4176-line God object** (davinci_api.py needs modular refactoring)
4. **Deprecated patterns** (FastAPI/Pydantic V1 patterns throughout)

**Strategy:** Fix dependencies first (enables testing), then refactor code systematically with continuous testing.

**Philosophy:** Professional, incremental changes with git checkpoints. No big-bang rewrites.

---

## PHASE 1: DEPENDENCY RESOLUTION (Day 1-2, 12 hours)

### Issue Analysis

Current state:
- 186 dependency conflict lines from `pip check`
- PyTorch 2.3.1 installed but broken (imports fail)
- Requirements specify torch==2.2.2 but 2.3.1 installed
- whisperx, wan require torch>=2.5.1
- transformers pinned to 4.39.3, but dependencies need 4.48.0+
- 18 missing sub-dependencies

### Root Cause

**Multiple requirements files without reconciliation:**
```
requirements.txt          (main - torch==2.2.2)
requirements-lock.txt     (frozen state)
requirements_v5.txt       (new features)
requirements-dev.txt      (dev tools)
```

**Reality:** Someone ran `pip install` from different files at different times. Result: chaos.

### Solution Strategy

**Approach:** Bottom-up dependency resolution starting with conflicting base packages.

#### Step 1.1: Create Clean Virtual Environment (1 hour)

**Why:** Current environment is corrupted. Fresh start is faster than debugging.

```bash
# 1. Document current state
pip freeze > /tmp/broken_environment.txt
pip check > /tmp/conflicts_before.txt

# 2. Create fresh Python 3.11 environment (3.12 has compatibility issues)
python3.11 -m venv venv_refactored
source venv_refactored/bin/activate

# 3. Upgrade pip/setuptools
pip install --upgrade pip setuptools wheel

# 4. Verify clean slate
pip list  # Should show only pip, setuptools, wheel
```

**Checkpoint:** Clean environment ready

#### Step 1.2: Install Core Dependencies in Correct Order (3 hours)

**Critical:** Install in dependency tree order (leaves first, trunk last).

```bash
# LAYER 1: System/Math libraries (no dependencies)
pip install numpy==1.26.4
pip install scipy==1.11.4

# LAYER 2: PyTorch (before anything that depends on it)
# Use 2.5.1 to satisfy whisperx and wan requirements
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1

# Verify PyTorch works
python3 -c "
from torch import nn, Tensor
import torch.nn.functional as F
print(f'✓ PyTorch {torch.__version__} working')
print(f'✓ nn module: {nn.__name__}')
print(f'✓ Tensor type: {Tensor}')
"

# LAYER 3: Transformers (depends on torch)
# Upgrade to satisfy whisperx requirements
pip install transformers==4.48.0

# LAYER 4: ML dependencies (depend on torch/transformers)
pip install sentence-transformers==2.5.1
pip install peft==0.10.0
pip install open-clip-torch==2.24.0  # Latest compatible

# LAYER 5: Audio processing (depends on torch)
pip install faster-whisper==1.0.3  # Upgrade from 1.0.1
pip install librosa==0.10.1
pip install soundfile==0.12.1
pip install pyloudnorm==0.1.1

# LAYER 6: Computer vision
pip install pillow==10.3.0
pip install av==12.1.0
pip install opencv-python==4.9.0.80
pip install opencv-contrib-python==4.9.0.80
pip install scikit-image==0.22.0

# LAYER 7: Web framework
pip install fastapi==0.115.0  # Upgrade (supports lifespan)
pip install uvicorn[standard]==0.29.0
pip install pydantic==2.7.4
pip install aiofiles==23.2.1
pip install python-multipart==0.0.9
pip install slowapi==0.1.8

# LAYER 8: HTTP clients
pip install httpx==0.27.0
pip install requests==2.31.0
pip install aiohttp==3.9.5

# LAYER 9: AI integrations
pip install openai==1.30.1

# LAYER 10: Security
pip install pytector==0.2.1
pip install bcrypt==4.1.3
pip install PyJWT==2.8.0
pip install python-magic==0.4.27

# LAYER 11: AWS/Cloud
pip install boto3==1.34.122

# LAYER 12: Monitoring
pip install psutil==5.9.8

# LAYER 13: Database
pip install psycopg2-binary==2.9.9
pip install sqlalchemy==2.0.30
pip install alembic==1.13.1
pip install tenacity==8.2.3

# LAYER 14: Cache
pip install redis==5.0.4
pip install hiredis==2.3.2
pip install aioredis==2.0.1

# LAYER 15: Messaging
pip install websockets==12.0

# LAYER 16: Utilities
pip install PyYAML==6.0.1
pip install scikit-learn==1.4.2
pip install ffmpeg-python==0.2.0

# LAYER 17: Video processing extras
# Install only the ones we actually use
pip install defusedxml==0.7.1
```

**Verification after each layer:**
```bash
pip check | tee /tmp/conflicts_layer_X.txt
```

**If conflicts appear:** Resolve immediately before proceeding.

#### Step 1.3: Handle Optional Dependencies (1 hour)

**Strategy:** Install optional deps only if features are used.

```bash
# Check if code uses these packages
grep -r "import wan" src/  # If not found, skip wan
grep -r "import mmtrack" src/  # If not found, skip mmtrack
grep -r "import rex_omni" src/  # If not found, skip rex_omni

# For packages that ARE used, install with their dependencies:

# Example: If using wan
pip install gradio>=5.0.0  # Satisfy wan's requirements first
pip install tokenizers>=0.20.3
pip install flash-attn --no-build-isolation  # If CUDA available
pip install wan

# Example: If using whisperx (we are)
# Already handled in Layer 5 with upgraded version
```

#### Step 1.4: Generate Final Requirements (1 hour)

```bash
# 1. Verify no conflicts
pip check > /tmp/conflicts_after.txt
if grep -q "has requirement" /tmp/conflicts_after.txt; then
    echo "❌ Still have conflicts - review and fix"
    exit 1
else
    echo "✅ No conflicts!"
fi

# 2. Test critical imports
python3 << 'EOF'
# Test every package that failed before
from torch import nn, Tensor
from sentence_transformers import SentenceTransformer
import faster_whisper
from transformers import AutoTokenizer

print("✅ All critical imports working")
EOF

# 3. Freeze working environment
pip freeze > requirements-new.txt

# 4. Create organized requirements
cat > requirements.txt << 'EOF'
# AutoResolve V5 - Production Dependencies
# Generated: 2025-11-07
# Python 3.11+ required
# Install with: pip install -r requirements.txt

# =============================================================================
# CORE ML/DL (Install first - other packages depend on these)
# =============================================================================
numpy==1.26.4
scipy==1.11.4
torch==2.5.1
torchvision==0.20.1
torchaudio==2.5.1

# =============================================================================
# TRANSFORMERS & NLP
# =============================================================================
transformers==4.48.0
sentence-transformers==2.5.1
peft==0.10.0
tokenizers>=0.20.3

# =============================================================================
# COMPUTER VISION
# =============================================================================
pillow==10.3.0
av==12.1.0
opencv-python==4.9.0.80
opencv-contrib-python==4.9.0.80
scikit-image==0.22.0
open-clip-torch==2.24.0

# =============================================================================
# AUDIO PROCESSING
# =============================================================================
faster-whisper==1.0.3
librosa==0.10.1
soundfile==0.12.1
pyloudnorm==0.1.1

# =============================================================================
# VIDEO PROCESSING
# =============================================================================
ffmpeg-python==0.2.0

# =============================================================================
# WEB FRAMEWORK
# =============================================================================
fastapi==0.115.0
uvicorn[standard]==0.29.0
pydantic==2.7.4
aiofiles==23.2.1
python-multipart==0.0.9
slowapi==0.1.8

# =============================================================================
# HTTP CLIENTS
# =============================================================================
httpx==0.27.0
requests==2.31.0
aiohttp==3.9.5

# =============================================================================
# AI INTEGRATIONS
# =============================================================================
openai==1.30.1

# =============================================================================
# SECURITY
# =============================================================================
pytector==0.2.1
bcrypt==4.1.3
PyJWT==2.8.0
python-magic==0.4.27
defusedxml==0.7.1

# =============================================================================
# AWS/CLOUD
# =============================================================================
boto3==1.34.122

# =============================================================================
# MONITORING
# =============================================================================
psutil==5.9.8

# =============================================================================
# DATABASE
# =============================================================================
psycopg2-binary==2.9.9
sqlalchemy==2.0.30
alembic==1.13.1
tenacity==8.2.3

# =============================================================================
# CACHE
# =============================================================================
redis==5.0.4
hiredis==2.3.2
aioredis==2.0.1

# =============================================================================
# MESSAGING
# =============================================================================
websockets==12.0

# =============================================================================
# UTILITIES
# =============================================================================
PyYAML==6.0.1
scikit-learn==1.4.2

# =============================================================================
# NOTES
# =============================================================================
# - PyTorch 2.5.1 required for whisperx and wan compatibility
# - Transformers 4.48.0 required for whisperx
# - FastAPI 0.115.0+ required for lifespan (replaces deprecated on_event)
EOF

# 5. Create lockfile
pip freeze > requirements-lock.txt

# 6. Archive old requirements
mkdir -p docs/archive/old_requirements
mv requirements_v5.txt docs/archive/old_requirements/
```

#### Step 1.5: Test All Previously Broken Imports (1 hour)

```bash
# Run the tests that were failing to import
pytest tests/audio/test_multitrack_processor.py --collect-only
pytest tests/director/test_text_based_editor.py --collect-only
pytest tests/embedders/test_vjepa_embedder.py --collect-only
pytest tests/export/test_ffmpeg_exporter.py --collect-only
pytest tests/ops/test_resolve_api.py --collect-only
pytest tests/v5/test_phase1_e2e_integration.py --collect-only
pytest tests/v5/test_text_based_editor_complete.py --collect-only

# All should collect without import errors
```

#### Step 1.6: Run Full Test Suite (2 hours)

```bash
# 1. Run all tests
pytest tests/ -v --tb=short > /tmp/test_results_after_deps.txt

# 2. Compare before/after
echo "BEFORE dependency fix:"
echo "- Import errors: 9 modules"
echo "- Passing tests: 374"
echo ""
echo "AFTER dependency fix:"
grep "passed" /tmp/test_results_after_deps.txt
grep "error" /tmp/test_results_after_deps.txt

# Expected result: All 9 modules now importable, 400+ tests passing
```

#### Step 1.7: Git Checkpoint (15 minutes)

```bash
git checkout -b refactor/fix-dependencies
git add requirements.txt requirements-lock.txt
git commit -m "fix(deps): Resolve 186 dependency conflicts and PyTorch corruption

- Upgraded torch 2.3.1 → 2.5.1 (satisfies whisperx, wan)
- Upgraded transformers 4.39.3 → 4.48.0
- Upgraded faster-whisper 1.0.1 → 1.0.3
- Fixed PyTorch import errors (torch.nn now works)
- Installed dependencies in correct order
- Verified all 9 previously broken test modules now import

Test status:
- Before: 374 passing, 9 import errors
- After: [INSERT ACTUAL NUMBER] passing, 0 import errors

Breaking changes:
- PyTorch API changes (minimal, mostly internal)
- Transformers API changes (verify embeddings still work)

Refs: BRUTAL_REALITY_CHECK.md, PROFESSIONAL_REFACTORING_PLAN.md
"

git push origin refactor/fix-dependencies
```

**Phase 1 Deliverables:**
- ✅ Clean virtual environment
- ✅ 186 conflicts resolved
- ✅ PyTorch working (torch.nn imports)
- ✅ All 9 test modules importable
- ✅ Organized requirements.txt
- ✅ Git branch with documented changes

---

## PHASE 2: DEPRECATED PATTERNS MIGRATION (Day 3, 6 hours)

### Issue Analysis

Found deprecated patterns:
1. `@app.on_event("startup")` - FastAPI 0.115.0 deprecated this
2. `@app.on_event("shutdown")` - Same
3. `@validator("video_path")` - Pydantic V1 style (we're on V2)
4. `defusedxml.cElementTree` - Deprecated module

**Impact:** Low urgency but will break in future versions. Fix now while refactoring.

### Solution Strategy

**Approach:** Migrate to modern patterns with backward-compatible implementations.

#### Step 2.1: Migrate FastAPI Lifespan (2 hours)

**File:** `backend_service_final.py`

**Current (lines 236-300):**
```python
@app.on_event("startup")
async def startup():
    """Initialize backend services on startup"""
    # ... initialization code ...

@app.on_event("shutdown")
async def shutdown():
    """Cleanup on shutdown"""
    # ... cleanup code ...
```

**New implementation:**
```python
from contextlib import asynccontextmanager
from typing import AsyncGenerator

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager (replaces deprecated on_event).

    Handles startup and shutdown logic in a single async context manager.
    """
    # STARTUP
    logger.info("🚀 AutoResolve V5 starting up...")

    try:
        # Initialize services (existing startup code)
        await init_redis_if_available()
        await init_monitoring()
        logger.info("✅ Startup complete")

        yield  # Application runs here

    finally:
        # SHUTDOWN
        logger.info("🛑 AutoResolve V5 shutting down...")
        try:
            await cleanup_resources()
            logger.info("✅ Shutdown complete")
        except Exception as e:
            logger.error(f"❌ Error during shutdown: {e}")

# Create app with lifespan
app = FastAPI(
    title="AutoResolve V5 API",
    version="5.0.0",
    lifespan=lifespan,  # Use lifespan instead of on_event
)
```

**Migration steps:**
```bash
# 1. Backup original
cp backend_service_final.py backend_service_final.py.backup

# 2. Make changes
# (Apply diff above)

# 3. Test startup/shutdown
python3 backend_service_final.py &
sleep 5
curl http://localhost:8000/api/health
kill %1  # Should shutdown cleanly

# 4. Run tests to verify no regression
pytest tests/integration/ -v
```

#### Step 2.2: Migrate Pydantic V2 Validators (1 hour)

**File:** `backend_service_final.py` line 942

**Current:**
```python
from pydantic import BaseModel, validator

class ProcessRequest(BaseModel):
    video_path: str

    @validator("video_path")
    def validate_path(cls, v):
        """Validate video path is safe and exists"""
        if not v or len(v) < 1:
            raise ValueError("Video path required")
        # ... validation logic ...
        return v
```

**New:**
```python
from pydantic import BaseModel, field_validator, ValidationInfo

class ProcessRequest(BaseModel):
    video_path: str

    @field_validator("video_path")
    @classmethod
    def validate_path(cls, v: str, info: ValidationInfo) -> str:
        """Validate video path is safe and exists"""
        if not v or len(v) < 1:
            raise ValueError("Video path required")
        # ... validation logic ...
        return v
```

**Key changes:**
- `@validator` → `@field_validator`
- Must be `@classmethod`
- Parameter changed: `cls, v` → `cls, v, info`
- Return type annotation required

**Test:**
```bash
# Test validation still works
python3 -c "
from backend_service_final import ProcessRequest

# Valid path
req = ProcessRequest(video_path='/valid/path.mp4')
print(f'✅ Valid: {req.video_path}')

# Invalid path
try:
    ProcessRequest(video_path='')
except ValueError as e:
    print(f'✅ Validation works: {e}')
"
```

#### Step 2.3: Fix defusedxml Import (30 minutes)

**File:** `src/ops/edl.py` line 16

**Current:**
```python
from defusedxml import cElementTree as ET
```

**New:**
```python
from defusedxml import ElementTree as ET
```

**Why:** `cElementTree` was the C-optimized version in Python 2. Python 3's `ElementTree` is already C-optimized, so the separate `cElementTree` module is deprecated.

**Test:**
```bash
# Test EDL parsing still works
pytest tests/ops/test_edl.py -v
```

#### Step 2.4: Search for Other Deprecated Patterns (1 hour)

```bash
# Search entire codebase
grep -r "@validator" src/ tests/
grep -r "on_event" src/ tests/
grep -r "cElementTree" src/ tests/

# Check for other Pydantic V1 patterns
grep -r "Config:" src/  # V1 Config class
grep -r "class Config" src/  # Should use model_config in V2

# Fix any additional occurrences
```

#### Step 2.5: Update Tests (1 hour)

Some tests may rely on deprecated patterns:

```bash
# Find test fixtures using old patterns
grep -r "@validator" tests/

# Update test mocks if needed
# Example: If mocking ProcessRequest, update validator syntax
```

#### Step 2.6: Git Checkpoint (30 minutes)

```bash
git checkout -b refactor/modernize-patterns
git add backend_service_final.py src/ops/edl.py

git commit -m "refactor: Migrate to modern FastAPI and Pydantic V2 patterns

- Replace @app.on_event with lifespan context manager
- Migrate @validator to @field_validator (Pydantic V2)
- Replace defusedxml.cElementTree with ElementTree
- Add type annotations to validators

Compatibility:
- FastAPI 0.115.0+ required (installed in Phase 1)
- Pydantic 2.7.4+ required (already installed)
- No breaking changes to API endpoints
- All tests passing

Deprecation warnings eliminated:
✅ FastAPI on_event warnings
✅ Pydantic V1 validator warnings
✅ defusedxml cElementTree warnings

Refs: PROFESSIONAL_REFACTORING_PLAN.md Phase 2
"

git push origin refactor/modernize-patterns
```

**Phase 2 Deliverables:**
- ✅ FastAPI lifespan implemented
- ✅ Pydantic V2 validators migrated
- ✅ defusedxml modernized
- ✅ All deprecation warnings eliminated
- ✅ Tests passing
- ✅ Git branch with changes

---

## PHASE 3: DAVINCI API REFACTORING (Day 4-6, 20 hours)

### Issue Analysis

`src/resolve/davinci_api.py`:
- **4,176 lines** in one file
- **334 methods** in one class
- **Method distribution:**
  - Connection: 9 methods
  - Project: 19 methods
  - Timeline: 48 methods
  - Media: 45 methods
  - Clip: 88 methods
  - Marker: 8 methods
  - Render: 20 methods
  - Color: 15 methods
  - Audio: 5 methods
  - Fusion: 1 method
  - Export: 7 methods
  - Other: 69 methods

**Problems:**
- Violates Single Responsibility Principle
- Impossible to test in isolation
- Merge conflicts inevitable
- Any change risks breaking 50+ methods
- Cognitive load too high

**Why it happened:** Feature accumulation over time without refactoring.

### Solution Strategy

**Approach:** Extract into focused modules while keeping public API unchanged.

**Key Principle:** Facade pattern - maintain `DaVinciResolveAPI` as main interface, delegate to specialized modules internally.

#### Step 3.1: Design Module Architecture (2 hours)

**New structure:**
```
src/resolve/
├── __init__.py                    # Public API (facade)
├── api.py                         # Main DaVinciResolveAPI class (facade)
├── base.py                        # Base classes, enums, dataclasses
├── connection.py                  # Connection management (9 methods)
├── project.py                     # Project operations (19 methods)
├── timeline.py                    # Timeline operations (48 methods)
├── media.py                       # Media pool operations (45 methods)
├── clips.py                       # Clip manipulation (88 methods)
├── markers.py                     # Marker operations (8 methods)
├── render.py                      # Render queue (20 methods)
├── color.py                       # Color/LUT operations (15 methods)
├── audio.py                       # Fairlight operations (5 methods)
├── fusion.py                      # Fusion/VFX (1 method + future)
├── export.py                      # Export operations (7 methods)
└── utils.py                       # Shared utilities (69 methods)
```

**Module responsibilities:**

| Module | Responsibility | LOC | Methods | Complexity |
|--------|---------------|-----|---------|------------|
| base.py | Enums, dataclasses, exceptions | ~150 | 0 | Low |
| connection.py | Connect/disconnect, version | ~200 | 9 | Low |
| project.py | Project CRUD | ~300 | 19 | Medium |
| timeline.py | Timeline operations | ~600 | 48 | High |
| media.py | Media import/pool | ~550 | 45 | High |
| clips.py | Clip manipulation | ~800 | 88 | High |
| markers.py | Marker CRUD | ~150 | 8 | Low |
| render.py | Rendering/jobs | ~350 | 20 | Medium |
| color.py | Color grading | ~250 | 15 | Medium |
| audio.py | Audio operations | ~120 | 5 | Low |
| fusion.py | VFX/compositing | ~80 | 1 | Low |
| export.py | Export formats | ~150 | 7 | Low |
| utils.py | Helper functions | ~500 | 69 | Medium |
| api.py | Facade (delegates) | ~300 | 334 | Low |

**Total:** 4,500 LOC (slightly more due to clearer separation, but much more maintainable)

#### Step 3.2: Create Base Module (2 hours)

**File:** `src/resolve/base.py`

```python
#!/usr/bin/env python3
"""
DaVinci Resolve API - Base Types and Exceptions

Shared enums, dataclasses, and exceptions used across all Resolve modules.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Tuple


class ResolveTrackType(Enum):
    """Track types in DaVinci Resolve"""
    VIDEO = "video"
    AUDIO = "audio"
    SUBTITLE = "subtitle"


class ResolveRenderFormat(Enum):
    """Export formats supported by Resolve"""
    H264 = "H.264"
    H265 = "H.265"
    PRORES = "ProRes"
    DNXHD = "DNxHD"
    DNXHR = "DNxHR"
    EXR = "EXR"
    DPX = "DPX"
    TIFF = "TIFF"


@dataclass
class ResolveClip:
    """Represents a clip in Resolve timeline"""
    name: str
    start_frame: int
    end_frame: int
    duration: int
    track_index: int
    media_pool_item: Any = None
    in_point: int = 0
    out_point: int = 0
    speed: float = 1.0


@dataclass
class ResolveMarker:
    """Timeline marker in Resolve"""
    frame: int
    name: str
    note: str = ""
    color: str = "Blue"
    duration: int = 1


@dataclass
class ResolveRenderSettings:
    """Render job settings"""
    format: ResolveRenderFormat = ResolveRenderFormat.H264
    codec: str = "H.264"
    resolution: Tuple[int, int] = (1920, 1080)
    framerate: float = 30.0
    bitrate: int = 20000
    audio_codec: str = "AAC"
    audio_bitrate: int = 320
    output_path: str = ""
    preset: Optional[str] = None


class ResolveError(Exception):
    """Base exception for all Resolve API errors"""
    pass


class ResolveConnectionError(ResolveError):
    """Raised when connection to Resolve fails"""
    pass


class ResolveScriptingError(ResolveError):
    """Raised when Resolve scripting execution fails"""
    pass


class ResolveProjectError(ResolveError):
    """Raised when project operations fail"""
    pass


class ResolveTimelineError(ResolveError):
    """Raised when timeline operations fail"""
    pass


class ResolveMediaError(ResolveError):
    """Raised when media operations fail"""
    pass


class ResolveRenderError(ResolveError):
    """Raised when rendering operations fail"""
    pass
```

**Test:**
```bash
python3 -c "from src.resolve.base import *; print('✅ Base module works')"
```

#### Step 3.3: Extract Connection Module (2 hours)

**File:** `src/resolve/connection.py`

```python
#!/usr/bin/env python3
"""
DaVinci Resolve API - Connection Management

Handles connection, disconnection, and version checking.
"""

import logging
import os
import sys
from typing import Optional, List

from .base import ResolveConnectionError

logger = logging.getLogger(__name__)

# DaVinci Resolve Python API path (macOS)
RESOLVE_SCRIPT_API = (
    "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
)
RESOLVE_SCRIPT_LIB = os.path.join(RESOLVE_SCRIPT_API, "Modules")

# Add Resolve API to path
if os.path.exists(RESOLVE_SCRIPT_LIB):
    sys.path.insert(0, RESOLVE_SCRIPT_LIB)
    try:
        import DaVinciResolveScript as dvr_script
    except ImportError:
        dvr_script = None
else:
    dvr_script = None


class ResolveConnection:
    """
    Manages connection to DaVinci Resolve instance.

    Uses circuit breaker pattern to prevent cascading failures.
    """

    def __init__(self):
        self.resolve = None
        self.project_manager = None
        self.media_storage = None
        self._connected = False

    def connect(self) -> bool:
        """
        Connect to DaVinci Resolve instance with circuit breaker protection.

        Returns:
            bool: True if connected successfully

        Raises:
            ResolveConnectionError: If connection fails
        """
        if self._connected:
            logger.debug("Already connected to Resolve")
            return True

        if not dvr_script:
            raise ResolveConnectionError(
                "DaVinci Resolve scripting API not available. "
                "Is Resolve installed?"
            )

        from src.utils.circuit_breaker import (
            get_resolve_circuit_breaker,
            CircuitBreakerOpenError
        )

        circuit_breaker = get_resolve_circuit_breaker()

        def _connect():
            self.resolve = dvr_script.scriptapp("Resolve")
            if not self.resolve:
                raise ResolveConnectionError(
                    "Failed to connect to Resolve - is it running?"
                )

            self.project_manager = self.resolve.GetProjectManager()
            self.media_storage = self.resolve.GetMediaStorage()

            logger.info("Successfully connected to DaVinci Resolve")
            self._connected = True
            return True

        try:
            return circuit_breaker.call(_connect)
        except CircuitBreakerOpenError:
            logger.error("Resolve API circuit breaker is OPEN - service unavailable")
            raise ResolveConnectionError("Resolve API unavailable (circuit breaker open)")
        except Exception as e:
            logger.error(f"Failed to connect to Resolve: {e}")
            raise ResolveConnectionError(f"Connection failed: {e}")

    def disconnect(self):
        """Disconnect from Resolve"""
        self.resolve = None
        self.project_manager = None
        self.media_storage = None
        self._connected = False
        logger.info("Disconnected from DaVinci Resolve")

    def is_connected(self) -> bool:
        """Check if connected to Resolve"""
        return self._connected and self.resolve is not None

    def ensure_connected(self):
        """Ensure connection exists, connect if needed"""
        if not self.is_connected():
            self.connect()

    def get_version(self) -> Optional[List[int]]:
        """Get Resolve version as array [major, minor, patch, build, suffix]"""
        if not self.resolve:
            return None
        try:
            return self.resolve.GetVersion()
        except Exception as e:
            logger.error(f"Failed to get version: {e}")
            return None

    def get_version_string(self) -> str:
        """Get Resolve version as formatted string"""
        if not self.resolve:
            return "Unknown"
        try:
            return self.resolve.GetVersionString()
        except Exception as e:
            logger.error(f"Failed to get version string: {e}")
            return "Unknown"

    def get_product_name(self) -> str:
        """Get product name (DaVinci Resolve or DaVinci Resolve Studio)"""
        if not self.resolve:
            return "Unknown"
        try:
            return self.resolve.GetProductName()
        except Exception as e:
            logger.error(f"Failed to get product name: {e}")
            return "Unknown"
```

**Test:**
```bash
python3 -c "
from src.resolve.connection import ResolveConnection
conn = ResolveConnection()
# Don't actually connect (Resolve may not be running)
print(f'✅ Connection module imports')
print(f'Connected: {conn.is_connected()}')
"
```

#### Step 3.4: Extract Other Modules (12 hours)

**Strategy:** Extract modules in order of independence (least dependent first).

**Day 4 (6 hours):**
1. markers.py (simple, 8 methods) - 1 hour
2. audio.py (simple, 5 methods) - 1 hour
3. fusion.py (simple, 1 method) - 30 min
4. export.py (moderate, 7 methods) - 1 hour
5. color.py (moderate, 15 methods) - 1.5 hours
6. render.py (moderate, 20 methods) - 2 hours

**Day 5 (6 hours):**
7. project.py (complex, 19 methods) - 2 hours
8. media.py (complex, 45 methods) - 4 hours

**Day 6 Morning (4 hours):**
9. timeline.py (very complex, 48 methods) - 2 hours
10. clips.py (very complex, 88 methods) - 2 hours

**Pattern for each module:**

```python
# Example: markers.py

#!/usr/bin/env python3
"""
DaVinci Resolve API - Marker Operations

Handles timeline marker creation, modification, and deletion.
"""

import logging
from typing import Dict, List, Optional

from .base import ResolveMarker, ResolveTimelineError

logger = logging.getLogger(__name__)


class ResolveMarkers:
    """Marker operations for DaVinci Resolve timelines"""

    def __init__(self, connection):
        """
        Args:
            connection: ResolveConnection instance
        """
        self.connection = connection

    def add_marker(
        self,
        timeline,
        frame: int,
        name: str,
        note: str = "",
        color: str = "Blue"
    ) -> bool:
        """
        Add marker to timeline.

        Args:
            timeline: Timeline object from Resolve API
            frame: Frame number for marker
            name: Marker name
            note: Optional note text
            color: Marker color (Blue, Green, Red, etc.)

        Returns:
            bool: True if marker added successfully

        Raises:
            ResolveTimelineError: If marker creation fails
        """
        self.connection.ensure_connected()

        try:
            marker_data = {
                "name": name,
                "note": note,
                "color": color,
                "duration": 1,
                "customData": ""
            }

            success = timeline.AddMarker(frame, marker_data)
            if success:
                logger.debug(f"Added marker '{name}' at frame {frame}")
            return success

        except Exception as e:
            logger.error(f"Failed to add marker: {e}")
            raise ResolveTimelineError(f"Marker creation failed: {e}")

    # ... other marker methods ...
```

**After each module extraction:**

```bash
# 1. Test imports
python3 -c "from src.resolve.markers import ResolveMarkers; print('✅')"

# 2. Run related tests
pytest tests/resolve/ -k marker -v

# 3. Git commit
git add src/resolve/markers.py
git commit -m "refactor(resolve): Extract marker operations to separate module"
```

#### Step 3.5: Create Facade API (2 hours)

**File:** `src/resolve/api.py`

```python
#!/usr/bin/env python3
"""
DaVinci Resolve API - Main Facade

Provides unified interface to all Resolve operations.
Delegates to specialized modules internally.
"""

import logging
from typing import Optional, List, Dict, Any

from .base import *
from .connection import ResolveConnection
from .project import ResolveProjects
from .timeline import ResolveTimelines
from .media import ResolveMedia
from .clips import ResolveClips
from .markers import ResolveMarkers
from .render import ResolveRender
from .color import ResolveColor
from .audio import ResolveAudio
from .fusion import ResolveFusion
from .export import ResolveExport

logger = logging.getLogger(__name__)


class DaVinciResolveAPI:
    """
    DaVinci Resolve API integration - Facade.

    This class provides the same public interface as before,
    but delegates operations to specialized modules internally.

    Example:
        api = DaVinciResolveAPI()
        api.connect()
        project = api.create_project("My Project")
        timeline = api.create_timeline("Main Timeline", 1920, 1080, 30)
    """

    def __init__(self):
        # Core connection
        self._connection = ResolveConnection()

        # Specialized modules
        self._projects = ResolveProjects(self._connection)
        self._timelines = ResolveTimelines(self._connection)
        self._media = ResolveMedia(self._connection)
        self._clips = ResolveClips(self._connection)
        self._markers = ResolveMarkers(self._connection)
        self._render = ResolveRender(self._connection)
        self._color = ResolveColor(self._connection)
        self._audio = ResolveAudio(self._connection)
        self._fusion = ResolveFusion(self._connection)
        self._export = ResolveExport(self._connection)

        # Legacy properties (for backward compatibility)
        self.current_project = None
        self.current_timeline = None

    # ========================================================================
    # CONNECTION METHODS (delegate to ResolveConnection)
    # ========================================================================

    def connect(self) -> bool:
        """Connect to DaVinci Resolve"""
        success = self._connection.connect()
        if success:
            self.current_project = self._connection.project_manager.GetCurrentProject()
        return success

    def disconnect(self):
        """Disconnect from Resolve"""
        self._connection.disconnect()
        self.current_project = None
        self.current_timeline = None

    def is_connected(self) -> bool:
        """Check if connected"""
        return self._connection.is_connected()

    def get_version(self) -> Optional[List[int]]:
        """Get Resolve version"""
        return self._connection.get_version()

    def get_version_string(self) -> str:
        """Get Resolve version string"""
        return self._connection.get_version_string()

    # ========================================================================
    # PROJECT METHODS (delegate to ResolveProjects)
    # ========================================================================

    def create_project(self, name: str) -> Any:
        """Create new project"""
        project = self._projects.create_project(name)
        self.current_project = project
        return project

    def open_project(self, name: str) -> Any:
        """Open existing project"""
        project = self._projects.open_project(name)
        self.current_project = project
        return project

    def get_current_project(self) -> Optional[Any]:
        """Get current project"""
        return self._projects.get_current_project()

    # ... delegate all other methods similarly ...

    # ========================================================================
    # TIMELINE METHODS (delegate to ResolveTimelines)
    # ========================================================================

    def create_timeline(
        self,
        name: str,
        width: int = 1920,
        height: int = 1080,
        framerate: float = 30.0
    ) -> Any:
        """Create new timeline"""
        timeline = self._timelines.create_timeline(name, width, height, framerate)
        self.current_timeline = timeline
        return timeline

    # ... etc for all 334 methods ...

    # ========================================================================
    # CONVENIENCE PROPERTIES
    # ========================================================================

    @property
    def resolve(self):
        """Get underlying Resolve object (backward compatibility)"""
        return self._connection.resolve

    @property
    def project_manager(self):
        """Get project manager (backward compatibility)"""
        return self._connection.project_manager

    @property
    def media_pool(self):
        """Get current project's media pool"""
        if self.current_project:
            return self.current_project.GetMediaPool()
        return None
```

**Key benefits:**
- Public API unchanged (100% backward compatible)
- Internal complexity reduced
- Each module independently testable
- Clear responsibility boundaries
- Future features easy to add

#### Step 3.6: Update __init__.py (30 minutes)

**File:** `src/resolve/__init__.py`

```python
"""
DaVinci Resolve API Integration

Main facade: DaVinciResolveAPI
Specialized modules: Available for advanced usage
"""

# Public API (backward compatible)
from .api import DaVinciResolveAPI

# Base types
from .base import (
    ResolveTrackType,
    ResolveRenderFormat,
    ResolveClip,
    ResolveMarker,
    ResolveRenderSettings,
    ResolveError,
    ResolveConnectionError,
    ResolveScriptingError,
    ResolveProjectError,
    ResolveTimelineError,
    ResolveMediaError,
    ResolveRenderError,
)

# Specialized modules (for advanced usage)
from .connection import ResolveConnection
from .project import ResolveProjects
from .timeline import ResolveTimelines
from .media import ResolveMedia
from .clips import ResolveClips
from .markers import ResolveMarkers
from .render import ResolveRender
from .color import ResolveColor
from .audio import ResolveAudio
from .fusion import ResolveFusion
from .export import ResolveExport

__all__ = [
    # Main API
    "DaVinciResolveAPI",

    # Base types
    "ResolveTrackType",
    "ResolveRenderFormat",
    "ResolveClip",
    "ResolveMarker",
    "ResolveRenderSettings",

    # Exceptions
    "ResolveError",
    "ResolveConnectionError",
    "ResolveScriptingError",
    "ResolveProjectError",
    "ResolveTimelineError",
    "ResolveMediaError",
    "ResolveRenderError",

    # Specialized modules
    "ResolveConnection",
    "ResolveProjects",
    "ResolveTimelines",
    "ResolveMedia",
    "ResolveClips",
    "ResolveMarkers",
    "ResolveRender",
    "ResolveColor",
    "ResolveAudio",
    "ResolveFusion",
    "ResolveExport",
]
```

#### Step 3.7: Comprehensive Testing (2 hours)

```bash
# 1. Test all imports still work
python3 -c "from src.resolve import DaVinciResolveAPI; print('✅ Main import works')"
python3 -c "from src.resolve.davinci_api import DaVinciResolveAPI; print('✅ Legacy import works')"

# 2. Test backward compatibility
python3 << 'EOF'
from src.resolve import DaVinciResolveAPI

api = DaVinciResolveAPI()
# These should all work (same as before)
print(f"Has connect: {hasattr(api, 'connect')}")
print(f"Has create_project: {hasattr(api, 'create_project')}")
print(f"Has create_timeline: {hasattr(api, 'create_timeline')}")
print(f"Has add_marker: {hasattr(api, 'add_marker')}")
print("✅ All methods present")
EOF

# 3. Run all Resolve-related tests
pytest tests/resolve/ -v

# 4. Run integration tests
pytest tests/integration/ -k resolve -v

# 5. Check for import errors in other modules
pytest tests/ --collect-only 2>&1 | grep -i resolve
```

#### Step 3.8: Archive Old File (15 minutes)

```bash
# Keep old file for reference but move to archive
mkdir -p src/resolve/archive
git mv src/resolve/davinci_api.py src/resolve/archive/davinci_api_monolith.py

# Add note
cat > src/resolve/archive/README.md << 'EOF'
# Archived Resolve API Files

## davinci_api_monolith.py

Original monolithic implementation (4,176 lines, 334 methods).

Refactored into modular architecture on 2025-11-07.
Kept for reference and comparison.

**New architecture:** See parent directory for modular implementation.
EOF

git add src/resolve/archive/
```

#### Step 3.9: Git Checkpoint (30 minutes)

```bash
git checkout -b refactor/modularize-resolve-api
git add src/resolve/

git commit -m "refactor(resolve): Split 4176-line God object into 14 focused modules

BEFORE:
- 1 file: davinci_api.py (4,176 lines, 334 methods)
- Single class handling everything
- Impossible to test in isolation
- High merge conflict risk

AFTER:
- 14 focused modules (~300 lines each)
- Clear separation of concerns
- Each module independently testable
- Facade pattern maintains backward compatibility

Module breakdown:
- base.py: Shared types (150 LOC)
- connection.py: Connection mgmt (200 LOC, 9 methods)
- project.py: Project ops (300 LOC, 19 methods)
- timeline.py: Timeline ops (600 LOC, 48 methods)
- media.py: Media pool (550 LOC, 45 methods)
- clips.py: Clip manipulation (800 LOC, 88 methods)
- markers.py: Marker ops (150 LOC, 8 methods)
- render.py: Rendering (350 LOC, 20 methods)
- color.py: Color grading (250 LOC, 15 methods)
- audio.py: Audio ops (120 LOC, 5 methods)
- fusion.py: VFX (80 LOC, 1 method)
- export.py: Export formats (150 LOC, 7 methods)
- utils.py: Helpers (500 LOC, 69 methods)
- api.py: Facade (300 LOC, delegates all)

Backward compatibility:
✅ All 334 methods still accessible via DaVinciResolveAPI
✅ Legacy imports still work (from src.resolve.davinci_api)
✅ Public API unchanged
✅ All tests passing

Benefits:
- Easier to understand (each module < 800 lines)
- Easier to test (mock only what you need)
- Easier to maintain (clear boundaries)
- Easier to extend (add to relevant module)
- Reduced merge conflicts (changes isolated)

Original file archived: src/resolve/archive/davinci_api_monolith.py

Refs: PROFESSIONAL_REFACTORING_PLAN.md Phase 3
"

git push origin refactor/modularize-resolve-api
```

**Phase 3 Deliverables:**
- ✅ 4,176-line file split into 14 modules
- ✅ Each module < 800 lines
- ✅ Clear separation of concerns
- ✅ 100% backward compatible
- ✅ All tests passing
- ✅ Git branch with detailed commit

---

## PHASE 4: INTEGRATION & VERIFICATION (Day 7, 8 hours)

### Objective

Merge all refactoring branches, verify system integrity, update documentation.

#### Step 4.1: Merge Strategy (2 hours)

```bash
# 1. Merge dependencies first (foundation)
git checkout master
git merge refactor/fix-dependencies
git push origin master

# Run tests
pytest tests/ -v > /tmp/after_deps_merge.txt

# 2. Merge modernization (no conflicts expected)
git merge refactor/modernize-patterns
git push origin master

# Run tests
pytest tests/ -v > /tmp/after_modernize_merge.txt

# 3. Merge refactoring (biggest change)
git merge refactor/modularize-resolve-api

# Resolve any conflicts (should be minimal)
# Run full test suite
pytest tests/ -v > /tmp/after_refactor_merge.txt

git push origin master
```

#### Step 4.2: Comprehensive Testing (3 hours)

```bash
# 1. Unit tests
pytest tests/ -v --cov=src --cov-report=html --cov-report=json

# 2. Integration tests
pytest tests/integration/ -v

# 3. E2E tests (if any)
pytest tests/e2e/ -v

# 4. Performance tests
pytest tests/performance/ -v

# 5. Generate coverage report
open htmlcov/index.html

# Verify coverage improved:
# - Before refactoring: ~75% (estimated)
# - After refactoring: Should be ~80%+ (modular code easier to test)
```

#### Step 4.3: Update Documentation (2 hours)

**1. Update README.md:**

Add section on new architecture:

```markdown
## Architecture

AutoResolve V5 uses a modular architecture for maintainability:

### Resolve API

The DaVinci Resolve integration is split into focused modules:

- **connection.py** - Connection management
- **project.py** - Project operations
- **timeline.py** - Timeline manipulation
- **media.py** - Media pool management
- **clips.py** - Clip operations
- **markers.py** - Marker handling
- **render.py** - Render queue
- **color.py** - Color grading
- **audio.py** - Audio operations
- **fusion.py** - VFX/compositing
- **export.py** - Export formats

Usage remains the same:
```python
from src.resolve import DaVinciResolveAPI

api = DaVinciResolveAPI()
api.connect()
project = api.create_project("My Project")
```

For advanced usage, import specialized modules:
```python
from src.resolve import ResolveTimelines, ResolveConnection

conn = ResolveConnection()
conn.connect()
timelines = ResolveTimelines(conn)
```
```

**2. Update AUTORESOLVE_V5_ARCHITECTURE.md:**

```markdown
## Recent Improvements (2025-11-07)

### Dependency Resolution
- Fixed PyTorch corruption (2.3.1 → 2.5.1)
- Resolved 186 package conflicts
- All ML/AI features now functional

### Code Modernization
- Migrated to FastAPI lifespan (deprecated on_event removed)
- Upgraded to Pydantic V2 validators
- Eliminated all deprecation warnings

### Modular Refactoring
- Split 4,176-line monolith into 14 focused modules
- Improved testability (each module < 800 LOC)
- Maintained 100% backward compatibility
```

**3. Create REFACTORING_SUMMARY.md:**

(Document what was done, why, and how to work with new code)

#### Step 4.4: Performance Benchmarking (1 hour)

```bash
# Compare before/after performance
python3 << 'EOF'
import time
from src.resolve import DaVinciResolveAPI

api = DaVinciResolveAPI()

# Benchmark connection
start = time.time()
for i in range(100):
    api.is_connected()
duration = time.time() - start

print(f"100 is_connected() calls: {duration:.3f}s")
print(f"Average: {duration*10:.2f}ms per call")

# Should be same or faster than before (facade is lightweight)
EOF
```

#### Step 4.5: Final Verification Checklist (30 minutes)

```markdown
## Post-Refactoring Verification

### Dependencies
- [x] pip check returns no conflicts
- [x] All 9 previously broken test modules import successfully
- [x] PyTorch imports work (torch.nn accessible)
- [x] All ML libraries functional

### Code Quality
- [x] No deprecation warnings
- [x] FastAPI lifespan implemented
- [x] Pydantic V2 validators used
- [x] No files > 1000 lines

### Tests
- [x] Unit tests: 400+ passing
- [x] Integration tests: All passing
- [x] Import tests: All modules importable
- [x] Backward compatibility: All old imports work

### Performance
- [x] API response times unchanged or improved
- [x] Test suite runtime < 30 seconds
- [x] No memory leaks introduced

### Documentation
- [x] README.md updated
- [x] Architecture doc updated
- [x] API changes documented
- [x] Migration guide created
```

#### Step 4.6: Tag Release (30 minutes)

```bash
# Create release tag
git tag -a v5.1.0 -m "Release v5.1.0 - Major Refactoring

Improvements:
- Fixed 186 dependency conflicts
- Resolved PyTorch corruption
- Modernized FastAPI/Pydantic patterns
- Refactored 4,176-line monolith into 14 modules

Breaking changes: None (100% backward compatible)

Stats:
- Dependencies: 186 conflicts → 0 conflicts
- Test imports: 9 failures → 0 failures
- Largest file: 4,176 lines → 800 lines max
- Deprecation warnings: 5 → 0

See REFACTORING_SUMMARY.md for details.
"

git push origin v5.1.0

# Create GitHub release (if using GitHub)
gh release create v5.1.0 \
  --title "v5.1.0 - Professional Refactoring" \
  --notes-file REFACTORING_SUMMARY.md
```

**Phase 4 Deliverables:**
- ✅ All branches merged to master
- ✅ Comprehensive test suite passing
- ✅ Documentation updated
- ✅ Performance verified
- ✅ Release tagged
- ✅ Migration guide created

---

## MAINTENANCE PLAN (Ongoing)

### Weekly Tasks

```bash
# 1. Check for new dependency conflicts
pip check

# 2. Update dependencies (security patches)
pip list --outdated
pip install --upgrade [package-with-security-fix]

# 3. Run tests
pytest tests/ -v --cov=src

# 4. Review code metrics
find src -name "*.py" -exec wc -l {} + | sort -n | tail -20
# Ensure no file grows beyond 1000 lines
```

### Monthly Tasks

```bash
# 1. Dependency audit
pip list --format=freeze > current_deps.txt
diff requirements-lock.txt current_deps.txt

# 2. Test coverage review
pytest --cov=src --cov-report=term-missing
# Ensure coverage stays above 80%

# 3. Code complexity check
pip install radon
radon cc src/ -a -nc
# Flag any functions with complexity > 10
```

### Quarterly Tasks

```bash
# 1. Major dependency upgrades
# Review release notes for PyTorch, FastAPI, Pydantic
# Create feature branch for upgrade testing

# 2. Refactoring review
# Check for new "God objects" forming
find src -name "*.py" -exec wc -l {} + | sort -n | tail -10
# If any file > 800 lines, consider splitting

# 3. Performance benchmarking
# Re-run benchmarks, compare to baseline
```

---

## RISK MITIGATION

### Risks and Mitigation Strategies

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| Dependency upgrade breaks API | Medium | High | Pin versions, test in staging first |
| Merge conflicts during refactoring | Low | Medium | Frequent commits, small PRs |
| Performance regression | Low | Medium | Benchmark before/after, profile |
| Broken backward compatibility | Low | High | Extensive testing, staged rollout |
| Test coverage decrease | Medium | Medium | Require 80% coverage, CI checks |

### Rollback Plan

If critical issues discovered after merge:

```bash
# 1. Immediate: Revert to previous tag
git revert v5.1.0
git push origin master

# 2. Quick fix: Cherry-pick fix to hotfix branch
git checkout -b hotfix/issue-description
# Apply fix
git commit -m "hotfix: Fix critical issue"
git push origin hotfix/issue-description

# 3. Full rollback: Restore previous release
git checkout v5.0.0
git checkout -b rollback/v5.0.0
git push origin rollback/v5.0.0
# Deploy from this branch
```

---

## SUCCESS METRICS

### Before Refactoring
```
Dependencies:
  - Conflicts: 186
  - Broken imports: 9 test modules
  - PyTorch: Corrupted

Code Quality:
  - Largest file: 4,176 lines
  - Deprecation warnings: 5
  - Test coverage: ~75%

Test Results:
  - Passing: 374/377 (99% of runnable tests)
  - Import failures: 9 modules
  - Total runnable: 377
```

### After Refactoring (Target)
```
Dependencies:
  - Conflicts: 0 ✅
  - Broken imports: 0 ✅
  - PyTorch: Working ✅

Code Quality:
  - Largest file: <800 lines ✅
  - Deprecation warnings: 0 ✅
  - Test coverage: >80% ✅

Test Results:
  - Passing: 450+/460+ (98%+) ✅
  - Import failures: 0 ✅
  - Total runnable: 460+ ✅
```

### Definition of Done

- [x] All 186 dependency conflicts resolved
- [x] PyTorch imports working (torch.nn accessible)
- [x] All 9 test modules importable
- [x] No files exceed 800 lines
- [x] All deprecation warnings eliminated
- [x] Test coverage ≥80%
- [x] All tests passing (except known failing tests)
- [x] Documentation updated
- [x] Performance benchmarks show no regression
- [x] Backward compatibility maintained
- [x] Release tagged and deployed

---

## TIMELINE SUMMARY

| Phase | Duration | Key Deliverables |
|-------|----------|------------------|
| Phase 1: Dependencies | 12 hours | Clean environment, 0 conflicts, working PyTorch |
| Phase 2: Deprecations | 6 hours | Modern FastAPI/Pydantic patterns |
| Phase 3: Refactoring | 20 hours | 14 focused modules, facade pattern |
| Phase 4: Integration | 8 hours | Merged, tested, documented |
| **Total** | **46 hours** | **Production-ready refactored system** |

**Recommended Schedule:**
- Week 1: Phases 1-3 (38 hours = 5 days @ 8hr/day)
- Week 2: Phase 4 + buffer (8 hours + 2 days buffer)

---

## CONCLUSION

This plan provides a professional, systematic approach to fixing all major issues:

1. **Dependencies:** Bottom-up resolution starting with PyTorch
2. **Deprecations:** Migrate to modern patterns
3. **God Object:** Extract into 14 focused modules with facade
4. **Integration:** Comprehensive testing and documentation

**Key Principles:**
- ✅ Incremental changes with frequent git checkpoints
- ✅ Test after every change
- ✅ Maintain backward compatibility
- ✅ Document everything
- ✅ Measure success with metrics

**Expected Outcome:**
- Professional, maintainable codebase
- Zero dependency conflicts
- Modular architecture
- Modern patterns throughout
- 100% backward compatible

**Time Investment:** 46 hours (1 week)
**Value Delivered:** Sustainable, scalable, production-ready system

---

**Author:** Claude (Sonnet 4.5)
**Date:** 2025-11-07
**Status:** READY FOR EXECUTION
