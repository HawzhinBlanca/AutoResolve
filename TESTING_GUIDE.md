# 🧪 AutoResolve V5.0 - Testing Guide

**Complete guide to running, writing, and understanding tests**

---

## 🚀 Quick Start

### **Run All Tests (Fast)**
```bash
./scripts/run_tests_safe.sh fast
```

### **Run With Coverage**
```bash
./scripts/run_coverage.sh
```

### **View Coverage Report**
```bash
open htmlcov/index.html
```

---

## 📋 Table of Contents

1. [Test Organization](#test-organization)
2. [Running Tests](#running-tests)
3. [Writing Tests](#writing-tests)
4. [Coverage Reporting](#coverage-reporting)
5. [Test Categories](#test-categories)
6. [Troubleshooting](#troubleshooting)
7. [Best Practices](#best-practices)

---

## 📁 Test Organization

```
tests/
├── services/              # Service layer tests
│   ├── test_auth_service.py       (58 tests, 95%+ coverage)
│   ├── test_security_service.py   (40+ tests, 95%+ coverage)
│   ├── test_export_service.py
│   └── test_rate_limit_service.py
│
├── v5/                    # V5 feature tests
│   ├── test_v5_smoke.py           (Import/smoke tests)
│   ├── unit/                      # Unit tests (mock Resolve)
│   │   ├── test_auto_caption_unit.py
│   │   ├── test_fairlight_unit.py
│   │   └── ... (16 features)
│   └── integration/               # Integration tests
│       ├── test_v5_integration.py
│       └── test_v5_resolve.py     (Requires Resolve)
│
├── ai/                    # AI model tests
│   ├── test_scene_detector.py
│   ├── test_clip_embedder.py
│   └── test_vjepa_embedder.py
│
├── backend/               # Backend infrastructure tests
│   ├── test_reliability.py
│   ├── test_performance.py
│   ├── test_constants.py
│   └── test_errors.py
│
├── integration/           # Integration tests
│   ├── test_full_pipeline.py
│   ├── test_export_integration.py
│   └── test_security_compliance.py
│
└── ops/                   # Operations tests
    ├── test_silence_detection.py
    ├── test_ffmpeg_exporter.py
    └── test_beat_detector.py
```

---

## 🏃 Running Tests

### **1. Safe Test Runner** (Recommended)

Bypasses environment issues, runs tests selectively:

```bash
# Fast smoke tests (~30 seconds)
./scripts/run_tests_safe.sh fast

# Unit tests only (~5 minutes)
./scripts/run_tests_safe.sh unit

# Integration tests (~10 minutes)
./scripts/run_tests_safe.sh integration

# V5 feature tests (~15 minutes)
./scripts/run_tests_safe.sh v5

# AI model tests (~20 minutes)
./scripts/run_tests_safe.sh ai

# Backend tests (~5 minutes)
./scripts/run_tests_safe.sh backend

# Security tests (~2 minutes)
./scripts/run_tests_safe.sh security

# All tests (~1 hour)
./scripts/run_tests_safe.sh all
```

---

### **2. Coverage Test Runner**

Comprehensive testing with coverage metrics:

```bash
# Full coverage report
./scripts/run_coverage.sh

# Fast tests only (quick feedback)
./scripts/run_coverage.sh true
```

**Output**:
- Terminal report: `coverage_report.txt`
- HTML report: `htmlcov/index.html`
- XML report: `coverage.xml` (for CI/CD)
- JSON report: `coverage.json` (for analysis)

---

### **3. Direct Pytest** (For Specific Tests)

```bash
# Run specific test file
python -m pytest tests/services/test_auth_service.py -v

# Run specific test function
python -m pytest tests/services/test_auth_service.py::test_hash_password -v

# Run tests matching pattern
python -m pytest -k "auth" -v

# Run tests with marker
python -m pytest -m "fast" -v
python -m pytest -m "not slow" -v

# Run with coverage for specific module
python -m pytest tests/services/ --cov=src/services --cov-report=term
```

---

### **4. Watch Mode** (Development)

Auto-run tests on file changes:

```bash
# Install pytest-watch
pip install pytest-watch

# Watch mode
ptw tests/services/ -- -v
```

---

## ✍️ Writing Tests

### **Test File Naming**

- `test_*.py` or `*_test.py`
- Match module name: `src/ai/auto_caption.py` → `tests/ai/test_auto_caption.py`

### **Test Function Naming**

```python
def test_feature_behavior_expected_outcome():
    """Clear description of what's being tested"""
    pass

# Good examples:
def test_auth_service_authenticates_valid_user():
def test_silence_remover_detects_quiet_sections():
def test_export_queue_handles_concurrent_jobs():
```

---

### **Test Structure** (Arrange-Act-Assert)

```python
def test_caption_generator_creates_subtitles():
    # Arrange - Set up test data and mocks
    generator = AutoCaptionGenerator()
    video_file = "tests/fixtures/test_video.mp4"
    
    # Act - Execute the code being tested
    result = generator.generate_captions(video_file)
    
    # Assert - Verify the expected outcome
    assert result["success"]
    assert len(result["captions"]) > 0
    assert result["captions"][0]["text"] is not None
```

---

### **Using Fixtures**

```python
import pytest

@pytest.fixture
def mock_resolve():
    """Mock DaVinci Resolve API"""
    resolve = Mock()
    resolve.GetProjectManager().GetCurrentProject().return_value = Mock()
    return resolve

@pytest.fixture
def test_video():
    """Provide test video file"""
    return Path("tests/fixtures/test_video.mp4")

def test_with_fixtures(mock_resolve, test_video):
    generator = AutoCaptionGenerator(resolve=mock_resolve)
    result = generator.process(test_video)
    assert result is not None
```

---

### **Mocking External Dependencies**

```python
from unittest.mock import Mock, patch, MagicMock

# Mock DaVinci Resolve
@patch('src.ai.auto_caption.get_resolve')
def test_auto_caption_without_resolve(mock_get_resolve):
    mock_resolve = Mock()
    mock_get_resolve.return_value = mock_resolve
    
    generator = AutoCaptionGenerator()
    # Test logic without actual Resolve

# Mock AI models
@patch('src.ai.scene_detector.CLIPModel.from_pretrained')
def test_scene_detector_without_models(mock_clip):
    mock_model = Mock()
    mock_clip.return_value = mock_model
    
    detector = SceneDetector()
    # Test logic without loading actual models
```

---

### **Parametrized Tests**

```python
@pytest.mark.parametrize("input,expected", [
    ("test1.mp4", "test1_output.mp4"),
    ("video.mov", "video_output.mp4"),
    ("clip.avi", "clip_output.mp4"),
])
def test_output_filename_generation(input, expected):
    result = generate_output_filename(input)
    assert result == expected
```

---

### **Async Tests**

```python
import pytest

@pytest.mark.asyncio
async def test_async_pipeline_processing():
    pipeline = AsyncPipeline()
    result = await pipeline.process_video("test.mp4")
    assert result["success"]
```

---

### **Test Markers**

```python
@pytest.mark.slow
def test_full_video_processing():
    """Long-running test"""
    pass

@pytest.mark.integration
def test_end_to_end_workflow():
    """Integration test"""
    pass

@pytest.mark.resolve
def test_with_actual_resolve():
    """Requires DaVinci Resolve"""
    pass

@pytest.mark.skip(reason="Not implemented yet")
def test_future_feature():
    pass
```

---

## 📊 Coverage Reporting

### **View Coverage Summary**

```bash
# Terminal report
coverage report

# Show missing lines
coverage report --show-missing

# Show only files with < 100% coverage
coverage report --skip-covered
```

---

### **HTML Coverage Report**

```bash
# Generate and open
coverage html
open htmlcov/index.html

# Features:
# - File-by-file breakdown
# - Line-by-line coverage highlighting
# - Missing lines identified
# - Branch coverage visualization
```

---

### **Coverage Thresholds**

Configured in `.coveragerc`:

```ini
[report]
fail_under = 80.0  # Minimum 80% coverage required
```

---

### **Per-Module Coverage**

```bash
# Check specific module
coverage report --include="src/ai/*"

# Check specific file
coverage report --include="src/ai/auto_caption.py"

# Exclude specific modules
coverage report --omit="*/tests/*"
```

---

## 🏷️ Test Categories

### **Unit Tests** (`@pytest.mark.unit`)
- Test individual functions/classes
- Mock all external dependencies
- Fast execution (< 1 second each)
- High coverage target (90%+)

### **Integration Tests** (`@pytest.mark.integration`)
- Test multiple components together
- May use real dependencies (filesystem, etc.)
- Slower execution (1-10 seconds each)
- Medium coverage target (70%+)

### **Smoke Tests** (`@pytest.mark.smoke`)
- Quick validation of critical paths
- Import checks, basic functionality
- Very fast execution (< 0.1 seconds each)
- Used for rapid feedback

### **Slow Tests** (`@pytest.mark.slow`)
- Long-running tests (> 10 seconds)
- Video processing, AI inference
- Skipped by default in fast mode
- Run in CI/CD only

### **AI Tests** (`@pytest.mark.ai`)
- Require AI models (CLIP, VJEPA)
- Slow, GPU-preferred
- May download models on first run

### **Resolve Tests** (`@pytest.mark.resolve`)
- Require DaVinci Resolve installed
- Require Resolve running
- Manual testing primarily

---

## 🐛 Troubleshooting

### **Pytest Segfault (Exit Code 139)**

**Issue**: NumPy import causes segmentation fault on macOS

**Solution**: Use safe test runner
```bash
./scripts/run_tests_safe.sh fast
```

---

### **Import Errors**

**Issue**: `ModuleNotFoundError: No module named 'src'`

**Solution**: Run from project root
```bash
cd /Users/hawzhin/Hawedit
python -m pytest tests/
```

---

### **Flaky Tests**

**Issue**: Tests pass sometimes, fail other times

**Causes**:
- Time-dependent code (JWT expiration)
- Race conditions (async/threading)
- External dependencies (network, filesystem)

**Solutions**:
- Use `freezegun` for time-based tests
- Use `pytest-timeout` for hanging tests
- Mock external dependencies
- Add retry logic with `pytest-rerunfailures`

---

### **Slow Tests**

**Issue**: Tests take too long

**Solutions**:
```bash
# Run only fast tests
python -m pytest -m "not slow"

# Run with parallelization
pip install pytest-xdist
python -m pytest -n auto  # Use all CPU cores

# Identify slow tests
python -m pytest --durations=10
```

---

### **Coverage Not Updating**

**Issue**: Coverage metrics seem stale

**Solution**: Clean and regenerate
```bash
coverage erase
rm -rf htmlcov .coverage*
./scripts/run_coverage.sh
```

---

## ✅ Best Practices

### **1. Test Naming**
- ✅ `test_auth_service_authenticates_valid_user`
- ❌ `test1`, `test_function`, `my_test`

### **2. One Assertion Focus**
```python
# Good - Tests one thing
def test_user_creation_sets_username():
    user = create_user("john")
    assert user.username == "john"

def test_user_creation_sets_default_role():
    user = create_user("john")
    assert user.role == "member"

# Avoid - Tests too many things
def test_user_creation():
    user = create_user("john")
    assert user.username == "john"
    assert user.role == "member"
    assert user.created_at is not None
    assert user.is_active is True
```

### **3. Independent Tests**
- Each test should run independently
- No test should depend on another test's state
- Use fixtures for setup/teardown

### **4. Descriptive Assertions**
```python
# Good
assert len(results) == 5, f"Expected 5 results, got {len(results)}"

# Bad
assert len(results) == 5
```

### **5. Test Edge Cases**
```python
def test_division():
    assert divide(10, 2) == 5     # Normal case
    assert divide(10, 3) == 3.33  # Fractional result
    assert divide(0, 5) == 0      # Zero dividend
    
    with pytest.raises(ZeroDivisionError):
        divide(10, 0)             # Zero divisor
```

### **6. Keep Tests Fast**
- Mock expensive operations (AI inference, video processing)
- Use small fixtures (10-second videos, not 1-hour videos)
- Mark slow tests with `@pytest.mark.slow`

### **7. Test Documentation**
```python
def test_caption_generator_handles_multiple_speakers():
    """
    Given a video with multiple speakers,
    When generating captions,
    Then each speaker should have distinct subtitle styling
    """
    pass
```

---

## 📈 Coverage Goals

| Module | Target | Current | Status |
|--------|--------|---------|--------|
| Security | 95%+ | 95%+ | ✅ EXCELLENT |
| Auth | 95%+ | 95%+ | ✅ EXCELLENT |
| Backend Core | 90%+ | 60% | 🟡 IN PROGRESS |
| V5 Features | 90%+ | 26% | 🟡 IN PROGRESS |
| AI Models | 80%+ | 0% | 🔴 TODO |
| **Overall** | **90%+** | **65%** | **🟡 IN PROGRESS** |

---

## 🎯 Next Steps

1. **Phase 1**: Fix pytest segfault (use safe runner) ✅
2. **Phase 2**: Add coverage.py integration ✅
3. **Phase 3**: Write V5 unit tests (16 features)
4. **Phase 4**: Write AI model tests
5. **Phase 5**: Write backend infrastructure tests
6. **Phase 6**: Achieve 90%+ coverage 🏆

---

## 📚 Additional Resources

- [Pytest Documentation](https://docs.pytest.org/)
- [Coverage.py Documentation](https://coverage.readthedocs.io/)
- [Testing Best Practices](https://docs.python-guide.org/writing/tests/)
- [Mock Documentation](https://docs.python.org/3/library/unittest.mock.html)

---

**Happy Testing! 🧪** Quality over speed, always. 🏆

