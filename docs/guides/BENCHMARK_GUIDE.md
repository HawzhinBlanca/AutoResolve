# Benchmark & Performance Testing Guide

Comprehensive guide for running benchmarks, monitoring performance, and analyzing results in the AutoResolve project.

**Version:** 1.0
**Effective Date:** November 2024

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Benchmark Scripts](#benchmark-scripts)
3. [Performance Monitoring](#performance-monitoring)
4. [Comparing Results](#comparing-results)
5. [Interpreting Results](#interpreting-results)
6. [Troubleshooting](#troubleshooting)
7. [Best Practices](#best-practices)

---

## Quick Start

### Run All Benchmarks

```bash
# Run complete benchmark suite
python scripts/run_benchmarks.py all -v

# View results
cat benchmarks/benchmarks_*.json | python -m json.tool
```

### Monitor Performance During Tests

```bash
# Monitor E2E tests with real-time metrics
python scripts/performance_monitor.py pytest tests/e2e/ --benchmark-json=metrics.json

# With gate verification
python scripts/performance_monitor.py \
  pytest tests/e2e/ --benchmark-json=metrics.json \
  --verify-gates
```

### Compare Two Benchmark Runs

```bash
# Compare two previous benchmark files
python scripts/benchmark_compare.py \
  benchmarks/benchmarks_20241101_100000.json \
  benchmarks/benchmarks_20241101_110000.json \
  -l "Before" -l "After" \
  --threshold 5.0
```

---

## Benchmark Scripts

### 1. `scripts/run_benchmarks.py` - Main Benchmark Runner

Executes comprehensive benchmark tests across all components.

#### Usage

```bash
# Run specific suite
python scripts/run_benchmarks.py silence       # Silence detection
python scripts/run_benchmarks.py embeddings    # Video embeddings
python scripts/run_benchmarks.py director      # Creative director
python scripts/run_benchmarks.py broll         # B-roll selection
python scripts/run_benchmarks.py export        # Export operations
python scripts/run_benchmarks.py e2e           # End-to-end workflows

# Run all suites
python scripts/run_benchmarks.py all

# Verbose output
python scripts/run_benchmarks.py all -v

# Custom output directory
python scripts/run_benchmarks.py all -o results/

# Verify gates after benchmarks
python scripts/run_benchmarks.py all --verify-gates

# Don't save results
python scripts/run_benchmarks.py all --no-save
```

#### Benchmark Suites

| Suite | Purpose | Tests | Timeout |
|-------|---------|-------|---------|
| silence | Silence detection performance | 1 | 300s |
| embeddings | V-JEPA & CLIP embedder speed | 2 | 600s |
| director | Creative director analysis | 1 | 300s |
| broll | B-roll selection algorithm | 1 | 300s |
| export | Export format operations | 1 | 180s |
| e2e | Complete end-to-end workflows | 1 | 900s |

#### Output

```
======================================================================
🏃 COMPREHENSIVE BENCHMARK SUITE
======================================================================

======================================================================
📊 SILENCE DETECTION
======================================================================

Running: tests/ops/test_silence.py::test_silence_performance

─────────────────────────────────────────────────────────────────────
Summary: 1/1 tests passed
─────────────────────────────────────────────────────────────────────

======================================================================
📈 BENCHMARK SUMMARY
======================================================================

✅ Silence Detection          1/1 tests passed
   Duration: 45.32s

✅ Video Embeddings          2/2 tests passed
   Duration: 120.15s

... [more suites]

Total Duration: 543.27s

======================================================================

✅ Results saved to: benchmarks/benchmarks_20241101_120000.json
```

#### Output Format

Results are saved as JSON:

```json
{
  "timestamp": "2024-11-01T12:00:00",
  "total_duration": 543.27,
  "suites": {
    "silence": {
      "name": "Silence Detection",
      "start_time": "2024-11-01T12:00:00",
      "end_time": "2024-11-01T12:00:45",
      "status": "passed",
      "tests": [
        {
          "test": "tests/ops/test_silence.py::test_silence_performance",
          "passed": true,
          "elapsed_seconds": 45.32,
          "benchmark_data": {...}
        }
      ]
    }
  }
}
```

---

### 2. `scripts/performance_monitor.py` - Real-Time Monitor

Monitors system and application performance during command execution.

#### Usage

```bash
# Monitor a test command
python scripts/performance_monitor.py pytest tests/e2e/

# Monitor with custom interval (0.5s samples)
python scripts/performance_monitor.py \
  pytest tests/e2e/ \
  -i 0.5

# Save monitoring data to file
python scripts/performance_monitor.py \
  pytest tests/e2e/ \
  -o monitoring_results.json

# Monitor with gate verification
python scripts/performance_monitor.py \
  pytest tests/e2e/ --benchmark-json=metrics.json \
  --verify-gates
```

#### Real-Time Metrics Collected

- **Memory**: RSS (resident set size), VMS (virtual memory size)
- **CPU**: Process CPU percentage
- **System**: System memory percentage
- **Timing**: Elapsed time for each sample

#### Sample Interval

The `-i` / `--interval` parameter controls sampling frequency:
- `0.5` - High precision, 0.5s samples (2 per second)
- `1.0` - Standard, 1s samples (default)
- `5.0` - Low overhead, 5s samples

#### Output Format

```
======================================================================
📊 PERFORMANCE MONITORING SUMMARY
======================================================================

Duration: 45.32s
Samples: 45

Memory Usage:
  RSS: 250.5MB (min) → 512.3MB (peak) → 380.2MB (avg)

CPU Usage:
  45.3% (avg), 87.5% (max)

======================================================================
```

#### JSON Output

```json
{
  "timestamp": "2024-11-01T12:00:00",
  "metrics": [
    {
      "timestamp": "2024-11-01T12:00:00",
      "elapsed_seconds": 0.0,
      "memory_rss_mb": 250.5,
      "memory_vms_mb": 500.2,
      "cpu_percent": 5.2,
      "system_memory_percent": 45.3
    },
    {...}
  ],
  "summary": {
    "duration_seconds": 45.32,
    "sample_count": 45,
    "memory": {...},
    "cpu": {...}
  }
}
```

---

### 3. `scripts/benchmark_compare.py` - Comparison Tool

Compare performance metrics across multiple benchmark runs.

#### Usage

```bash
# Compare two benchmark runs
python scripts/benchmark_compare.py \
  benchmarks/benchmarks_run1.json \
  benchmarks/benchmarks_run2.json

# With custom labels
python scripts/benchmark_compare.py \
  benchmarks/benchmarks_run1.json \
  benchmarks/benchmarks_run2.json \
  -l "Before Optimization" \
  -l "After Optimization"

# Compare memory only
python scripts/benchmark_compare.py \
  benchmarks/run1.json \
  benchmarks/run2.json \
  --memory

# Compare execution time only
python scripts/benchmark_compare.py \
  benchmarks/run1.json \
  benchmarks/run2.json \
  --time

# Detect regressions with 10% threshold
python scripts/benchmark_compare.py \
  benchmarks/run1.json \
  benchmarks/run2.json \
  --regressions \
  -t 10.0
```

#### Output Examples

**Memory Comparison:**
```
======================================================================
📊 MEMORY USAGE COMPARISON
======================================================================

silence:
  Before Optimization    :   250.5 MB (0.24 GB)
  After Optimization     :   180.2 MB (0.18 GB)
  📉 Change: -70.3 MB (-28.1%)

embeddings:
  Before Optimization    :  1024.5 MB (1.00 GB)
  After Optimization     :   892.3 MB (0.87 GB)
  📉 Change: -132.2 MB (-12.9%)

======================================================================
```

**Regression Report:**
```
======================================================================
🚨 PERFORMANCE REGRESSION ANALYSIS
======================================================================

⚠️  Found 2 potential regressions (threshold: 5%):

🟡 WARNING EXECUTION_TIME: embeddings
    Before Optimization    : 120.50
    After Optimization     : 128.75
    Change: +8.1%

🔴 CRITICAL EXECUTION_TIME: e2e
    Before Optimization    : 450.20
    After Optimization     : 512.80
    Change: +13.9%

======================================================================
```

---

## Performance Monitoring

### Real-Time During Development

Monitor performance while developing new features:

```bash
# Watch tests pass with memory/CPU tracking
python scripts/performance_monitor.py \
  pytest tests/ops/test_silence.py -v

# Monitor specific test
python scripts/performance_monitor.py \
  pytest tests/ops/test_silence.py::test_silence_performance -v
```

### Continuous Monitoring

Set up continuous performance tracking:

```bash
# Run benchmarks every hour
watch -n 3600 'python scripts/run_benchmarks.py all'

# Or use cron
0 * * * * /path/to/scripts/run_benchmarks.py all >> /var/log/benchmarks.log
```

### Memory Profiling

For detailed memory analysis:

```bash
# Run with memory profiling
python -m memory_profiler scripts/run_benchmarks.py e2e

# Or use tracemalloc
python -X tracemalloc=/tmp/trace.dump scripts/run_benchmarks.py e2e
```

---

## Comparing Results

### Automated Regression Detection

```bash
# Compare latest two benchmarks with 5% threshold
python scripts/benchmark_compare.py \
  benchmarks/benchmarks_*.json \
  --regressions -t 5.0
```

### Manual Comparison

```bash
# Extract key metrics from two runs
python -c "
import json

with open('benchmarks/run1.json') as f:
    r1 = json.load(f)
with open('benchmarks/run2.json') as f:
    r2 = json.load(f)

# Compare processing speeds
for suite in r1['suites']:
    t1 = r1['suites'][suite].get('duration', 0)
    t2 = r2['suites'][suite].get('duration', 0)
    change = ((t2 - t1) / t1 * 100) if t1 > 0 else 0
    print(f'{suite}: {t1:.2f}s → {t2:.2f}s ({change:+.1f}%)')
"
```

### Tracking Trends

Store benchmarks in version control:

```bash
# Save benchmark results with version
git add benchmarks/benchmarks_*.json
git commit -m "perf: benchmark results for v5.0 features"

# Compare across commits
python scripts/benchmark_compare.py \
  benchmarks/benchmarks_20241101.json \
  benchmarks/benchmarks_20241105.json \
  -l "v5.0" -l "v5.1"
```

---

## Interpreting Results

### Performance Metrics

#### Memory Usage

```
Peak RSS: 512.3 MB
```

**Interpretation:**
- **<200 MB**: Excellent, no memory concerns
- **200-500 MB**: Good, within expected range
- **500-1000 MB**: Acceptable, monitor for leaks
- **>1000 MB**: Investigate optimization opportunities

**Common Issues:**
- Circular references (garbage collection)
- Large buffer accumulation (process in segments)
- Memory-safe mode not enabled (enable VJEPA_MEMORY_SAFE=true)

#### CPU Usage

```
Average: 45.3%
Peak: 87.5%
```

**Interpretation:**
- **0-30%**: Low utilization, good for production
- **30-70%**: Normal utilization
- **70-100%**: High utilization, check if optimizable

**Common Issues:**
- Single-threaded bottleneck (parallelize if possible)
- Busy-wait loops (add sleep/event)
- Inefficient algorithm (profile to identify)

#### Execution Time

```
Duration: 45.32 seconds (30min video)
```

**Calculation:**
```
Real-Time Factor (RTF) = Video Duration / Processing Time
RTF = 1800s / 45.32s = 39.7x realtime
```

**Gates:**
- **<30x**: Below minimum, needs optimization
- **30x-100x**: Acceptable
- **>900x**: Target achieved

---

### Regression Analysis

#### Regression Threshold

The `-t` / `--threshold` parameter defines significant change:
- **3%**: Sensitive, may flag normal variations
- **5%**: Recommended, balances sensitivity
- **10%**: Conservative, only major changes

#### Severity Levels

```
🟡 WARNING: 5-20% change
🔴 CRITICAL: >20% change
```

**When to Investigate:**

| Type | Level | Action |
|------|-------|--------|
| Execution Time | 🟡 WARNING | Review code changes, profile |
| Execution Time | 🔴 CRITICAL | Block merge, fix before commit |
| Memory | 🟡 WARNING | Monitor for leaks, may be normal |
| Memory | 🔴 CRITICAL | Block merge, optimize before commit |

---

## Troubleshooting

### Issue: "No metrics.json found"

**Cause:** Benchmarks didn't generate metrics

**Fix:**
```bash
# Ensure pytest-benchmark is installed
pip install pytest-benchmark

# Run with explicit output
pytest tests/e2e/ --benchmark-json=metrics.json

# Check if file was created
ls -la metrics.json
```

### Issue: Monitor shows very high memory peak

**Cause:** Temporary buffer accumulation (normal) or memory leak (bad)

**Diagnosis:**
```python
# Check if memory stays elevated
python scripts/performance_monitor.py \
  pytest tests/e2e/ \
  -i 0.5 \
  -o monitoring.json

# Analyze the JSON to see if memory decreases after test
```

**Fix if leak:**
```python
# Add garbage collection
import gc

def cleanup():
    gc.collect()
    return psutil.Process().memory_info().rss / 1024 / 1024

# Call cleanup between tests
@pytest.fixture(autouse=True)
def cleanup_after_test():
    yield
    cleanup()
```

### Issue: Benchmark times vary significantly

**Cause:** System load, other processes, normal variation

**Solution:**
```bash
# Stop other heavy processes
killall chrome firefox

# Disable power management
sudo systemctl stop tlp

# Run benchmarks 3 times, average results
python scripts/run_benchmarks.py e2e
python scripts/run_benchmarks.py e2e
python scripts/run_benchmarks.py e2e

# Compare runs
python scripts/benchmark_compare.py \
  benchmarks/benchmarks_1.json \
  benchmarks/benchmarks_2.json \
  benchmarks/benchmarks_3.json
```

### Issue: Regression detected but changes look valid

**Cause:** False positive from system noise or expected change

**Action:**
```bash
# Verify with higher threshold
python scripts/benchmark_compare.py \
  old_run.json new_run.json \
  -t 10.0  # Less sensitive

# Or run multiple times to confirm
for i in {1..3}; do
  python scripts/run_benchmarks.py silence
done
```

### Issue: Performance gates fail but benchmarks pass

**Cause:** Different test setup or gate definitions differ

**Fix:**
1. Verify gate definitions in:
   - `scripts/verify_gates.py`
   - `tests/e2e/conftest.py`
   - `scripts/generate_performance_report.py`

2. Check they're identical:
```bash
diff <(grep -A 100 "GATES = {" scripts/verify_gates.py) \
     <(grep -A 100 "GATES = {" tests/e2e/conftest.py)
```

3. If different, update to match:
```bash
# Copy definition from verify_gates.py
cp scripts/verify_gates.py GATES_REFERENCE.py
```

---

## Best Practices

### 1. Regular Baseline Benchmarking

```bash
# Run weekly benchmarks
git add benchmarks/
git commit -m "perf: weekly benchmark baseline"

# Store with date for trend analysis
cp benchmarks/benchmarks_*.json \
   benchmarks/archive/baseline_$(date +%Y%m%d).json
```

### 2. Pre-Commit Performance Check

```bash
#!/bin/bash
# .git/hooks/pre-commit (example)

echo "Running performance gates..."
pytest tests/e2e/ --benchmark-json=metrics.json -q
python scripts/verify_gates.py metrics.json

if [ $? -ne 0 ]; then
  echo "❌ Performance gates failed. Fix before committing."
  exit 1
fi
```

### 3. Monitor During Development

```bash
# When working on performance-critical code
python scripts/performance_monitor.py \
  pytest tests/ops/test_silence.py \
  --verify-gates
```

### 4. Compare Before/After Changes

```bash
# Before optimization
python scripts/run_benchmarks.py all -o before/

# [Make changes]

# After optimization
python scripts/run_benchmarks.py all -o after/

# Compare results
python scripts/benchmark_compare.py \
  before/benchmarks_*.json \
  after/benchmarks_*.json \
  -l "Before" -l "After"
```

### 5. Track Performance Over Time

```bash
# Create performance tracking directory
mkdir -p benchmarks/history/

# Run and archive
python scripts/run_benchmarks.py all
mv benchmarks/benchmarks_*.json \
   benchmarks/history/run_$(date +%Y%m%d_%H%M%S).json

# Plot trend (if using external tools)
# python tools/plot_performance_trend.py benchmarks/history/
```

### 6. Document Performance Assumptions

```python
# In code comments
def remove_silence(video_path):
    """
    Remove silence from video.

    Performance Assumptions:
    - Expected processing speed: 30-900x realtime
    - Peak memory: <16GB for 1-hour video
    - Typical execution: ~2s per minute of video

    Optimization Notes:
    - Uses numpy sliding window (fast)
    - Caches RMS calculations (avoid recomputation)
    - Memory-safe mode available for constrained environments
    """
```

### 7. Continuous Integration Integration

```bash
# In CI pipeline
- name: Run benchmarks
  run: |
    python scripts/run_benchmarks.py all --verify-gates

- name: Compare with baseline
  run: |
    python scripts/benchmark_compare.py \
      benchmarks/baseline.json \
      benchmarks/benchmarks_*.json \
      --threshold 5.0
```

---

## Performance Optimization Workflow

### 1. Baseline (Day 1)

```bash
python scripts/run_benchmarks.py all -o day1/
```

### 2. Profile (Day 1-2)

```bash
python -m cProfile -s cumtime src/module.py > profile.txt
```

### 3. Optimize (Day 2-3)

- Identify hot spots from profile
- Apply optimization techniques
- Measure improvements

### 4. Verify (Day 3)

```bash
# Before optimization
cat benchmarks/day1/*.json

# After optimization
python scripts/run_benchmarks.py all -o day3/

# Compare
python scripts/benchmark_compare.py \
  benchmarks/day1/benchmarks_*.json \
  benchmarks/day3/benchmarks_*.json
```

### 5. Document (Day 3)

```bash
# Add performance notes to code/docs
git add -A
git commit -m "perf: optimize silence detection (45% faster)"
```

---

**Maintained By**: Engineering Team
**Last Updated**: November 2024
**Status**: Active - Use for all performance testing
