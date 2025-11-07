# CI/CD Integration Guide - Performance Gate Verification

This guide explains how to set up automated performance gate verification in your CI/CD pipeline using the E2E test infrastructure.

## Overview

The performance gate verification system integrates with three major CI/CD platforms:
- **GitHub Actions** (`.github/workflows/e2e-performance.yml`)
- **GitLab CI** (`.gitlab-ci.yml`)
- **Jenkins** (`Jenkinsfile`)

Each platform automatically:
1. Runs E2E tests with performance metrics tracking
2. Verifies performance gates against defined thresholds
3. Generates comprehensive performance reports
4. Stores performance baselines for trend analysis

## Quick Start

### GitHub Actions (Recommended)

**No setup required!** The workflow is automatically triggered on:
- Push to `master`, `main`, `improvement/**`, `feature/**` branches
- Pull requests to `master` or `main`

**Features:**
- Automatic PR commenting with results
- Artifact storage for 30 days
- Performance trend tracking

**Manual trigger:**
```bash
# In GitHub Actions UI, click "Run workflow" on e2e-performance.yml
```

### GitLab CI

**1. Ensure GitLab CI/CD is enabled:**
```
Settings > CI/CD > Pipelines > Enable shared runners
```

**2. Configure runner (if needed):**
```bash
# Register a runner with Python 3.12
gitlab-runner register \
  --url https://gitlab.example.com/ \
  --registration-token YOUR_TOKEN \
  --executor docker \
  --docker-image python:3.12
```

**3. Pipeline automatically runs on:**
- All pushes to master/main and branches
- Pull requests

**View results:**
- Go to CI/CD > Pipelines
- Click on pipeline to see detailed logs
- Check Artifacts tab for metrics.json

### Jenkins

**1. Create a new pipeline job:**
- Job name: `autoresolve-e2e-pipeline`
- Type: Pipeline
- Pipeline script from SCM: Git
- Repository URL: Your git repo
- Script path: `Jenkinsfile`

**2. Configure webhook (optional):**
```
Manage Jenkins > Configure System > GitHub/GitLab
- Set webhook URL: https://your-jenkins.com/github-webhook/
```

**3. Run pipeline:**
- Click "Build Now" in Jenkins UI
- Or push to trigger webhook

## File Reference

### 1. `.github/workflows/e2e-performance.yml` (GitHub Actions)

**Stages:**
1. **Checkout** - Clone repository
2. **Setup** - Install Python and dependencies
3. **E2E Tests** - Run tests with benchmark output
4. **Gate Verification** - Verify performance gates
5. **Report Generation** - Create performance report
6. **Upload Artifacts** - Store results for 30 days
7. **PR Comment** - Post results as PR comment
8. **Trend Storage** - Store baseline for comparison

**Key Environment Variables:**
- `CI=true` - Enables CI-specific test skipping
- `PYTHONPATH=$PWD/src:$PYTHONPATH` - Adds src to Python path

**Artifacts Stored:**
- `metrics.json` - Raw benchmark metrics
- `gate_verification.log` - Gate verification results
- `performance_report.md` - Formatted performance report
- `e2e_output.log` - Test output logs

**Timeout:** 60 minutes

---

### 2. `.gitlab-ci.yml` (GitLab CI)

**Stages:**
1. **test** - Run E2E tests with performance tracking
2. **report** - Verify gates and generate report
3. **store** - Store performance baseline

**Key Features:**
- Cache pip packages for faster runs
- Artifact retention: 30 days
- JUnit XML output for GitLab integration
- Automatic retry on script failure
- Coverage report parsing

**Key Jobs:**
- `e2e-performance` - Main test runner
- `verify-gates` - Gate verification
- `generate-report` - Report generation
- `store-baseline` - Store baseline (master only)
- `final-status` - Overall status summary

**Variables:**
```yaml
PIP_CACHE_DIR: "$CI_PROJECT_DIR/.cache/pip"
PYTHONPATH: "$CI_PROJECT_DIR/src:$PYTHONPATH"
CI: "true"
```

---

### 3. `Jenkinsfile` (Jenkins)

**Stages:**
1. **Setup** - Create Python venv and install dependencies
2. **Run E2E Tests** - Execute test suite
3. **Verify Gates** - Check performance thresholds
4. **Generate Report** - Create performance report
5. **Archive Results** - Store metrics and logs
6. **Store Baseline** - Save baseline on master branch

**Key Configuration:**
- Timeout: 60 minutes
- Concurrency: Disabled (sequential builds)
- Build history: Keep last 30 builds
- Artifact archiving enabled

**Post-Build Actions:**
- Archive all logs and metrics
- Post success/failure status
- Optional email notifications (configured in post section)

---

## Scripts Reference

### `scripts/verify_gates.py`

Standalone gate verification script that can be run locally or in CI.

**Usage:**
```bash
# Standard mode (fail only on critical gates)
python scripts/verify_gates.py metrics.json

# Strict mode (fail on any gate violation)
python scripts/verify_gates.py metrics.json --strict
```

**Output:**
- Console output with color-coded results
- JSON report saved to `gate_verification_report.json`
- Exit code: 0 (pass) or 1 (fail)

**Example Output:**
```
======================================================================
PERFORMANCE GATE VERIFICATION
======================================================================

✅ PASS processing_speed_x: 927.5× realtime >= 30× realtime (+897.50)
✅ PASS peak_rss_gb: 12.3GB <= 16.0GB (3.70 remaining)
✅ PASS export_time_s: 1.2sec <= 2.0sec (0.80 remaining)

======================================================================
Results: 3 passed, 0 failed
======================================================================

✅ Performance gates PASSED
```

---

### `scripts/generate_performance_report.py`

Generates comprehensive markdown report from metrics.

**Usage:**
```bash
python scripts/generate_performance_report.py metrics.json
```

**Output:**
- Markdown report printed to stdout
- Report saved as `performance_report.md`
- Includes:
  - Executive summary
  - Metrics table with pass/fail status
  - Detailed gate descriptions
  - Performance analysis
  - Optimization recommendations
  - Next steps

**Report Sections:**
1. Summary - Overview of metrics and gates
2. Metrics Table - All metrics with status
3. Performance Gates - Detailed descriptions
4. Analysis - Performance insights and recommendations
5. Next Steps - Action items

---

## Performance Gates

All CI platforms use the same 9 performance gates:

| Gate | Threshold | Type | Direction | Purpose |
|------|-----------|------|-----------|---------|
| processing_speed_x | 30x | Critical | >= | Minimum video processing speed |
| peak_rss_gb | 16.0 GB | Critical | <= | Maximum memory during processing |
| ui_memory_mb | 200 MB | Non-critical | <= | UI memory usage |
| silence_sec_per_min | 0.5 sec/min | Non-critical | <= | Silence detection performance |
| transcription_rtf | 1.5 RTF | Non-critical | <= | Speech recognition speed |
| vjepa_sec_per_min | 5.0 sec/min | Non-critical | <= | V-JEPA embedder performance |
| api_sec_per_min | 3.0 sec/min | Non-critical | <= | API call latency |
| api_cost_per_min | $0.05/min | Non-critical | <= | API usage cost |
| export_time_s | 2.0 sec | Non-critical | <= | Export operation speed |

**Critical vs Non-Critical:**
- **Critical gates**: Must pass for CI to succeed
- **Non-critical gates**: Tracked but don't fail the build (warnings only)

---

## Local Testing

Before pushing to CI, test the verification locally:

```bash
# 1. Run E2E tests with benchmark output
pytest tests/e2e/ --benchmark-json=metrics.json

# 2. Verify gates
python scripts/verify_gates.py metrics.json

# 3. Generate report
python scripts/generate_performance_report.py metrics.json

# 4. View report
cat performance_report.md
```

---

## Troubleshooting

### Tests Fail with "No metrics.json"

**Cause:** pytest-benchmark not installed or benchmark output not captured

**Fix:**
```bash
pip install pytest-benchmark
pytest tests/e2e/ --benchmark-json=metrics.json -v
```

### Gate Verification Fails But Tests Pass

**Possible Issues:**
1. Performance degradation (slow processing)
2. Memory leak (exceeds limits)
3. Timeout on export operations

**Debug Steps:**
```bash
# Run with strict mode to see all failures
python scripts/verify_gates.py metrics.json --strict

# Check individual metric
python -c "import json; m=json.load(open('metrics.json')); print('processing_speed_x:', m.get('processing_speed_x'))"

# Profile to find bottleneck
python -m cProfile -s cumtime <your_test.py>
```

### GitHub Actions Workflow Not Triggering

**Check:**
1. Workflow file exists: `.github/workflows/e2e-performance.yml`
2. Branch is correct (master/main/improvement/*/feature/**)
3. Workflow is enabled in Actions tab
4. No syntax errors in YAML

**Enable:**
```bash
git add .github/workflows/e2e-performance.yml
git commit -m "ci: enable E2E performance verification"
git push origin main
```

### GitLab Pipeline Not Running

**Check:**
1. `.gitlab-ci.yml` exists in root
2. Runners are available (Settings > CI/CD > Runners)
3. CI/CD is enabled (Settings > CI/CD > Pipelines)

**Debug:**
```bash
# Validate YAML syntax
yamllint .gitlab-ci.yml

# Check pipeline status
git log --oneline --graph
```

### Jenkins Build Fails to Start

**Check:**
1. Jenkinsfile exists in root
2. Jenkins has Git plugin installed
3. Repository credentials are configured
4. Python 3.12 is available on agent

**Debug:**
```bash
# SSH into Jenkins agent
ssh jenkins@agent

# Verify Python
python3 --version

# Try local build
cd /var/lib/jenkins/workspace/autoresolve-e2e-pipeline
bash -c 'source .venv/bin/activate && python --version'
```

---

## Performance Baseline Tracking

The CI system stores performance baselines for trend analysis:

**Storage Location:**
- GitHub Actions: `.github/performance/baseline_*.json` (committed to repo)
- GitLab CI: `.github/performance/baseline_*.json` (committed to repo)
- Jenkins: Job artifacts, tagged with build number

**Baseline File Format:**
```json
{
  "processing_speed_x": 927.5,
  "peak_rss_gb": 12.3,
  "export_time_s": 1.2,
  ...
}
```

**Comparison:**
```bash
# Compare recent baselines
diff .github/performance/baseline_20240101_120000.json \
     .github/performance/baseline_20240101_140000.json
```

**Alert on Regression:**
- Automatic alert if metric degrades >5%
- Requires investigation and optimization before merge

---

## Advanced Configuration

### Customize Gate Thresholds

Edit gate definitions in:
- `scripts/verify_gates.py` (lines 22-86)
- `tests/e2e/conftest.py` (lines 208-263)
- `scripts/generate_performance_report.py` (lines 14-56)

**Keep them in sync!** All three files must have identical gate definitions.

### Parallel Testing

To run E2E tests in parallel (GitHub Actions):

```yaml
# In .github/workflows/e2e-performance.yml
strategy:
  matrix:
    test-group: [1, 2, 3]

script: |
  pytest tests/e2e/ -k "test_group_${{ matrix.test-group }}" --benchmark-json=metrics.json
```

### Custom Notifications

**GitHub Actions:**
```yaml
- name: Notify Slack
  uses: slackapi/slack-github-action@v1
  with:
    payload: |
      {
        "text": "E2E Performance Test Failed",
        "blocks": [...]
      }
```

**GitLab CI:**
```yaml
notify-failure:
  stage: report
  image: curlimages/curl
  script:
    - curl -X POST https://hooks.slack.com/... -d '{...}'
  only:
    - master
  when: on_failure
```

**Jenkins:**
```groovy
post {
    failure {
        slackSend(
            color: 'danger',
            message: "E2E Tests Failed: ${env.JOB_NAME} #${env.BUILD_NUMBER}"
        )
    }
}
```

---

## Best Practices

1. **Run Locally First**
   ```bash
   pytest tests/e2e/ --benchmark-json=metrics.json
   python scripts/verify_gates.py metrics.json
   ```

2. **Commit Baseline Regularly**
   - Store baseline after major changes
   - Track performance trends
   - Catch regressions early

3. **Monitor Critical Gates**
   - Processing speed should stay >30x
   - Memory should stay <16GB
   - Investigate any violations immediately

4. **Optimize Before Merging**
   - Don't merge if gates fail
   - Profile slow components
   - Add caching or parallelization

5. **Keep Documentation Updated**
   - Document performance assumptions
   - Update gate thresholds when needed
   - Record optimization techniques

---

## Support

For issues or questions:

1. Check troubleshooting section above
2. Review logs: `gate_verification.log`, `e2e_output.log`
3. Consult performance report: `performance_report.md`
4. Check CI system documentation:
   - GitHub: https://docs.github.com/actions
   - GitLab: https://docs.gitlab.com/ee/ci/
   - Jenkins: https://www.jenkins.io/doc/

---

**Last Updated:** November 2024
**Version:** 1.0
**Status:** Production Ready
