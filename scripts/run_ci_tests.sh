#!/bin/bash
# CI Test Runner - Skips torch-dependent tests
# Usage: ./scripts/run_ci_tests.sh [pytest-args]

set -e

# Set CI environment
export CI=true
export GITHUB_ACTIONS=true
export PYTHONPATH="${PYTHONPATH}:${PWD}/src"

echo "🚀 Starting CI Test Suite"
echo "Environment: CI=${CI}, GITHUB_ACTIONS=${GITHUB_ACTIONS}"
echo ""

# Parse arguments
PYTEST_ARGS="${@:--v --tb=short}"

# Display test summary
echo "📊 Test Summary Before Running:"
echo "================================"
echo "Total tests: $(python -m pytest tests/ --collect-only -q 2>&1 | grep -E 'tests collected' | tail -1 || echo 'N/A')"
echo ""

# Run tests without torch
echo "🧪 Running Tests (Excluding Torch-Dependent)..."
echo "==============================================="

python -m pytest \
  tests/ \
  -m "not torch" \
  --tb=short \
  -v \
  -ra \
  ${PYTEST_ARGS} \
  || FAILED=1

echo ""
echo "📈 Test Summary After Running:"
echo "=============================="

if [ "${FAILED}" == "1" ]; then
  echo "❌ Some tests failed - see above for details"
  exit 1
else
  echo "✅ All tests passed!"
  exit 0
fi
