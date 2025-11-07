#!/bin/bash
# AutoResolve V5.0 - Comprehensive Coverage Testing Script
# Quality over speed - Apple-grade testing

set -e

echo "╔══════════════════════════════════════════════════════════════════════════╗"
echo "║          🧪 AutoResolve V5.0 - Coverage Testing Suite                   ║"
echo "╚══════════════════════════════════════════════════════════════════════════╝"
echo ""

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Configuration
MIN_COVERAGE=80.0
FAST_TESTS_ONLY="${1:-false}"
COVERAGE_MODULES="${2:-}"
TEST_SELECTION="${3:-tests/}"

if [ -n "$COVERAGE_MODULES" ]; then
    IFS=',' read -r -a COVERAGE_MODULE_ARRAY <<< "$COVERAGE_MODULES"
else
    COVERAGE_MODULE_ARRAY=()
fi

if [ -n "$TEST_SELECTION" ]; then
    read -r -a PYTEST_TARGETS <<< "$TEST_SELECTION"
else
    PYTEST_TARGETS=(tests/)
fi

echo "📋 Configuration:"
echo "  • Minimum coverage: ${MIN_COVERAGE}%"
echo "  • Fast tests only: ${FAST_TESTS_ONLY}"
if [ -n "$COVERAGE_MODULES" ]; then
  echo "  • Coverage targets: ${COVERAGE_MODULES}"
else
  echo "  • Coverage targets: full src (default)"
fi
echo "  • Test selection: ${TEST_SELECTION}"
echo ""

# Clean previous coverage data
echo "🧹 Cleaning previous coverage data..."
rm -f .coverage .coverage.* 2>/dev/null || true
rm -rf htmlcov 2>/dev/null || true
coverage erase 2>/dev/null || true
echo -e "${GREEN}✓${NC} Coverage data cleaned"
echo ""

# Run tests with coverage
echo "🧪 Running tests with coverage tracking..."
echo ""

pytest_cmd=(pytest "${PYTEST_TARGETS[@]}" -v --tb=short)

if [ "$FAST_TESTS_ONLY" = "true" ]; then
    echo "⚡ Fast tests only (excluding slow/integration tests)"
    pytest_cmd+=( -m "not slow and not integration and not requires_torch" --maxfail=5 )
else
    echo "🔬 Full test suite (including slow/integration tests)"
    pytest_cmd+=( --maxfail=10 )
fi

if [ ${#COVERAGE_MODULE_ARRAY[@]} -gt 0 ]; then
    echo "ℹ️  Using pytest-cov for targeted modules"
    pytest_cmd+=( -p pytest_cov )
    for module in "${COVERAGE_MODULE_ARRAY[@]}"; do
        # Skip empty entries that can arise from trailing commas
        if [ -n "$module" ]; then
            pytest_cmd+=( "--cov=${module}" )
        fi
    done
    pytest_cmd+=( --cov-report=term --cov-report=xml --cov-report=json:coverage.json --cov-report=html )
    "${pytest_cmd[@]}" || true
else
    echo "ℹ️  Using coverage run for full-suite measurement"
    coverage run -m "${pytest_cmd[@]}" || true
fi

echo ""
echo "═══════════════════════════════════════════════════════════════════════════"
echo "📊 COVERAGE REPORT"
echo "═══════════════════════════════════════════════════════════════════════════"
echo ""

# Generate terminal report
coverage report --skip-empty | tee coverage_report.txt

echo ""
echo "═══════════════════════════════════════════════════════════════════════════"

# Generate HTML report
echo ""
echo "📈 Generating HTML coverage report..."
coverage html
echo -e "${GREEN}✓${NC} HTML report generated: htmlcov/index.html"

# Generate XML report (for CI/CD)
coverage xml
echo -e "${GREEN}✓${NC} XML report generated: coverage.xml"

# Generate JSON report (for detailed analysis)
coverage json
echo -e "${GREEN}✓${NC} JSON report generated: coverage.json"

echo ""
echo "═══════════════════════════════════════════════════════════════════════════"

# Extract overall coverage percentage
COVERAGE=$(coverage report | grep TOTAL | awk '{print $4}' | sed 's/%//')

echo ""
echo "🎯 OVERALL COVERAGE: ${COVERAGE}%"

# Check threshold
if (( $(echo "$COVERAGE >= $MIN_COVERAGE" | bc -l) )); then
    echo -e "${GREEN}✅ PASS${NC} - Coverage meets minimum threshold (${MIN_COVERAGE}%)"
    EXIT_CODE=0
else
    echo -e "${RED}❌ FAIL${NC} - Coverage below minimum threshold (${MIN_COVERAGE}%)"
    DIFF=$(echo "$MIN_COVERAGE - $COVERAGE" | bc)
    echo -e "${YELLOW}   Need ${DIFF}% more coverage${NC}"
    EXIT_CODE=1
fi

echo ""
echo "═══════════════════════════════════════════════════════════════════════════"
echo "📚 COVERAGE REPORTS GENERATED:"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  • Terminal:  coverage_report.txt"
echo "  • HTML:      htmlcov/index.html"
echo "  • XML:       coverage.xml (for CI/CD)"
echo "  • JSON:      coverage.json (for analysis)"
echo ""
echo "💡 To view HTML report:"
echo "   open htmlcov/index.html"
echo ""
echo "═══════════════════════════════════════════════════════════════════════════"

exit $EXIT_CODE
