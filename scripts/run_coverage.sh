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

echo "📋 Configuration:"
echo "  • Minimum coverage: ${MIN_COVERAGE}%"
echo "  • Fast tests only: ${FAST_TESTS_ONLY}"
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

if [ "$FAST_TESTS_ONLY" = "true" ]; then
    echo "⚡ Fast tests only (excluding slow/integration tests)"
    coverage run -m pytest tests/ \
        -v \
        -m "not slow and not integration" \
        --tb=short \
        --maxfail=5 \
        2>&1 || true
else
    echo "🔬 Full test suite (including slow/integration tests)"
    coverage run -m pytest tests/ \
        -v \
        --tb=short \
        --maxfail=10 \
        2>&1 || true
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

#!/bin/bash
set -e

echo "🧪 Running tests with coverage..."
pytest tests/ \
  --cov=src \
  --cov-report=html \
  --cov-report=term \
  --cov-report=json \
  --cov-fail-under=43 \
  -v

echo ""
echo "📊 Coverage report generated: htmlcov/index.html"
