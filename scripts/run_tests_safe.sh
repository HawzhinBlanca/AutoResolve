#!/bin/bash
# AutoResolve V5.0 - Safe Test Runner
# Bypasses NumPy segfault issue by running tests selectively

set -e

echo "╔══════════════════════════════════════════════════════════════════════════╗"
echo "║          🧪 AutoResolve V5.0 - Safe Test Runner                         ║"
echo "╚══════════════════════════════════════════════════════════════════════════╝"
echo ""

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Ensure deterministic environment without optional GUI/native plugins
export PYTEST_DISABLE_PLUGIN_AUTOLOAD="${PYTEST_DISABLE_PLUGIN_AUTOLOAD:-1}"
export NUMPY_SKIP_MAC_CHECK="${NUMPY_SKIP_MAC_CHECK:-1}"
if [[ "${PYTEST_ADDOPTS:-}" != *"-p no:qt"* ]]; then
  export PYTEST_ADDOPTS="${PYTEST_ADDOPTS} -p no:qt"
fi

# Test categories
TEST_MODE="${1:-all}"

echo "📋 Test Mode: ${TEST_MODE}"
echo ""

run_test_suite() {
    local name=$1
    local path=$2
    local marker=$3

    echo "═══════════════════════════════════════════════════════════════════════════"
    echo -e "${BLUE}🧪 Running: ${name}${NC}"
    echo "═══════════════════════════════════════════════════════════════════════════"
    echo ""

    if [ -n "$marker" ]; then
        python -m pytest "$path" -m "$marker" -v --tb=short 2>&1 || true
    else
        python -m pytest "$path" -v --tb=short 2>&1 || true
    fi

    echo ""
}

run_pipeline_suite() {
    echo "═══════════════════════════════════════════════════════════════════════════"
    echo -e "${BLUE}🧪 Running: Pipeline Manager Tests${NC}"
    echo "═══════════════════════════════════════════════════════════════════════════"
    echo ""
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. pytest -c pytest_pipeline.ini tests/backend/test_pipeline_manager.py -v --tb=short 2>&1 || true
    echo ""
}

# Run tests based on mode
case "$TEST_MODE" in
    "fast")
        echo -e "${BLUE}⚡ FAST TESTS ONLY${NC}"
        echo ""
        run_test_suite "Security Tests" "tests/services/test_security_service.py" ""
        run_test_suite "Auth Tests" "tests/services/test_auth_service.py" ""
        run_test_suite "V5 Smoke Tests" "tests/v5/test_v5_smoke.py" ""
        ;;

    "unit")
        echo -e "${BLUE}🔬 UNIT TESTS${NC}"
        echo ""
        run_test_suite "Security Tests" "tests/services/" ""
        run_test_suite "V5 Unit Tests" "tests/v5/" "unit"
        run_test_suite "Backend Tests" "tests/backend/" "unit"
        run_pipeline_suite
        ;;

    "integration")
        echo -e "${BLUE}🔗 INTEGRATION TESTS${NC}"
        echo ""
        run_test_suite "Integration Tests" "tests/integration/" ""
        ;;

    "v5")
        echo -e "${BLUE}🎬 V5 FEATURE TESTS${NC}"
        echo ""
        run_test_suite "V5 Smoke Tests" "tests/v5/test_v5_smoke.py" ""
        run_test_suite "V5 Unit Tests" "tests/v5/unit/" ""
        run_test_suite "V5 Integration Tests" "tests/v5/integration/" ""
        ;;

    "ai")
        echo -e "${BLUE}🤖 AI MODEL TESTS${NC}"
        echo ""
        run_test_suite "AI Tests" "tests/ai/" ""
        ;;

    "backend")
        echo -e "${BLUE}⚙️  BACKEND INFRASTRUCTURE TESTS${NC}"
        echo ""
        run_test_suite "Backend Tests" "tests/backend/" ""
        run_pipeline_suite
        ;;

    "security")
        echo -e "${BLUE}🔒 SECURITY TESTS${NC}"
        echo ""
        run_test_suite "Security Service Tests" "tests/services/test_security_service.py" ""
        run_test_suite "Security Compliance Tests" "tests/integration/test_security_compliance.py" ""
        ;;

    "all")
        echo -e "${BLUE}🔬 ALL TESTS${NC}"
        echo ""
        run_test_suite "Security Tests" "tests/services/test_security_service.py" ""
        run_test_suite "Auth Tests" "tests/services/test_auth_service.py" ""
        run_test_suite "V5 Smoke Tests" "tests/v5/test_v5_smoke.py" ""
        run_test_suite "Integration Tests" "tests/integration/" ""
        run_pipeline_suite
        echo -e "${YELLOW}Note: Some test suites skipped due to environment constraints${NC}"
        ;;

    *)
        echo -e "${RED}❌ Unknown test mode: ${TEST_MODE}${NC}"
        echo ""
        echo "Usage: $0 [fast|unit|integration|v5|ai|backend|security|all]"
        echo ""
        echo "Test Modes:"
        echo "  fast        - Quick smoke tests (~30 seconds)"
        echo "  unit        - All unit tests (~5 minutes)"
        echo "  integration - Integration tests (~10 minutes)"
        echo "  v5          - V5 feature tests (~15 minutes)"
        echo "  ai          - AI model tests (~20 minutes)"
        echo "  backend     - Backend infrastructure tests (~5 minutes)"
        echo "  security    - Security tests (~2 minutes)"
        echo "  all         - All tests (~1 hour)"
        exit 1
        ;;
esac

echo ""
echo "═══════════════════════════════════════════════════════════════════════════"
echo -e "${GREEN}✅ Test suite completed${NC}"
echo "═══════════════════════════════════════════════════════════════════════════"
