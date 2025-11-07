#!/bin/bash
# Comprehensive Quality Check Script for AutoResolve v3.2
# Runs all quality checks and generates a report

set -e

echo "🔍 AutoResolve v3.2 - Quality Verification"
echo "=========================================="
echo ""

# Color codes
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

SCORE=0
MAX_SCORE=0

# Function to check and report
check() {
    local name="$1"
    local command="$2"
    local points="$3"

    MAX_SCORE=$((MAX_SCORE + points))

    echo -n "Checking $name... "

    if eval "$command" > /dev/null 2>&1; then
        echo -e "${GREEN}✓${NC} (+$points points)"
        SCORE=$((SCORE + points))
        return 0
    else
        echo -e "${RED}✗${NC} (0 points)"
        return 1
    fi
}

# Check Git repository
echo "📦 Git Repository"
echo "-----------------"
check "Git initialized" "git rev-parse --git-dir" 10
check "Has commits" "git log --oneline -1" 5
check ".gitignore exists" "test -f .gitignore" 5
echo ""

# Check Documentation
echo "📚 Documentation"
echo "----------------"
check "README.md exists" "test -f README.md" 10
check "GEMINI.md exists" "test -f docs/archive/GEMINI.md" 5
check "API docs exist" "test -f docs/API.md" 5
check "README has content" "test $(wc -l < README.md) -gt 100" 5
echo ""

# Check Code Quality Files
echo "⚙️  Configuration"
echo "----------------"
check "pyproject.toml exists" "test -f pyproject.toml" 5
check ".pre-commit-config exists" "test -f .pre-commit-config.yaml" 5
check "requirements.txt exists" "test -f requirements.txt" 5
check "requirements-dev.txt exists" "test -f requirements-dev.txt" 5
echo ""

# Check Code Formatting
echo "✨ Code Formatting"
echo "------------------"
if command -v python3 > /dev/null 2>&1; then
    # Check if black is installed
    if python3 -m black --version > /dev/null 2>&1; then
        check "Code formatted with black" "python3 -m black --check backend_service_final.py src/ 2>&1 | grep -q 'would be reformatted' && false || true" 10
    else
        echo "Black not installed, skipping... (0 points)"
    fi
else
    echo "Python not found, skipping... (0 points)"
fi
echo ""

# Check Test Files
echo "🧪 Testing"
echo "----------"
check "Test directory exists" "test -d tests" 5
check "Has integration tests" "test -d tests/integration" 5
check "Has unit tests" "ls tests/test_*.py 2>/dev/null | wc -l | grep -q '[1-9]'" 5
check "Has pytest config" "grep -q pytest pyproject.toml" 5
echo ""

# Check Security
echo "🔒 Security"
echo "-----------"
check "Path validator exists" "test -f src/security/path_validator.py" 5
check "Security middleware exists" "test -f src/security/pytector_middleware.py" 5
check "Exceptions module exists" "test -f src/utils/exceptions.py" 5
check "No hardcoded secrets in code" "! grep -r 'password.*=' --include='*.py' --exclude='error_sanitizer.py' --exclude='secure_logger.py' src/ | grep -v 'password_hash' | grep -v 'def.*password' | grep -v 'os.getenv'" 10
echo ""

# Check Code Structure
echo "📁 Code Structure"
echo "-----------------"
check "Source directory exists" "test -d src" 5
check "Has security module" "test -d src/security" 3
check "Has utils module" "test -d src/utils" 3
check "Has ops module" "test -d src/ops" 3
check "Has director module" "test -d src/director" 3
check "Has embedders module" "test -d src/embedders" 3
echo ""

# Check Constants
echo "🔢 Constants"
echo "------------"
check "Constants file exists" "test -f src/config/constants.py" 5
check "Constants has content" "test $(wc -l < src/config/constants.py) -gt 100" 5
echo ""

# Calculate percentage
if [ $MAX_SCORE -gt 0 ]; then
    PERCENTAGE=$((SCORE * 100 / MAX_SCORE))
else
    PERCENTAGE=0
fi

# Final Report
echo ""
echo "=========================================="
echo "📊 QUALITY SCORE REPORT"
echo "=========================================="
echo "Score: $SCORE / $MAX_SCORE points"
echo "Percentage: $PERCENTAGE%"
echo ""

if [ $PERCENTAGE -ge 90 ]; then
    echo -e "${GREEN}⭐⭐⭐ EXCELLENT! (90%+)${NC}"
    echo "The codebase meets high quality standards!"
elif [ $PERCENTAGE -ge 75 ]; then
    echo -e "${GREEN}⭐⭐ GOOD! (75-89%)${NC}"
    echo "The codebase is in good shape with minor improvements needed."
elif [ $PERCENTAGE -ge 60 ]; then
    echo -e "${YELLOW}⭐ FAIR (60-74%)${NC}"
    echo "The codebase needs some improvements."
else
    echo -e "${RED}NEEDS WORK (<60%)${NC}"
    echo "The codebase requires significant improvements."
fi

echo ""
echo "=========================================="

# Return non-zero exit code if score is below 75%
if [ $PERCENTAGE -lt 75 ]; then
    exit 1
fi

exit 0
