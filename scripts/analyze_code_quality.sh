#!/bin/bash
set -e

echo "🔍 Running Code Quality Analysis..."
echo ""

# Create analysis directory
mkdir -p analysis

# 1. Find unused imports
echo "1️⃣  Finding unused imports..."
pylint --disable=all --enable=unused-import src/ backend_service_final.py 2>&1 | tee analysis/unused_imports.txt || true

# 2. Find unused code
echo ""
echo "2️⃣  Finding unused functions/classes..."
vulture src/ backend_service_final.py --min-confidence 80 2>&1 | tee analysis/unused_code.txt || true

# 3. Check security issues
echo ""
echo "3️⃣  Checking security issues..."
bandit -r src/ backend_service_final.py 2>&1 | tee analysis/security_issues.txt || true

# 4. Type checking
echo ""
echo "4️⃣  Running type checks..."
mypy src/ --ignore-missing-imports 2>&1 | tee analysis/type_issues.txt || true

# 5. Complexity analysis
echo ""
echo "5️⃣  Analyzing code complexity..."
radon cc src/ backend_service_final.py 2>&1 | tee analysis/complexity.txt || true

echo ""
echo "✅ Analysis complete! Results in analysis/ directory"
