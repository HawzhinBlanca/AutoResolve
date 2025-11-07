#!/bin/bash
# Documentation Cleanup Script
# Removes duplicate, outdated, and unnecessary .md files

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "📚 Documentation Cleanup"
echo "======================="
echo ""

# Color codes
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

DRY_RUN=${DRY_RUN:-true}

if [ "$DRY_RUN" = "true" ]; then
    echo -e "${YELLOW}🔍 DRY RUN MODE - No files will be deleted${NC}"
    echo "To actually delete files, run: DRY_RUN=false $0"
    echo ""
fi

cd "$PROJECT_ROOT"

echo "📊 Current Documentation:"
echo "------------------------"
find . -name "*.md" -type f | grep -v node_modules | grep -v venv | wc -l | xargs echo "Total .md files:"
echo ""

# Category 1: KEEP - Essential Documentation
echo "✅ KEEPING - Essential Documentation"
echo "===================================="
KEEP_DOCS=(
    "README.md"
    "AUTORESOLVE_V5_ARCHITECTURE.md"
    "DEPLOYMENT_GUIDE.md"
    "QUICK_START_V5.md"
    "deployment/nginx-https-config.md"
    "docs/API.md"
    "docs/AGENTS.md"
    "docs/SMART_FEATURES.md"
    "docs/guides/TESTING_GUIDE.md"
    "docs/guides/BENCHMARK_GUIDE.md"
    "docs/guides/CI_CD_INTEGRATION_GUIDE.md"
)

for doc in "${KEEP_DOCS[@]}"; do
    if [ -f "$doc" ]; then
        echo "  ✓ $doc"
    fi
done
echo ""

# Category 2: DELETE - Duplicate/Redundant Reports
echo "🗑️  REMOVING - Duplicate Status Reports"
echo "======================================="
DELETE_DOCS=(
    # Root level duplicates
    "CODE_AUTHENTICITY_AUDIT_REPORT.md"
    "CODE_AUTHENTICITY_FIXES_COMPLETE.md"
    "PRODUCTION_FIXES_COMPLETE.md"
    "PRODUCTION_READINESS_AUDIT_REPORT.md"
    "PRODUCTION_READINESS_COMPLETE.md"
    "PRODUCTION_READY_SUMMARY.md"
    "HARDENING_COMPLETE.md"
    "HARDENING_COMPLETE_SUMMARY.md"
    "HARDENING_FINAL_REPORT.md"
    "HARDENING_IMPLEMENTATION_SUMMARY.md"
    "HARDENING_POLISHING_PLAN.md"
    "TEST_COVERAGE_REPORT.md"

    # Duplicate in docs/audits (keep the audits version)
    "docs/audits/CODE_AUTHENTICITY_AUDIT_REPORT.md"
    "docs/audits/PRODUCTION_READINESS_AUDIT.md"

    # Old planning docs
    "docs/planning/E2E_IMPROVEMENT_PLAN.md"
    "docs/planning/IMPLEMENTATION_MASTER_PLAN.md"
    "docs/planning/PRO_IMPROVEMENTS_ROADMAP.md"

    # Old status docs
    "docs/status/TEST_CI_STRATEGY.md"
    "docs/status/TEST_COVERAGE_QUALITY_ANALYSIS.md"
    "docs/status/TEST_IMPROVEMENTS_PLAN.md"

    # Old guides (redundant with TESTING_GUIDE.md)
    "docs/guides/CI_TEST_GUIDE.md"

    # Temporary files
    "FRONTEND_FIXES.md"
    "TRANSCRIPTION_IMPROVEMENTS.md"
    "CLEANUP_GUIDE.md"

    # Proof pack (archive)
    "proof_pack/run_log.md"

    # Compliance report (keep in audits)
    "artifacts/FINAL_COMPLIANCE_REPORT.md"
)

for doc in "${DELETE_DOCS[@]}"; do
    if [ -f "$doc" ]; then
        echo "  • $doc"
        if [ "$DRY_RUN" = "false" ]; then
            rm "$doc"
            echo -e "    ${GREEN}✓ Deleted${NC}"
        else
            echo "    → Would delete"
        fi
    fi
done
echo ""

# Category 3: ARCHIVE - Historical but useful
echo "📦 ARCHIVING - Historical Documentation"
echo "======================================"
ARCHIVE_DIR="docs/archive"
if [ "$DRY_RUN" = "false" ]; then
    mkdir -p "$ARCHIVE_DIR"
fi

ARCHIVE_DOCS=(
    "RESOLVE_API_COMPLETE_VERIFIED.md"
    "QUICK_DEPLOY.md"
    "END_USER_DESCRIPTION.md"
    "GUI_README.md"
    "PERSONAL_USE_README.md"
    "docs/CLAUDE.md"
    "docs/GEMINI.md"
    "docs/SECURITY_FIXES_APPLIED.md"
    "docs/accessibility_audit.md"
    "docs/dependency_management.md"
    "docs/history/CLEANUP_PHASE1_COMPLETE.md"
    "docs/status/REFACTORING_SUMMARY.md"
    "docs/status/RESOLVE_API_IMPLEMENTATION_COMPLETE.md"
)

for doc in "${ARCHIVE_DOCS[@]}"; do
    if [ -f "$doc" ]; then
        basename_doc=$(basename "$doc")
        echo "  • $doc → docs/archive/$basename_doc"
        if [ "$DRY_RUN" = "false" ]; then
            mv "$doc" "$ARCHIVE_DIR/"
            echo -e "    ${GREEN}✓ Archived${NC}"
        else
            echo "    → Would archive"
        fi
    fi
done
echo ""

# Category 4: CONSOLIDATE - Keep best version
echo "📝 CONSOLIDATING - Keeping Best Version"
echo "======================================="
echo "  ✓ Keeping: CLEANUP_COMPLETE.md (final summary)"
echo "  ✓ Keeping: O1_*.md in docs/audits/ (optimization analysis)"
echo "  ✓ Keeping: LEGAL_COMPLIANCE_AUDIT_REPORT.md (compliance)"
echo "  ✓ Keeping: APP_RATING.md (quality metrics)"
echo ""

# Summary
echo "📊 Summary"
echo "=========="
echo ""
if [ "$DRY_RUN" = "true" ]; then
    echo -e "${YELLOW}DRY RUN - No changes made${NC}"
    echo ""
    echo "Would remove: ${#DELETE_DOCS[@]} duplicate/old docs"
    echo "Would archive: ${#ARCHIVE_DOCS[@]} historical docs"
    echo "Would keep: ${#KEEP_DOCS[@]} essential docs + recent reports"
    echo ""
    echo -e "To execute: ${GREEN}DRY_RUN=false $0${NC}"
else
    echo -e "${GREEN}✓ Cleanup complete!${NC}"
    echo ""
    echo "Removed: ${#DELETE_DOCS[@]} duplicate/old docs"
    echo "Archived: ${#ARCHIVE_DOCS[@]} historical docs"
    echo "Kept: ${#KEEP_DOCS[@]} essential docs + recent reports"
    echo ""
    echo "Remaining documentation:"
    find . -name "*.md" -type f | grep -v node_modules | grep -v venv | wc -l | xargs echo "  Total .md files:"
fi

echo ""
echo "📁 Final Structure:"
echo "==================="
echo "Root level:"
echo "  • README.md (main)"
echo "  • AUTORESOLVE_V5_ARCHITECTURE.md"
echo "  • DEPLOYMENT_GUIDE.md"
echo "  • QUICK_START_V5.md"
echo "  • CLEANUP_COMPLETE.md"
echo ""
echo "docs/:"
echo "  • API.md, AGENTS.md, SMART_FEATURES.md"
echo ""
echo "docs/audits/:"
echo "  • O1_*.md (5 optimization docs)"
echo "  • LEGAL_COMPLIANCE_AUDIT_REPORT.md"
echo "  • APP_RATING.md"
echo ""
echo "docs/guides/:"
echo "  • TESTING_GUIDE.md"
echo "  • BENCHMARK_GUIDE.md"
echo "  • CI_CD_INTEGRATION_GUIDE.md"
echo ""
echo "docs/archive/:"
echo "  • Historical documentation"
echo ""
echo "✅ Documentation now clean and organized!"
