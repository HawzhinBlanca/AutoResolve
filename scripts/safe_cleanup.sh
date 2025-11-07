#!/bin/bash
# Safe Cleanup Script for AutoResolve V5
# Date: 2025-11-07
# Purpose: Remove unnecessary files safely

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "🧹 AutoResolve V5 - Safe Cleanup Script"
echo "========================================"
echo ""

# Color codes
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Dry run mode
DRY_RUN=${DRY_RUN:-true}

if [ "$DRY_RUN" = "true" ]; then
    echo -e "${YELLOW}🔍 DRY RUN MODE - No files will be deleted${NC}"
    echo "To actually delete files, run: DRY_RUN=false $0"
    echo ""
fi

# Function to safely remove with confirmation
safe_remove() {
    local path="$1"
    local description="$2"
    local size=$(du -sh "$path" 2>/dev/null | cut -f1 || echo "unknown")

    if [ -e "$path" ]; then
        echo -e "${GREEN}✓${NC} Found: $description ($size)"
        if [ "$DRY_RUN" = "false" ]; then
            rm -rf "$path"
            echo "  → Deleted"
        else
            echo "  → Would delete"
        fi
    fi
}

# Function to count items
count_items() {
    local pattern="$1"
    find "$PROJECT_ROOT" -name "$pattern" 2>/dev/null | wc -l | tr -d ' '
}

echo "📊 Current Disk Usage:"
echo "-------------------"
du -sh "$PROJECT_ROOT/uploads" "$PROJECT_ROOT/artifacts" "$PROJECT_ROOT/exports" 2>/dev/null || echo "No temp directories"
echo ""

echo "🗑️  Cleanup Categories:"
echo "====================="
echo ""

# Category 1: Python Cache Files
echo "1️⃣  Python Cache Files (__pycache__, *.pyc)"
echo "   Found: $(count_items '__pycache__') directories"
if [ "$DRY_RUN" = "false" ]; then
    find "$PROJECT_ROOT" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    find "$PROJECT_ROOT" -name "*.pyc" -delete 2>/dev/null || true
    echo -e "   ${GREEN}✓ Cleaned${NC}"
else
    echo "   → Would clean"
fi
echo ""

# Category 2: Log Files
echo "2️⃣  Log Files (*.log)"
echo "   Found: $(count_items '*.log') files"
if [ "$DRY_RUN" = "false" ]; then
    find "$PROJECT_ROOT" -name "*.log" -type f -delete 2>/dev/null || true
    echo -e "   ${GREEN}✓ Cleaned${NC}"
else
    echo "   → Would clean"
fi
echo ""

# Category 3: macOS Files
echo "3️⃣  macOS System Files (.DS_Store)"
echo "   Found: $(count_items '.DS_Store') files"
if [ "$DRY_RUN" = "false" ]; then
    find "$PROJECT_ROOT" -name ".DS_Store" -delete 2>/dev/null || true
    echo -e "   ${GREEN}✓ Cleaned${NC}"
else
    echo "   → Would clean"
fi
echo ""

# Category 4: Test Artifacts
echo "4️⃣  Test Artifacts (.pytest_cache)"
if [ -d "$PROJECT_ROOT/.pytest_cache" ]; then
    safe_remove "$PROJECT_ROOT/.pytest_cache" "pytest cache"
else
    echo "   → Not found (already clean)"
fi
if [ -d "$PROJECT_ROOT/.coverage" ]; then
    safe_remove "$PROJECT_ROOT/.coverage" "coverage data"
else
    echo "   → Coverage data not found"
fi
echo ""

# Category 5: Temporary Status Docs
echo "5️⃣  Temporary Status Documents"
echo "   These are outdated progress tracking docs:"
echo ""

TEMP_DOCS=(
    "docs/history/PHASE1_TESTS_COMPLETE.md"
    "docs/history/PHASE2_PROGRESS.md"
    "docs/history/PHASE3_PROGRESS.md"
    "docs/history/TEST_COVERAGE_EXECUTION_PLAN.md"
    "docs/status/TEST_COVERAGE_FIXES_STATUS.md"
    "docs/status/TEST_QUALITY_IMPROVEMENTS_COMPLETE.md"
    "docs/status/TEST_CLEANUP_COMPLETE.md"
    "docs/status/CLEANUP_COMPLETE_SUMMARY.md"
    "docs/status/PROJECT_CLEANUP_ANALYSIS.md"
    "docs/status/FINAL_CLEANUP_REPORT.md"
    "docs/audits/PRODUCTION_FIXES_COMPLETE.md"
    "docs/audits/PRODUCTION_READINESS_FINAL_STATUS.md"
    "docs/audits/ERROR_HANDLING_STANDARDIZATION_COMPLETE.md"
)

for doc in "${TEMP_DOCS[@]}"; do
    if [ -f "$PROJECT_ROOT/$doc" ]; then
        echo "   • $doc"
        if [ "$DRY_RUN" = "false" ]; then
            rm "$PROJECT_ROOT/$doc"
            echo -e "     ${GREEN}✓ Removed${NC}"
        else
            echo "     → Would remove"
        fi
    fi
done
echo ""

# Category 6: Old Documentation (SAFE - Archive instead of delete)
echo "6️⃣  Archiving Old Documentation"
ARCHIVE_DIR="$PROJECT_ROOT/docs/archive"
if [ "$DRY_RUN" = "false" ]; then
    mkdir -p "$ARCHIVE_DIR"
fi

OLD_DOCS=(
    "CI_TEST_GUIDE.md"
    "CLAUDE.md"
    "E2E_IMPROVEMENT_PLAN.md"
    "EXECUTION_STATUS.md"
    "FINAL_COVERAGE_SUMMARY.md"
    "GEMINI.md"
    "NEXT_STEPS.md"
    "PHASE1_PROGRESS.md"
    "SMART_FEATURES.md"
    "TESTING_GUIDE.md"
    "TESTING_STANDARDS.md"
    "TEST_CI_STRATEGY.md"
)

for doc in "${OLD_DOCS[@]}"; do
    if [ -f "$PROJECT_ROOT/$doc" ]; then
        echo "   • $doc"
        if [ "$DRY_RUN" = "false" ]; then
            mv "$PROJECT_ROOT/$doc" "$ARCHIVE_DIR/"
            echo -e "     ${GREEN}✓ Archived${NC}"
        else
            echo "     → Would archive to docs/archive/"
        fi
    fi
done
echo ""

# Category 7: Duplicate Analysis Files
echo "7️⃣  Duplicate Analysis Files (keeping most recent)"
ANALYSIS_DIR="$PROJECT_ROOT/analysis"
if [ -d "$ANALYSIS_DIR" ]; then
    echo "   Current files:"
    ls -lh "$ANALYSIS_DIR"/*.txt 2>/dev/null || echo "   → No .txt files"
    echo ""
    echo "   ℹ️  Manual review recommended - check if duplicates exist"
else
    echo "   → Analysis directory not found"
fi
echo ""

# Category 8: Upload Directory (CAUTION - User data)
echo "8️⃣  Upload Directory (1.1GB)"
echo "   ⚠️  ${RED}CAUTION${NC}: Contains user-uploaded videos"
echo "   Current size: $(du -sh "$PROJECT_ROOT/uploads" 2>/dev/null | cut -f1)"
echo ""
echo "   ${YELLOW}NOT automatically cleaned${NC} - review manually:"
echo "   ls -lht $PROJECT_ROOT/uploads/ | head -20"
echo ""
echo "   To clean old uploads (>7 days):"
echo "   find $PROJECT_ROOT/uploads -type f -mtime +7 -delete"
echo ""

# Category 9: Artifacts Cache
echo "9️⃣  Artifacts Cache (30MB)"
echo "   Contains: embeddings, model cache"
echo "   Current size: $(du -sh "$PROJECT_ROOT/artifacts" 2>/dev/null | cut -f1)"
echo ""
echo "   ${YELLOW}NOT automatically cleaned${NC} - these speed up processing"
echo "   To clean if needed:"
echo "   rm -rf $PROJECT_ROOT/artifacts/cache/*"
echo ""

# Category 10: Git Cleanup
echo "🔟 Git Repository Cleanup"
echo "   Checking for untracked files..."
UNTRACKED=$(git status --porcelain 2>/dev/null | grep "^??" | wc -l | tr -d ' ')
echo "   Found: $UNTRACKED untracked files"
echo ""
if [ "$UNTRACKED" -gt 0 ]; then
    echo "   To see untracked files: git status"
    echo "   To clean: git clean -n  (dry run)"
    echo "            git clean -f  (actual clean)"
fi
echo ""

# Summary
echo "📈 Cleanup Summary:"
echo "=================="
if [ "$DRY_RUN" = "true" ]; then
    echo -e "${YELLOW}This was a DRY RUN - no files were deleted${NC}"
    echo ""
    echo "What would be cleaned:"
    echo "  • Python cache: ~$(count_items '__pycache__') directories"
    echo "  • Log files: ~$(count_items '*.log') files"
    echo "  • macOS files: ~$(count_items '.DS_Store') files"
    echo "  • Status docs: ~${#TEMP_DOCS[@]} files"
    echo "  • Old docs: ~${#OLD_DOCS[@]} files (archived)"
    echo ""
    echo "To actually perform cleanup:"
    echo -e "  ${GREEN}DRY_RUN=false $0${NC}"
else
    echo -e "${GREEN}✓ Cleanup complete!${NC}"
    echo ""
    echo "Cleaned:"
    echo "  • Python cache files"
    echo "  • Log files"
    echo "  • macOS system files"
    echo "  • Temporary documentation"
    echo ""
    echo "Space freed: ~$(du -sh "$PROJECT_ROOT" 2>/dev/null | cut -f1)"
fi

echo ""
echo "⚠️  Manual Review Needed:"
echo "  • Uploads: $PROJECT_ROOT/uploads (1.1GB)"
echo "  • Artifacts: $PROJECT_ROOT/artifacts (30MB)"
echo ""
echo "✅ Safe to delete: Python cache, logs, .DS_Store"
echo "⚠️  Review first: uploads, artifacts"
echo "🔒 Keep: source code, configs, active docs"
echo ""

if [ "$DRY_RUN" = "true" ]; then
    echo -e "${YELLOW}Run with DRY_RUN=false to actually clean${NC}"
fi
