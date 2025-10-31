#!/usr/bin/env python3
"""
Automated script to fix all remaining code quality issues in backend_service_final.py
"""

import re
from pathlib import Path


def fix_backend():
    """Fix all issues in backend_service_final.py"""
    backend_file = Path("backend_service_final.py")

    if not backend_file.exists():
        print("❌ backend_service_final.py not found")
        return False

    content = backend_file.read_text()
    original_lines = content.split("\n")

    print("🔧 Fixing backend_service_final.py...")
    print()

    # Fix 1: Remove unused numpy import
    print("1. Removing unused 'import numpy as np'...")
    content = content.replace("import numpy as np\n", "")

    # Fix 2: Remove unused MoveClipRequest from import
    print("2. Removing unused 'MoveClipRequest' from imports...")
    content = re.sub(
        r"from src\.ops\.timeline_manager import timeline_manager, TimelineClip, TimePosition, MoveClipRequest",
        "from src.ops.timeline_manager import timeline_manager, TimelineClip, TimePosition",
        content,
    )

    # Fix 3: Fix bare except statements
    print("3. Fixing bare 'except:' statements...")
    lines = content.split("\n")
    for i, line in enumerate(lines):
        if re.match(r"^\s+except:\s*$", line):
            indent = len(line) - len(line.lstrip())
            lines[i] = " " * indent + "except Exception:  # pylint: disable=broad-except"
    content = "\n".join(lines)

    # Fix 4: Remove duplicate health_check at line 870
    print("4. Removing duplicate health_check endpoint...")
    lines = content.split("\n")

    # Find the duplicate health_check (around line 870)
    in_duplicate = False
    skip_lines = []
    for i in range(len(lines)):
        line = lines[i]

        # Start of duplicate (second @app.get("/health"))
        if i > 800 and '@app.get("/health")' in line:
            in_duplicate = True
            skip_lines.append(i)
        elif in_duplicate:
            # Continue skipping until we hit next decorator or empty line + next function
            if line.startswith("@app.") or (
                not line.strip() and i + 1 < len(lines) and lines[i + 1].startswith("@app.")
            ):
                in_duplicate = False
            else:
                skip_lines.append(i)

    lines = [line for i, line in enumerate(lines) if i not in skip_lines]
    content = "\n".join(lines)

    # Fix 5: Remove duplicate websocket_endpoint at line ~1393
    print("5. Removing duplicate websocket_endpoint...")
    lines = content.split("\n")

    in_duplicate = False
    skip_lines = []
    for i in range(len(lines)):
        line = lines[i]

        # Start of duplicate (second @app.websocket("/ws/status"))
        if i > 1300 and '@app.websocket("/ws/status")' in line:
            in_duplicate = True
            skip_lines.append(i)
        elif in_duplicate:
            # Continue skipping until next decorator or main guard
            if line.startswith("@app.") or 'if __name__ == "__main__"' in line:
                in_duplicate = False
            elif not line.strip():
                # Don't skip empty lines at the end
                continue
            else:
                skip_lines.append(i)

    lines = [line for i, line in enumerate(lines) if i not in skip_lines]
    content = "\n".join(lines)

    # Fix 6: Fix f-string without placeholders (line 339)
    print("6. Fixing f-string without placeholders...")
    content = re.sub(r'logger\.warning\(f"([^{]*)"\)', r'logger.warning("\1")', content)

    # Fix 7: Constants for MAX_FIELD_SIZE and MAX_REQUEST_SIZE
    print("7. Adding missing constants at top of file...")

    # Find the imports section and add constants
    lines = content.split("\n")
    insert_after = None
    for i, line in enumerate(lines):
        if line.startswith("logger = logging.getLogger"):
            insert_after = i
            break

    if insert_after:
        constants = [
            "",
            "# Security constants",
            "MAX_FIELD_SIZE = 50 * 1024  # 50KB per field",
            "MAX_REQUEST_SIZE = 500 * 1024  # 500KB total request",
        ]
        for j, const_line in enumerate(constants):
            lines.insert(insert_after + 1 + j, const_line)
        content = "\n".join(lines)

    # Write back
    backend_file.write_text(content)

    print()
    print("✅ All fixes applied!")
    print()

    # Show summary
    new_lines = content.split("\n")
    print(f"📊 Summary:")
    print(f"   Original lines: {len(original_lines)}")
    print(f"   New lines: {len(new_lines)}")
    print(f"   Lines removed: {len(original_lines) - len(new_lines)}")
    print()

    return True


if __name__ == "__main__":
    success = fix_backend()
    exit(0 if success else 1)
