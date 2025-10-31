#!/usr/bin/env python3
"""
Final fix for typing imports
"""

import re
from pathlib import Path


def fix_imports(file_path: Path):
    """Add back Dict and Any to imports"""
    content = file_path.read_text()
    original = content

    # Fix imports - add Dict and Any where needed
    lines = content.split("\n")
    for i, line in enumerate(lines):
        if "from typing import" in line and "Dict" not in line and "Any" not in line:
            # Add Dict and Any
            if line.endswith("\n"):
                lines[i] = line.replace("from typing import ", "from typing import Dict, Any, ")
            else:
                lines[i] = line.replace("from typing import ", "from typing import Dict, Any, ")

    content = "\n".join(lines)

    # Remove unused Optional if present
    content = re.sub(
        r"from typing import Dict, Any, Optional\n",
        "from typing import Dict, Any\n",
        content,
    )

    # Fix duplicate Dict, Any
    content = re.sub(
        r"from typing import Dict, Any, Dict, Any, ",
        "from typing import Dict, Any, ",
        content,
    )

    if content != original:
        file_path.write_text(content)
        print(f"✓ Fixed {file_path.name}")
        return True
    return False


def main():
    files = [
        "src/resolve/resolve_remote.py",
        "src/director/transcript_director.py",
        "src/audio/beat_detector.py",
        "src/ai/face_framing.py",
        "src/director/chapter_generator.py",
        "src/ops/multicam_sync.py",
    ]

    print("Fixing typing imports...")
    for file_path in files:
        path = Path(file_path)
        if path.exists():
            fix_imports(path)

    print("\n✓ All imports fixed!")


if __name__ == "__main__":
    main()
