import tempfile
from pathlib import Path

import cv2
import numpy as np

from src.color.lut_manager import LUTManager

if __name__ == "__main__":
    # Initialize manager
    temp_dir = Path(tempfile.gettempdir())
    manager = LUTManager(str(temp_dir / "luts"))

    # Create test image
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(test_image, (100, 100), (540, 380), (100, 150, 200), -1)

    # Apply LUT
    result = manager.apply_lut(test_image, "Bleach_Bypass", intensity=0.8)

    # Chain multiple LUTs
    lut_chain = ["Contrast_S_Curve", "Cross_Process"]
    chained = manager.chain_luts(test_image, lut_chain)

    # Export LUT
    manager.export_lut("Film_Kodak_2383", str(temp_dir / "kodak.cube"))

    print(f"✅ LUT Manager ready with {len(manager.luts)} LUTs loaded")
