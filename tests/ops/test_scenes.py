"""Tests for src/ops/scenes.py using synthetic video frames."""

from pathlib import Path

import numpy as np
import pytest

import src.ops.scenes as scenes


def test_detect_scenes_from_synthetic_video(tmp_path: Path):
    # Prepare synthetic frames: first second red, second second green.
    fps = 5
    height, width = 32, 32
    red_frame = np.full((height, width, 3), (0, 0, 255), dtype=np.uint8)
    green_frame = np.full((height, width, 3), (0, 255, 0), dtype=np.uint8)
    frames = [red_frame] * fps + [green_frame] * fps

    # Inject lightweight cv2 stub behaviour from the mocked module in conftest.
    cv2 = scenes.cv2  # MagicMock injected by test harness
    cv2.CAP_PROP_FPS = 5

    class StubVideoCapture:
        def __init__(self):
            self._idx = 0

        def isOpened(self):
            return True

        def read(self):
            if self._idx >= len(frames):
                return False, None
            frame = frames[self._idx]
            self._idx += 1
            return True, frame

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return fps
            return 0

        def release(self):
            return None

    cv2.VideoCapture.return_value = StubVideoCapture()
    cv2.COLOR_BGR2RGB = object()
    cv2.cvtColor.side_effect = lambda frame, _code: frame

    def fake_hist(images, channels, mask, bins, ranges):
        frame = images[0].astype(np.float32) / 255.0
        return np.histogramdd(frame.reshape(-1, 3), bins=(8, 8, 8), range=((0, 1),) * 3)[0]

    cv2.calcHist.side_effect = fake_hist
    cv2.normalize.side_effect = lambda hist, dst: hist / (np.linalg.norm(hist) + 1e-12)
    cv2.compareHist.side_effect = lambda h1, h2, method: float(np.sum(np.abs(h1 - h2)))
    cv2.HISTCMP_BHATTACHARYYA = 0

    video_path = tmp_path / "synthetic.avi"
    video_path.write_bytes(b"")  # Path only used for identification

    cuts = scenes.detect_scenes_from_video(str(video_path), threshold=0.05)

    assert len(cuts) == 1
    assert cuts[0] == pytest.approx(2.0, abs=0.2)
