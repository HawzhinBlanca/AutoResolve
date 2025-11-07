import tempfile
from pathlib import Path

from src.motion.tracker import MotionTrackingSystem, StabilizationMode, TrackingMethod

if __name__ == "__main__":
    # Initialize system
    tracker = MotionTrackingSystem()

    # Create temporary output paths
    temp_dir = Path(tempfile.gettempdir())
    tracking_output = str(temp_dir / "tracking_data.json")
    stabilized_output = str(temp_dir / "stabilized_output.mp4")

    # Track object
    motion_path = tracker.track_object(
        "/Users/hawzhin/Videos/test_30s.mp4",
        roi=(100, 100, 200, 200),  # x, y, width, height
        method=TrackingMethod.OPTICAL_FLOW,
        output_path=tracking_output,
    )

    print(f"✅ Tracked {len(motion_path.points)} points")

    # Stabilize video
    success = tracker.stabilize_video(
        "/Users/hawzhin/Videos/test_30s.mp4",
        stabilized_output,
        mode=StabilizationMode.SMOOTH,
    )

    if success:
        print("✅ Video stabilized successfully")
