from pathlib import Path

from src.ai.scene_detector import detect_scenes_ai

if __name__ == "__main__":
    # Test scene detection
    test_video = "/Users/hawzhin/Videos/test_30s.mp4"
    if Path(test_video).exists():
        result = detect_scenes_ai(test_video, "scene_timeline.json")
        print(f"Detected {result['scenes']} scenes")
        print(f"Found {result['boundaries']} boundaries")
        print(f"Grouped into {result['clusters']} clusters")
