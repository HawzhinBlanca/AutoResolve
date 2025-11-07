import argparse
import json
import logging
from pathlib import Path

from src.director.creative_director import analyze_footage, analyze_video, make_creative_decisions

logger = logging.getLogger(__name__)


def main():
    """Main entry point for creative director"""
    parser = argparse.ArgumentParser(description="Creative Director Analysis")
    parser.add_argument("--video", required=True, help="Video file path")
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()

    # Analyze video
    analysis = analyze_video(args.video)
    decisions = make_creative_decisions(analysis)
    print("\nCreative Decisions:")
    for decision in decisions:
        print(f"- {decision}")

    # Save results
    with open(args.out, "w") as f:
        json.dump(analysis, f, indent=2)

    logger.info(f"✓ Analysis saved to {args.out}")
    return 0


if __name__ == "__main__":
    """CLI entry point for director-analyze target"""
    parser = argparse.ArgumentParser(description="Analyze video with director modules")
    parser.add_argument("--video", required=True, help="Video file path")
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument("--modules", nargs="+", help="Modules to run")

    args = parser.parse_args()

    # Run analysis
    results = analyze_footage(args.video, modules=args.modules)

    # Save results
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    # Convert dataclasses to dicts for JSON serialization
    def make_serializable(obj):
        if hasattr(obj, "__dataclass_fields__"):
            return {k: make_serializable(v) for k, v in obj.__dict__.items()}
        elif isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (float, np.floating)) and np.isnan(obj):
            return None
        return obj

    serializable_results = make_serializable(results)

    with open(args.out, "w") as f:
        json.dump(serializable_results, f, indent=2)

    logger.info(f"Director analysis saved to {args.out}")
