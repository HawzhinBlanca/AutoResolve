import json
import logging
import os
import sys

from src.broll.selector import BrollSelector

logger = logging.getLogger(__name__)


def selector_cli():
    """CLI interface for B-roll selection"""
    if len(sys.argv) < 2:
        logger.info(
            "Usage: python -m examples.broll_selector_example <video_path> [transcript_file] [output_path]"
        )
        sys.exit(1)

    video_path = sys.argv[1]
    transcript_file = sys.argv[2] if len(sys.argv) > 2 else None
    output_path = sys.argv[3] if len(sys.argv) > 3 else "artifacts/broll/select.json"

    # Load transcript if provided
    transcript_data = None
    if transcript_file and os.path.exists(transcript_file):
        with open(transcript_file) as f:
            transcript_data = json.load(f)

    # Select B-roll
    selector = BrollSelector()
    selection_data, metrics = selector.select_broll(video_path, transcript_data, output_path)

    if "error" in selection_data:
        logger.error(f"B-roll selection failed: {selection_data['error']}")
    else:
        logger.info("B-roll selection complete:")
        logger.info(f"  Processing time: {metrics['processing_time_s']:.1f}s")
        logger.info(f"  Total queries: {metrics['total_queries']}")
        logger.info(f"  Successful matches: {metrics['successful_matches']}")
        logger.info(f"  Top-3 match rate: {metrics['top3_match_rate']:.3f}")
        logger.info(
            f"  Meets requirement (≥{selector.min_match_rate}): {metrics['meets_requirement']}"
        )
        logger.info(f"  Selections made: {metrics['selections_made']}")
        logger.info(f"  Output: {output_path}")


if __name__ == "__main__":
    selector_cli()
