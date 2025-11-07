import json
import logging
import os
import sys

from src.ops.resolve_api import ResolveAPI

logger = logging.getLogger(__name__)


def resolve_cli():
    """CLI interface for Resolve integration"""
    if len(sys.argv) < 2:
        logger.info(
            "Usage: python -m examples.resolve_api_example <video_path> [cuts_file] [broll_file] [transcript_file]"
        )
        sys.exit(1)

    video_path = sys.argv[1]
    cuts_file = sys.argv[2] if len(sys.argv) > 2 else None
    broll_file = sys.argv[3] if len(sys.argv) > 3 else None
    transcript_file = sys.argv[4] if len(sys.argv) > 4 else None

    # Load data files
    cuts_data = None
    if cuts_file and os.path.exists(cuts_file):
        with open(cuts_file) as f:
            cuts_data = json.load(f)

    broll_data = None
    if broll_file and os.path.exists(broll_file):
        with open(broll_file) as f:
            broll_data = json.load(f)

    transcript_data = None
    if transcript_file and os.path.exists(transcript_file):
        with open(transcript_file) as f:
            transcript_data = json.load(f)

    # Create timeline
    resolve_api = ResolveAPI()
    timeline_data, success = resolve_api.create_timeline(
        video_path, cuts_data, broll_data, transcript_data
    )

    if success:
        logger.info("Timeline creation successful:")
        logger.info(f"  Method: {timeline_data.get('method', 'unknown')}")
        if "file_path" in timeline_data:
            logger.info(f"  Output file: {timeline_data['file_path']}")
        if "clips_added" in timeline_data:
            logger.info(f"  Clips added: {timeline_data['clips_added']}")
    else:
        logger.error(f"Timeline creation failed: {timeline_data.get('error', 'Unknown error')}")


if __name__ == "__main__":
    resolve_cli()
