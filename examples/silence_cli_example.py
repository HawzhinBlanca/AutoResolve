import logging
import sys

from src.ops.silence import SilenceRemover

logger = logging.getLogger(__name__)


def silence_cli():
    if len(sys.argv) < 2:
        logger.info("Usage: python -m examples.silence_cli_example <video_path> [output_path]")
        sys.exit(1)

    video_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "artifacts/cuts.json"

    remover = SilenceRemover()
    cuts_data, metrics = remover.remove_silence(video_path, output_path)

    logger.info(
        "Silence removal complete: segments=%d compression=%.2f",
        metrics["segments_found"],
        metrics["compression_ratio"],
    )


if __name__ == "__main__":
    silence_cli()
