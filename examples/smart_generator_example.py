import tempfile
from pathlib import Path

from src.thumbnails.smart_generator import SmartThumbnailGenerator, ThumbnailConfig, ThumbnailStyle

if __name__ == "__main__":
    # Initialize generator
    generator = SmartThumbnailGenerator()

    # Create temporary output paths
    temp_dir = Path(tempfile.gettempdir())
    output_thumbnails_dir = temp_dir / "thumbnails"
    output_contact_sheet = temp_dir / "contact_sheet.jpg"

    # Generate thumbnails
    config = ThumbnailConfig(
        style=ThumbnailStyle.YOUTUBE, text_overlay="AMAZING VIDEO", add_vignette=True
    )

    thumbnails = generator.generate_thumbnails(
        "/Users/hawzhin/Videos/test_30s.mp4", str(output_thumbnails_dir), count=3, config=config
    )

    print(f"✅ Generated {len(thumbnails)} thumbnails")

    # Generate contact sheet
    generator.generate_contact_sheet(
        "/Users/hawzhin/Videos/test_30s.mp4", str(output_contact_sheet)
    )

    print("✅ Generated contact sheet")
