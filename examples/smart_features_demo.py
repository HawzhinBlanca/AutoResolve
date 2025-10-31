#!/usr/bin/env python3
"""
AutoResolve v4.0 - Smart Features Demo
Complete demonstration of all 6 smart features with real-world usage examples

Features demonstrated:
1. Full Resolve Remote Control
2. Transcript-Driven Editing
3. Music Beat Sync
4. Smart Face Framing
5. Smart Chapter Generation
6. Multi-Cam Sync
"""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ai.face_framing import FaceFramer
from src.audio.beat_detector import BeatDetector
from src.director.chapter_generator import ChapterGenerator
from src.director.transcript_director import TranscriptDirector
from src.ops.multicam_sync import CameraClip, MultiCamSync
from src.resolve.resolve_remote import ResolveClip, ResolveMarker, ResolveRemote

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def demo_resolve_remote():
    """
    Feature 1: Full Resolve Remote Control

    Demonstrates:
    - Connecting to DaVinci Resolve
    - Creating timelines
    - Adding clips and markers
    - Render control
    """
    logger.info("=" * 60)
    logger.info("FEATURE 1: Full Resolve Remote Control")
    logger.info("=" * 60)

    try:
        # Connect to Resolve
        with ResolveRemote() as remote:
            logger.info(f"Connected to DaVinci Resolve {remote.get_version()}")

            # Create new timeline
            timeline = remote.create_timeline(
                name="AutoResolve Demo",
                frame_rate=30.0,
                resolution=(1920, 1080),
            )
            logger.info(f"Created timeline: {timeline.GetName()}")

            # Get timeline info
            info = remote.get_timeline_info(timeline)
            logger.info(
                f"Timeline: {info.name} - " f"{info.width}x{info.height} @ {info.frame_rate}fps"
            )

            # Add markers
            markers = [
                ResolveMarker(frame=0, color="Green", name="Start", note="Beginning of video"),
                ResolveMarker(frame=900, color="Yellow", name="Key Point", note="Important moment"),
                ResolveMarker(frame=1800, color="Red", name="Cut Here", note="Suggested cut point"),
            ]

            for marker in markers:
                remote.add_marker(timeline, marker)
                logger.info(f"Added marker: {marker.name} at frame {marker.frame}")

            logger.info("✓ Resolve remote control demo complete")

    except Exception as e:
        logger.error(f"Resolve demo failed: {e}")
        logger.info("Make sure DaVinci Resolve is running and API is enabled")


def demo_transcript_director():
    """
    Feature 2: Transcript-Driven Editing

    Demonstrates:
    - Finding key moments in transcript
    - Generating timeline markers
    - Suggesting cuts
    - Analyzing engagement
    """
    logger.info("\n" + "=" * 60)
    logger.info("FEATURE 2: Transcript-Driven Editing")
    logger.info("=" * 60)

    # Sample transcript
    transcript = {
        "segments": [
            {"text": "Welcome to this tutorial?", "t0": 0.0, "t1": 2.0, "confidence": 0.95},
            {
                "text": "Today we're covering something really important.",
                "t0": 2.5,
                "t1": 5.0,
                "confidence": 0.92,
            },
            {
                "text": "Um, uh, like, you know, sort of, basically...",
                "t0": 5.5,
                "t1": 8.0,
                "confidence": 0.88,
            },
            {
                "text": "The key point here is absolutely crucial.",
                "t0": 11.5,
                "t1": 14.0,
                "confidence": 0.96,
            },
            {"text": "What do you think?", "t0": 14.5, "t1": 16.0, "confidence": 0.94},
        ]
    }

    director = TranscriptDirector()

    # Find key moments
    moments = director.find_key_moments(transcript)
    logger.info(f"\nFound {len(moments)} key moments:")
    for i, moment in enumerate(moments[:5], 1):  # Show top 5
        logger.info(
            f"  {i}. [{moment.type}] at {moment.time:.1f}s "
            f"(importance: {moment.importance:.2f})"
        )

    # Generate markers
    markers = director.generate_markers(transcript)
    logger.info(f"\nGenerated {len(markers)} timeline markers:")
    for marker in markers[:3]:  # Show first 3
        logger.info(f"  [{marker.color}] {marker.name} at {marker.time:.1f}s")

    # Suggest cuts
    cuts = director.suggest_cuts(transcript)
    if cuts:
        logger.info(f"\nSuggested {len(cuts)} potential cuts:")
        for cut in cuts:
            logger.info(f"  {cut['time']:.1f}s - {cut['reason']}")
    else:
        logger.info("\nNo cuts suggested (content quality is good)")

    # Analyze engagement
    analysis = director.analyze_engagement(transcript)
    logger.info(f"\nEngagement Analysis:")
    logger.info(f"  Score: {analysis['score']:.2f}/1.0")
    logger.info(f"  High-value moments: {analysis['high_value_moments']}")
    logger.info(f"  Low-value moments: {analysis['low_value_moments']}")
    logger.info(f"  Questions: {analysis['questions']}")
    logger.info(f"  Insights:")
    for insight in analysis["insights"]:
        logger.info(f"    - {insight}")

    logger.info("\n✓ Transcript director demo complete")


def demo_beat_sync():
    """
    Feature 3: Music Beat Sync

    Demonstrates:
    - Beat detection (requires audio file)
    - Snapping cuts to beats
    - Generating beat markers
    """
    logger.info("\n" + "=" * 60)
    logger.info("FEATURE 3: Music Beat Sync")
    logger.info("=" * 60)

    detector = BeatDetector()

    if not detector.is_available():
        logger.warning("Beat detection not available (librosa not installed)")
        logger.info("Install with: pip install librosa")
        return

    logger.info("Beat detector available")

    # Demo with mock beat analysis
    from src.audio.beat_detector import Beat, BeatAnalysis

    # Create mock beats
    beats = [
        Beat(time=i * 0.5, strength=0.8 + (i % 3) * 0.1, tempo=120.0, bar_position=(i % 4) + 1)
        for i in range(40)
    ]

    analysis = BeatAnalysis(
        beats=beats, tempo=120.0, tempo_confidence=0.95, total_beats=40, duration=20.0
    )

    logger.info(f"\nDetected {analysis.total_beats} beats at {analysis.tempo:.1f} BPM")

    # Test snapping cuts to beats
    original_cuts = [2.3, 5.7, 10.2, 15.6]
    snapped_cuts = detector.snap_cuts_to_beats(original_cuts, analysis)

    logger.info(f"\nSnapping cuts to beats:")
    for original, (orig, snapped) in zip(original_cuts, snapped_cuts):
        offset = abs(snapped - orig)
        logger.info(f"  {orig:.2f}s → {snapped:.2f}s (offset: {offset:.3f}s)")

    # Generate beat markers
    markers = detector.get_beat_markers(analysis, every_n_beats=4)
    logger.info(f"\nGenerated {len(markers)} beat markers (every 4 beats)")

    # Suggest cut points
    cuts = detector.suggest_cut_points(analysis, segment_length=4.0)
    logger.info(f"\nSuggested {len(cuts)} cut points aligned with beats:")
    for i, cut_time in enumerate(cuts[:5], 1):
        logger.info(f"  {i}. {cut_time:.2f}s")

    logger.info("\n✓ Beat sync demo complete")


def demo_face_framing():
    """
    Feature 4: Smart Face Framing

    Demonstrates:
    - Face detection availability
    - Framing analysis
    - Transform suggestions
    """
    logger.info("\n" + "=" * 60)
    logger.info("FEATURE 4: Smart Face Framing")
    logger.info("=" * 60)

    framer = FaceFramer()

    if not framer.is_available():
        logger.warning("Face framing not available (OpenCV not installed)")
        logger.info("Install with: pip install opencv-python opencv-contrib-python")
        return

    logger.info("Face framing available")

    # Demo with mock face analysis
    from src.ai.face_framing import Face, FramingAnalysis

    # Mock face detection
    mock_face = Face(
        x=400,
        y=200,
        width=300,
        height=400,
        confidence=0.95,
        center_x=0.45,  # Slightly off-center
        center_y=0.35,  # Too high in frame
        size_ratio=0.12,  # Too small (12% of frame)
    )

    analysis = FramingAnalysis(
        faces=[mock_face],
        is_optimal=False,
        needs_zoom=True,
        needs_reposition=True,
        recommended_zoom=1.4,
        recommended_position=(0.45, 0.35),
        quality_score=0.65,
    )

    logger.info(f"\nFraming Analysis:")
    logger.info(f"  Faces detected: {len(analysis.faces)}")
    logger.info(f"  Is optimal: {analysis.is_optimal}")
    logger.info(f"  Needs zoom: {analysis.needs_zoom}")
    logger.info(f"  Needs reposition: {analysis.needs_reposition}")
    logger.info(f"  Quality score: {analysis.quality_score:.2f}/1.0")

    # Generate transform
    transform = framer.suggest_transform(analysis)
    logger.info(f"\nSuggested Transform:")
    logger.info(f"  Zoom: {transform.zoom_x:.2f}x")
    logger.info(f"  Position: ({transform.position_x:.2f}, {transform.position_y:.2f})")

    logger.info("\n✓ Face framing demo complete")


def demo_chapter_generation():
    """
    Feature 5: Smart Chapter Generation

    Demonstrates:
    - Chapter generation from transcript
    - YouTube formatting
    - Topic detection
    """
    logger.info("\n" + "=" * 60)
    logger.info("FEATURE 5: Smart Chapter Generation")
    logger.info("=" * 60)

    generator = ChapterGenerator()

    # Sample transcript with clear topic changes
    transcript = {
        "segments": [
            {"text": "Welcome to this tutorial!", "t0": 0.0, "t1": 2.0},
            {"text": "First, let's cover the basics.", "t0": 2.0, "t1": 5.0},
            {"text": "Understanding the fundamentals is key.", "t0": 5.0, "t1": 8.0},
            {"text": "Now let's move on to advanced topics.", "t0": 35.0, "t1": 38.0},
            {"text": "This is where it gets interesting.", "t0": 38.0, "t1": 41.0},
            {"text": "Next, we'll discuss practical applications.", "t0": 75.0, "t1": 78.0},
            {"text": "Real-world examples are important.", "t0": 78.0, "t1": 81.0},
            {"text": "Finally, let's wrap up with conclusions.", "t0": 115.0, "t1": 118.0},
        ]
    }

    logger.info(f"Generating chapters from transcript...")

    timeline = generator.generate_chapters(
        transcript, video_duration=120.0, video_title="AutoResolve Tutorial"
    )

    logger.info(f"\nGenerated {len(timeline.chapters)} chapters:")
    for i, chapter in enumerate(timeline.chapters, 1):
        logger.info(
            f"  {i}. {chapter.title} "
            f"({chapter.start_time:.1f}s - {chapter.end_time:.1f}s, "
            f"duration: {chapter.duration:.1f}s)"
        )

    logger.info(f"\nYouTube-formatted chapters:")
    logger.info("-" * 40)
    print(timeline.format_youtube())
    logger.info("-" * 40)

    logger.info("\n✓ Chapter generation demo complete")


def demo_multicam_sync():
    """
    Feature 6: Multi-Cam Sync

    Demonstrates:
    - Multi-camera sync availability
    - Sync workflow
    - Timeline creation
    """
    logger.info("\n" + "=" * 60)
    logger.info("FEATURE 6: Multi-Cam Sync")
    logger.info("=" * 60)

    syncer = MultiCamSync()

    if not syncer.is_available():
        logger.warning("Multi-cam sync not available (scipy/librosa not installed)")
        logger.info("Install with: pip install scipy librosa")
        return

    logger.info("Multi-cam sync available")

    # Demo with mock camera clips
    clips = [
        CameraClip(file_path="camera1.mp4", camera_name="Camera 1", offset=0.0, duration=60.0),
        CameraClip(file_path="camera2.mp4", camera_name="Camera 2", offset=0.5, duration=60.5),
        CameraClip(file_path="camera3.mp4", camera_name="Camera 3", offset=-0.3, duration=59.7),
    ]

    logger.info(f"\nMock multi-cam sync with {len(clips)} cameras:")

    from src.ops.multicam_sync import SyncResult

    # Mock sync result
    result = SyncResult(
        clips=clips,
        reference_clip=clips[0],
        sync_confidence=0.92,
        total_duration=60.5,
        sample_rate=48000,
    )

    logger.info(f"\nSync Results:")
    logger.info(f"  Reference: {result.reference_clip.camera_name}")
    logger.info(f"  Confidence: {result.sync_confidence:.2f}")
    logger.info(f"  Total duration: {result.total_duration:.1f}s")
    logger.info(f"\nCamera offsets:")
    for clip in result.clips:
        logger.info(f"  {clip.camera_name}: {clip.offset:+.3f}s")

    # Export sync data
    sync_data = syncer.export_sync_data(result)
    logger.info(f"\nExported sync data:")
    logger.info(f"  Reference camera: {sync_data['reference_camera']}")
    logger.info(f"  Cameras synced: {len(sync_data['cameras'])}")

    logger.info("\n✓ Multi-cam sync demo complete")


def main():
    """Run all feature demos"""
    logger.info("\n" + "=" * 60)
    logger.info("AutoResolve v4.0 - Smart Features Demo")
    logger.info("=" * 60)
    logger.info("Demonstrating all 6 smart features\n")

    # Run demos
    try:
        demo_resolve_remote()
    except Exception as e:
        logger.error(f"Resolve demo error: {e}")

    demo_transcript_director()
    demo_beat_sync()
    demo_face_framing()
    demo_chapter_generation()
    demo_multicam_sync()

    logger.info("\n" + "=" * 60)
    logger.info("All demos complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
