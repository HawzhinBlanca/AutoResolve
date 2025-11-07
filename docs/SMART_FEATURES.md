# AutoResolve v4.0 - Smart Features Guide

Complete guide to the 6 professional-grade smart features added in AutoResolve v4.0.

**⚠️ IMPORTANT - API Limitations (Updated 2025-11-07)**

All DaVinci Resolve integration features now use **ONLY real API methods** verified against the official Resolve 20.2.2 Python API. The following features are **NOT supported** by Resolve's API and have been removed:

- ❌ **Direct Transition Application** - Transitions must be added manually in Resolve
- ❌ **Text Overlays via API** - Use Resolve's Fusion/Titles page manually
- ❌ **Complex Color Grading** - Limited to LUT/CDL application only
- ❌ **Audio Effects** - Limited to Fairlight presets only
- ❌ **Motion Tracking** - Requires manual Fusion page work
- ❌ **Speed Ramping** - Limited API support

See `RESOLVE_API_AUDIT.md` for complete documentation of supported vs unsupported features.

---

## Table of Contents

1. [Full Resolve Remote Control](#1-full-resolve-remote-control)
2. [Transcript-Driven Editing](#2-transcript-driven-editing)
3. [Music Beat Sync](#3-music-beat-sync)
4. [Smart Face Framing](#4-smart-face-framing)
5. [Smart Chapter Generation](#5-smart-chapter-generation)
6. [Multi-Cam Sync](#6-multi-cam-sync)
7. [Installation](#installation)
8. [Configuration](#configuration)

---

## 1. Full Resolve Remote Control

**Location**: `src/resolve/resolve_remote.py`

Professional remote control interface for DaVinci Resolve via Python API. Provides complete timeline manipulation, clip management, marker creation, and render control.

### Features

- ✅ Automatic connection with retry logic
- ✅ Timeline creation with custom resolution/framerate
- ✅ Clip import and timeline placement
- ✅ Marker creation (colored markers with notes)
- ✅ Render queue management
- ✅ Real-time render progress monitoring
- ✅ Context manager support

### Usage Example

```python
from src.resolve.resolve_remote import ResolveRemote, ResolveClip, ResolveMarker

# Connect to Resolve
with ResolveRemote() as remote:
    print(f"Connected to Resolve {remote.get_version()}")

    # Create timeline
    timeline = remote.create_timeline(
        name="My Edit",
        frame_rate=30.0,
        resolution=(1920, 1080)
    )

    # Add clip
    clip = ResolveClip(
        media_path="/path/to/video.mp4",
        start_frame=0,
        end_frame=300,
        track_index=1
    )
    remote.add_clip(timeline, clip)

    # Add marker
    marker = ResolveMarker(
        frame=150,
        color="Blue",
        name="Key Moment",
        note="Important scene"
    )
    remote.add_marker(timeline, marker)

    # Setup render
    remote.set_render_settings(format="mp4", codec="H264")
    remote.start_render()
```

### Prerequisites

- DaVinci Resolve 18+ installed
- Scripting enabled in Resolve: **Preferences > System > General > External scripting using**
- Resolve Python API accessible

---

## 2. Transcript-Driven Editing

**Location**: `src/director/transcript_director.py`

AI-powered content analysis from speech transcripts. Identifies key moments, detects filler words, and suggests intelligent cuts based on content quality.

### Features

- ✅ Question detection (high engagement points)
- ✅ Emphasis keyword recognition
- ✅ Filler word detection (um, uh, like, you know)
- ✅ Pause detection
- ✅ Color-coded timeline markers
- ✅ Smart cut suggestions
- ✅ Engagement quality scoring

### Usage Example

```python
from src.director.transcript_director import TranscriptDirector

# Sample transcript from Whisper or other ASR
transcript = {
    "segments": [
        {
            "text": "Welcome to this tutorial?",
            "t0": 0.0,
            "t1": 2.0,
            "confidence": 0.95
        },
        {
            "text": "The key point here is important.",
            "t0": 2.5,
            "t1": 5.0,
            "confidence": 0.92
        }
    ]
}

director = TranscriptDirector()

# Find key moments
moments = director.find_key_moments(transcript)
for moment in moments[:5]:
    print(f"[{moment.type}] {moment.time:.1f}s - importance: {moment.importance:.2f}")

# Generate markers for Resolve
markers = director.generate_markers(transcript)
# Green = questions, Yellow = emphasis, Red = filler

# Suggest cuts
cuts = director.suggest_cuts(transcript)
for cut in cuts:
    print(f"Cut at {cut['time']:.1f}s - {cut['reason']}")

# Analyze engagement
analysis = director.analyze_engagement(transcript)
print(f"Engagement score: {analysis['score']:.2f}/1.0")
print(f"Insights: {', '.join(analysis['insights'])}")
```

### Configuration

Customize detection in `src/config/features.py`:

```python
emphasis_keywords = ["important", "key point", "remember", "crucial"]
filler_words = ["um", "uh", "like", "you know", "sort of"]
min_confidence = 0.7
```

---

## 3. Music Beat Sync

**Location**: `src/audio/beat_detector.py`

Professional beat detection using librosa. Snap edit points to musical rhythm for polished, music-driven edits.

### Features

- ✅ Tempo detection (BPM)
- ✅ Beat tracking with strength analysis
- ✅ Bar position calculation (1, 2, 3, 4)
- ✅ Automatic cut snapping to beats
- ✅ Beat marker generation
- ✅ Downbeat detection (bar start)
- ✅ Tempo change analysis

### Usage Example

```python
from src.audio.beat_detector import BeatDetector

detector = BeatDetector()

# Detect beats in audio
analysis = detector.detect_beats("music.mp3")
print(f"Detected {analysis.total_beats} beats at {analysis.tempo:.1f} BPM")

# Snap cuts to nearest beats
cut_times = [10.3, 25.7, 48.2]
snapped_cuts = detector.snap_cuts_to_beats(cut_times, analysis)

for original, (orig, snapped) in zip(cut_times, snapped_cuts):
    print(f"{orig:.2f}s → {snapped:.2f}s")

# Generate beat markers (every 4 beats = every bar)
markers = detector.get_beat_markers(analysis, every_n_beats=4)

# Suggest cut points aligned with music
cuts = detector.suggest_cut_points(
    analysis,
    segment_length=4.0,
    prefer_downbeats=True
)
```

### Configuration

```python
snap_tolerance = 0.15  # seconds
min_tempo = 60.0       # BPM
max_tempo = 180.0      # BPM
```

### Requirements

```bash
pip install librosa
```

---

## 4. Smart Face Framing

**Location**: `src/ai/face_framing.py`

OpenCV-based face detection with intelligent reframing suggestions. Ensures faces are optimally framed using rule-of-thirds composition.

### Features

- ✅ DNN face detection (accurate)
- ✅ Haar Cascade fallback
- ✅ Framing quality analysis
- ✅ Zoom suggestions
- ✅ Position adjustment (rule of thirds)
- ✅ Direct Resolve transform application
- ✅ Batch video processing

### Usage Example

```python
from src.ai.face_framing import FaceFramer
import cv2

framer = FaceFramer()

# Analyze single frame
frame = cv2.imread("frame.jpg")
analysis = framer.analyze_framing(frame)

print(f"Faces detected: {len(analysis.faces)}")
print(f"Is optimal: {analysis.is_optimal}")
print(f"Quality score: {analysis.quality_score:.2f}/1.0")

# Get transform suggestion
if not analysis.is_optimal:
    transform = framer.suggest_transform(analysis)
    print(f"Zoom: {transform.zoom_x:.2f}x")
    print(f"Position: ({transform.position_x:.2f}, {transform.position_y:.2f})")

    # Apply to Resolve timeline
    framer.apply_to_resolve(timeline, clip_item, transform)

# Process entire video
analyses = framer.process_video_file("video.mp4")
needs_adjustment = sum(1 for a in analyses if not a.is_optimal)
print(f"{needs_adjustment}/{len(analyses)} frames need adjustment")
```

### Configuration

```python
min_face_size = 0.15      # 15% of frame
ideal_face_size = 0.25    # 25% of frame
max_zoom = 2.0            # Maximum zoom factor
confidence_threshold = 0.7
check_interval = 30       # Check every 30 frames
```

### Requirements

```bash
pip install opencv-python opencv-contrib-python
```

For best accuracy, download DNN models:
```bash
# Download to models/face_detector/
# https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector
```

---

## 5. Smart Chapter Generation

**Location**: `src/director/chapter_generator.py`

AI-powered chapter detection from transcript analysis. Creates YouTube-ready chapters with semantic topic detection.

### Features

- ✅ Topic change detection using embeddings
- ✅ Natural break detection (pauses, indicators)
- ✅ Automatic title generation
- ✅ YouTube timestamp formatting
- ✅ Keyword extraction
- ✅ Chapter validation (min/max length)
- ✅ Direct Resolve marker creation

### Usage Example

```python
from src.director.chapter_generator import ChapterGenerator

generator = ChapterGenerator()

# Generate chapters from transcript
timeline = generator.generate_chapters(
    transcript,
    video_duration=120.0,
    video_title="My Tutorial"
)

print(f"Generated {len(timeline.chapters)} chapters:")
for chapter in timeline.chapters:
    print(f"  {chapter.title} ({chapter.start_time:.0f}s - {chapter.end_time:.0f}s)")

# Format for YouTube description
youtube_text = timeline.format_youtube()
print(youtube_text)
# Output:
# My Tutorial
#
# 📑 Chapters:
# 00:00 - Introduction
# 00:35 - Main Content
# 01:25 - Advanced Topics
# 02:00 - Conclusion

# Add to Resolve timeline
generator.add_to_resolve(timeline, timeline.chapters)
```

### Configuration

```python
min_chapter_length = 30.0      # seconds
max_chapter_length = 600.0     # seconds
topic_overlap_threshold = 0.3  # Similarity threshold
youtube_format = True
```

### Requirements

For advanced topic detection:
```bash
pip install sentence-transformers
```

Fallback mode (simple heuristics) works without sentence-transformers.

---

## 6. Multi-Cam Sync

**Location**: `src/ops/multicam_sync.py`

Professional multi-camera synchronization using audio correlation. Precisely aligns multiple camera angles based on audio waveforms.

### Features

- ✅ Audio fingerprint extraction
- ✅ Cross-correlation sync calculation
- ✅ Sub-frame accuracy
- ✅ Confidence scoring
- ✅ Automatic timeline creation
- ✅ Sync marker placement
- ✅ Export/import sync data (JSON)

### Usage Example

```python
from src.ops.multicam_sync import MultiCamSync, CameraClip

syncer = MultiCamSync()

# Define camera clips
clips = [
    CameraClip("cam1.mp4", "Wide Shot"),
    CameraClip("cam2.mp4", "Medium Shot"),
    CameraClip("cam3.mp4", "Close Up")
]

# Sync clips (cam1 as reference)
result = syncer.sync_clips(clips, reference_index=0)

print(f"Sync confidence: {result.sync_confidence:.2f}")
print("Offsets:")
for clip in result.clips:
    print(f"  {clip.camera_name}: {clip.offset:+.3f}s")

# Create multi-cam timeline in Resolve
with ResolveRemote() as remote:
    timeline = syncer.create_multicam_timeline(
        result,
        remote,
        timeline_name="Multi-Cam Edit"
    )

# Export sync data for later use
sync_data = syncer.export_sync_data(result)
# Save to JSON...

# Import sync data
result = syncer.import_sync_data(sync_data)
```

### Configuration

```python
sync_method = "audio"          # or "timecode"
audio_sample_rate = 48000      # Hz
max_offset = 60.0              # seconds to search
sync_accuracy = 100            # samples
```

### Requirements

```bash
pip install scipy librosa
```

---

## Installation

### Core Dependencies

```bash
# Install all smart features dependencies
pip install librosa scipy opencv-python opencv-contrib-python sentence-transformers
```

### Individual Features

```bash
# Beat Sync only
pip install librosa

# Face Framing only
pip install opencv-python opencv-contrib-python

# Chapter Generation (advanced)
pip install sentence-transformers

# Multi-Cam Sync
pip install scipy librosa
```

### Resolve API Setup

1. Install DaVinci Resolve 18+
2. Enable scripting: **Preferences > System > General > External scripting using**
3. Verify Python API is accessible:

```python
# Test connection
from src.resolve.resolve_remote import ResolveRemote
remote = ResolveRemote()
if remote.connect():
    print(f"Connected to Resolve {remote.get_version()}")
```

---

## Configuration

All features are configured via `src/config/features.py`. Global configuration:

```python
from src.config.features import get_config

config = get_config()

# Feature flags
config.enable_resolve_control = True
config.enable_transcript_analysis = True
config.enable_beat_sync = True
config.enable_face_framing = True
config.enable_chapter_generation = True
config.enable_multicam_sync = True

# Performance
config.max_parallel_jobs = 4
config.cache_enabled = True
```

### Environment Variables

```bash
# Resolve connection
export RESOLVE_HOST=127.0.0.1
export RESOLVE_PORT=9000
export RESOLVE_API_KEY=your_key

# Feature flags
export ENABLE_RESOLVE_CONTROL=true
export ENABLE_BEAT_SYNC=true

# Performance
export MAX_PARALLEL_JOBS=4
export VERBOSE_LOGGING=false
```

---

## Example Workflows

### Workflow 1: Complete Auto-Edit with All Features

```python
from src.resolve.resolve_remote import ResolveRemote
from src.director.transcript_director import TranscriptDirector
from src.audio.beat_detector import BeatDetector
from src.director.chapter_generator import ChapterGenerator

# 1. Get transcript (from Whisper, etc.)
transcript = get_transcript("video.mp4")

# 2. Analyze content
director = TranscriptDirector()
moments = director.find_key_moments(transcript)
analysis = director.analyze_engagement(transcript)

# 3. Generate chapters
generator = ChapterGenerator()
chapters = generator.generate_chapters(transcript, video_duration=300.0)

# 4. Detect beats
detector = BeatDetector()
beats = detector.detect_beats("audio.mp3")

# 5. Apply to Resolve
with ResolveRemote() as remote:
    timeline = remote.create_timeline("AI Auto-Edit")

    # Add transcript markers
    markers = director.generate_markers(transcript)
    for marker in markers:
        remote.add_marker(timeline, marker)

    # Add chapter markers
    generator.add_to_resolve(timeline, chapters.chapters)

    # Add beat markers
    beat_markers = detector.get_beat_markers(beats, every_n_beats=4)
    for marker in beat_markers:
        remote.add_marker(timeline, marker)
```

### Workflow 2: Multi-Cam + Face Framing

```python
from src.ops.multicam_sync import MultiCamSync, CameraClip
from src.ai.face_framing import FaceFramer
from src.resolve.resolve_remote import ResolveRemote

# 1. Sync cameras
syncer = MultiCamSync()
clips = [
    CameraClip("wide.mp4", "Wide"),
    CameraClip("medium.mp4", "Medium"),
    CameraClip("closeup.mp4", "Close")
]
sync_result = syncer.sync_clips(clips)

# 2. Create timeline
with ResolveRemote() as remote:
    timeline = syncer.create_multicam_timeline(sync_result, remote)

    # 3. Analyze face framing for each angle
    framer = FaceFramer()
    for clip in clips:
        analyses = framer.process_video_file(clip.file_path)

        # Find best framed shots
        good_frames = [a for a in analyses if a.quality_score > 0.8]
        print(f"{clip.camera_name}: {len(good_frames)} well-framed shots")
```

---

## API Reference

See individual module docstrings for complete API documentation:

- `src/resolve/resolve_remote.py` - Full Resolve API
- `src/director/transcript_director.py` - Transcript analysis API
- `src/audio/beat_detector.py` - Beat detection API
- `src/ai/face_framing.py` - Face framing API
- `src/director/chapter_generator.py` - Chapter generation API
- `src/ops/multicam_sync.py` - Multi-cam sync API

---

## Troubleshooting

### Resolve Connection Issues

```python
# Check if Resolve is running
# Enable: Preferences > System > General > External scripting using

# Test connection
from src.resolve.resolve_remote import ResolveRemote
try:
    with ResolveRemote() as remote:
        print(f"✓ Connected to Resolve {remote.get_version()}")
except Exception as e:
    print(f"✗ Connection failed: {e}")
```

### Missing Dependencies

```bash
# Check what's installed
python -c "import librosa; print('librosa OK')"
python -c "import cv2; print('opencv OK')"
python -c "import scipy; print('scipy OK')"
python -c "import sentence_transformers; print('sentence-transformers OK')"

# Install missing
pip install librosa opencv-python scipy sentence-transformers
```

### Performance Issues

- Reduce `check_interval` for face framing (check fewer frames)
- Disable caching: `config.cache_enabled = False`
- Lower `max_parallel_jobs`
- Use smaller video segments for testing

---

## License

Part of AutoResolve v4.0 - Professional AI-powered video editing pipeline.

---

## Support

For issues, questions, or feature requests, see the main README.md or open an issue on GitHub.
