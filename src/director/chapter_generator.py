"""
Smart Chapter Generation - AI-powered content segmentation
Professional chapter detection from transcript and content analysis

Analyzes video content to:
- Detect topic changes and natural breaks
- Generate YouTube-ready chapter timestamps
- Create descriptive chapter titles
- Add chapter markers to Resolve timeline
"""

import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import re

from src.config.features import get_config

logger = logging.getLogger(__name__)


@dataclass
class Chapter:
    """Represents a content chapter"""

    start_time: float  # Start time in seconds
    end_time: float  # End time in seconds
    title: str  # Chapter title
    description: Optional[str] = None  # Optional description
    keywords: List[str] = None  # Key topics in chapter
    importance: float = 0.5  # 0.0 to 1.0

    def __post_init__(self):
        if self.keywords is None:
            self.keywords = []

    @property
    def duration(self) -> float:
        """Chapter duration in seconds"""
        return self.end_time - self.start_time


@dataclass
class ChapterTimeline:
    """Complete chapter breakdown for video"""

    chapters: List[Chapter]
    total_duration: float
    video_title: Optional[str] = None

    def format_youtube(self) -> str:
        """
        Format chapters as YouTube description timestamps.

        Returns:
            Formatted string with timestamps
        """
        lines = []
        if self.video_title:
            lines.append(self.video_title)
            lines.append("")

        lines.append("📑 Chapters:")
        for chapter in self.chapters:
            timestamp = self._format_timestamp(chapter.start_time)
            lines.append(f"{timestamp} - {chapter.title}")

        return "\n".join(lines)

    def _format_timestamp(self, seconds: float) -> str:
        """Convert seconds to MM:SS or HH:MM:SS format"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)

        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"


class ChapterGenerationError(Exception):
    """Raised when chapter generation fails"""

    pass


class ChapterGenerator:
    """
    Professional chapter generation from content analysis.

    Uses transcript analysis and topic detection to create
    natural chapter breaks with descriptive titles.

    Example:
        >>> generator = ChapterGenerator()
        >>> transcript = {"segments": [...]}
        >>> timeline = generator.generate_chapters(transcript)
        >>> print(timeline.format_youtube())
    """

    def __init__(self, config=None):
        """
        Initialize chapter generator.

        Args:
            config: Optional ChapterConfig instance
        """
        self.config = config or get_config().chapter

        # Try to load sentence embeddings for topic detection
        self._embedder = None
        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Loaded sentence-transformers for topic detection")
        except ImportError:
            logger.warning(
                "sentence-transformers not available. "
                "Install with: pip install sentence-transformers"
            )

    def is_available(self) -> bool:
        """
        Check if advanced chapter generation is available.

        Returns:
            True if sentence-transformers is loaded
        """
        return self._embedder is not None

    def generate_chapters(
        self,
        transcript: Dict[str, Any],
        video_duration: Optional[float] = None,
        video_title: Optional[str] = None,
    ) -> ChapterTimeline:
        """
        Generate chapters from transcript.

        Args:
            transcript: Transcript dict with 'segments' list
            video_duration: Total video duration in seconds (auto-detect if None)
            video_title: Optional video title for formatted output

        Returns:
            ChapterTimeline with detected chapters

        Raises:
            ChapterGenerationError: If generation fails
        """
        if not transcript or "segments" not in transcript:
            raise ChapterGenerationError("Invalid transcript format")

        segments = transcript["segments"]
        if not segments:
            raise ChapterGenerationError("Empty transcript")

        # Detect video duration
        if video_duration is None:
            last_segment = max(segments, key=lambda s: s.get("t1", s.get("end", 0.0)))
            video_duration = last_segment.get("t1", last_segment.get("end", 0.0))

        logger.info(
            f"Generating chapters for {video_duration:.1f}s video "
            f"with {len(segments)} transcript segments"
        )

        # Detect topic changes
        if self.is_available():
            chapters = self._detect_chapters_with_embeddings(segments, video_duration)
        else:
            # Fallback: Use simple heuristics
            chapters = self._detect_chapters_simple(segments, video_duration)

        # Generate chapter titles
        for chapter in chapters:
            if not chapter.title or chapter.title.startswith("Chapter"):
                chapter.title = self._generate_title(chapter, segments)

        # Validate chapters
        chapters = self._validate_chapters(chapters, video_duration)

        timeline = ChapterTimeline(
            chapters=chapters,
            total_duration=video_duration,
            video_title=video_title,
        )

        logger.info(
            f"Generated {len(chapters)} chapters "
            f"(avg duration: {video_duration/len(chapters):.1f}s)"
        )

        return timeline

    def _detect_chapters_with_embeddings(
        self, segments: List[Dict[str, Any]], duration: float
    ) -> List[Chapter]:
        """
        Detect chapters using semantic embeddings.

        Args:
            segments: Transcript segments
            duration: Video duration

        Returns:
            List of Chapter objects
        """
        import numpy as np

        # Extract text from segments
        texts = [seg.get("text", "").strip() for seg in segments]
        times = [seg.get("t0", seg.get("start", 0.0)) for seg in segments]

        # Generate embeddings
        embeddings = self._embedder.encode(texts)

        # Calculate similarity between consecutive segments
        similarities = []
        for i in range(len(embeddings) - 1):
            # Cosine similarity
            sim = np.dot(embeddings[i], embeddings[i + 1]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1])
            )
            similarities.append(sim)

        # Find topic change points (low similarity)
        threshold = self.config.topic_overlap_threshold
        change_points = [0]  # Start with beginning

        for i, sim in enumerate(similarities):
            if sim < threshold:
                # Check if far enough from last chapter
                last_chapter_time = times[change_points[-1]]
                current_time = times[i + 1]

                if current_time - last_chapter_time >= self.config.min_chapter_length:
                    change_points.append(i + 1)

        # Create chapters from change points
        chapters = []
        for i, start_idx in enumerate(change_points):
            start_time = times[start_idx]

            # Determine end time
            if i + 1 < len(change_points):
                end_idx = change_points[i + 1]
                end_time = times[end_idx]
            else:
                end_time = duration

            # Skip if chapter is too short
            if end_time - start_time < self.config.min_chapter_length:
                continue

            # Collect text for this chapter
            chapter_texts = []
            for j in range(start_idx, min(start_idx + 10, len(texts))):
                if times[j] <= end_time:
                    chapter_texts.append(texts[j])

            chapters.append(
                Chapter(
                    start_time=start_time,
                    end_time=end_time,
                    title=f"Chapter {i+1}",
                    keywords=self._extract_keywords(" ".join(chapter_texts)),
                )
            )

        return chapters

    def _detect_chapters_simple(
        self, segments: List[Dict[str, Any]], duration: float
    ) -> List[Chapter]:
        """
        Detect chapters using simple heuristics.

        Args:
            segments: Transcript segments
            duration: Video duration

        Returns:
            List of Chapter objects
        """
        chapters = []
        current_start = 0.0

        # Look for natural breaks
        chapter_indicators = [
            "next",
            "now let's",
            "moving on",
            "first",
            "second",
            "third",
            "finally",
            "in conclusion",
            "to summarize",
            "chapter",
            "part",
            "section",
        ]

        for i, segment in enumerate(segments):
            text = segment.get("text", "").lower()
            time = segment.get("t0", segment.get("start", 0.0))

            # Check for chapter indicators
            has_indicator = any(indicator in text for indicator in chapter_indicators)

            # Check for long pause before this segment
            if i > 0:
                prev_end = segments[i - 1].get("t1", segments[i - 1].get("end", 0.0))
                pause = time - prev_end
            else:
                pause = 0.0

            # Create chapter if:
            # 1. Indicator found
            # 2. Long pause (>3 seconds)
            # 3. Minimum chapter length reached
            if (
                has_indicator or pause > 3.0
            ) and time - current_start >= self.config.min_chapter_length:
                chapters.append(
                    Chapter(
                        start_time=current_start,
                        end_time=time,
                        title=f"Chapter {len(chapters) + 1}",
                    )
                )
                current_start = time

        # Add final chapter
        if duration - current_start >= self.config.min_chapter_length:
            chapters.append(
                Chapter(
                    start_time=current_start,
                    end_time=duration,
                    title=f"Chapter {len(chapters) + 1}",
                )
            )

        # If no chapters found, create based on fixed intervals
        if not chapters:
            target_length = min(self.config.max_chapter_length, duration / 3)  # 3 chapters minimum
            current_time = 0.0

            while current_time < duration:
                end_time = min(current_time + target_length, duration)
                if end_time - current_time >= self.config.min_chapter_length:
                    chapters.append(
                        Chapter(
                            start_time=current_time,
                            end_time=end_time,
                            title=f"Chapter {len(chapters) + 1}",
                        )
                    )
                current_time = end_time

        return chapters

    def _generate_title(self, chapter: Chapter, segments: List[Dict[str, Any]]) -> str:
        """
        Generate descriptive title for chapter.

        Args:
            chapter: Chapter object
            segments: All transcript segments

        Returns:
            Generated title string
        """
        # Find segments in this chapter
        chapter_segments = [
            seg
            for seg in segments
            if chapter.start_time <= seg.get("t0", seg.get("start", 0.0)) <= chapter.end_time
        ]

        if not chapter_segments:
            return f"Chapter at {int(chapter.start_time)}s"

        # Combine first few segments
        text = " ".join(seg.get("text", "") for seg in chapter_segments[:5]).strip()

        # Extract title from text
        # Look for questions
        sentences = re.split(r"[.!?]+", text)
        for sentence in sentences:
            if "?" in sentence:
                title = sentence.strip().replace("?", "")
                if len(title) > 10:
                    return self._clean_title(title[:60])

        # Look for statements with key verbs
        key_verbs = ["how to", "what is", "why", "when", "where"]
        for sentence in sentences:
            sentence_lower = sentence.lower()
            if any(verb in sentence_lower for verb in key_verbs):
                return self._clean_title(sentence.strip()[:60])

        # Use keywords if available
        if chapter.keywords:
            return " & ".join(chapter.keywords[:3]).title()

        # Fallback: Use first sentence
        if sentences and sentences[0].strip():
            return self._clean_title(sentences[0].strip()[:60])

        return f"Chapter at {int(chapter.start_time)}s"

    def _clean_title(self, title: str) -> str:
        """Clean and format chapter title"""
        # Remove filler words
        fillers = [
            "um",
            "uh",
            "like",
            "you know",
            "sort of",
            "kind of",
            "basically",
        ]
        for filler in fillers:
            title = re.sub(r"\b" + re.escape(filler) + r"\b", "", title, flags=re.IGNORECASE)

        # Clean up extra spaces
        title = re.sub(r"\s+", " ", title).strip()

        # Capitalize properly
        if title:
            title = title[0].upper() + title[1:]

        return title

    def _extract_keywords(self, text: str, max_keywords: int = 5) -> List[str]:
        """
        Extract key topics from text.

        Args:
            text: Text to analyze
            max_keywords: Maximum keywords to return

        Returns:
            List of keyword strings
        """
        # Simple keyword extraction (count frequency)
        words = re.findall(r"\b[a-z]{4,}\b", text.lower())

        # Remove common words
        stop_words = {
            "that",
            "this",
            "have",
            "from",
            "with",
            "what",
            "when",
            "where",
            "which",
            "who",
            "will",
            "would",
            "could",
            "should",
            "about",
            "just",
            "also",
            "really",
            "very",
        }
        words = [w for w in words if w not in stop_words]

        # Count frequencies
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1

        # Get top keywords
        top_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, freq in top_words[:max_keywords]]

    def _validate_chapters(self, chapters: List[Chapter], duration: float) -> List[Chapter]:
        """
        Validate and fix chapter boundaries.

        Args:
            chapters: List of chapters
            duration: Total video duration

        Returns:
            Validated list of chapters
        """
        if not chapters:
            return chapters

        # Sort by start time
        chapters.sort(key=lambda c: c.start_time)

        validated = []

        for i, chapter in enumerate(chapters):
            # Fix overlaps
            if i > 0:
                prev_chapter = validated[-1]
                if chapter.start_time < prev_chapter.end_time:
                    # Adjust start time
                    chapter.start_time = prev_chapter.end_time

            # Check minimum length
            if chapter.duration >= self.config.min_chapter_length:
                validated.append(chapter)
            else:
                logger.debug(
                    f"Skipping short chapter: {chapter.duration:.1f}s "
                    f"(min: {self.config.min_chapter_length:.1f}s)"
                )

        # Ensure first chapter starts at 0
        if validated and validated[0].start_time > 1.0:
            validated[0].start_time = 0.0

        # Ensure last chapter ends at duration
        if validated:
            validated[-1].end_time = duration

        return validated

    def add_to_resolve(self, timeline, chapters: List[Chapter]) -> int:
        """
        Add chapter markers to Resolve timeline.

        Args:
            timeline: Resolve timeline object
            chapters: List of Chapter objects

        Returns:
            Number of markers added
        """
        added = 0

        try:
            for chapter in chapters:
                # Convert time to frames
                frame_rate = float(timeline.GetSetting("timelineFrameRate"))
                frame = int(chapter.start_time * frame_rate)

                # Add marker
                result = timeline.AddMarker(
                    frame,
                    "Cyan",  # Chapter markers in cyan
                    chapter.title,
                    chapter.description or "",
                    1,
                )

                if result:
                    added += 1
                    logger.debug(f"Added chapter marker: {chapter.title} at frame {frame}")

            logger.info(f"Added {added}/{len(chapters)} chapter markers to timeline")
            return added

        except Exception as e:
            logger.error(f"Failed to add markers to Resolve: {e}")
            return added

    def __repr__(self) -> str:
        status = "available" if self.is_available() else "basic"
        return f"<ChapterGenerator {status}>"
