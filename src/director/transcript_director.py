"""
Transcript-Driven Editing - AI-powered content analysis from speech

Analyzes video transcripts to make intelligent editing decisions:
- Identifies key moments and emphasis points
- Detects filler words and low-value segments
- Generates timeline markers for easy navigation
- Creates smart cut suggestions based on content
"""

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List

from src.config.features import get_config

logger = logging.getLogger(__name__)


@dataclass
class KeyMoment:
    """Represents an important moment in the transcript"""

    time: float  # Start time in seconds
    type: str  # 'question', 'emphasis', 'filler', 'pause'
    importance: float  # 0.0 to 1.0
    text: str  # The actual text
    confidence: float = 1.0  # ASR confidence


@dataclass
class TranscriptMarker:
    """Marker to add to Resolve timeline"""

    time: float
    name: str
    color: str = "Blue"  # Blue, Cyan, Green, Yellow, Red, Pink, Purple, etc.
    note: str = ""


class TranscriptDirector:
    """
    Intelligent editing decisions based on transcript analysis.

    Example:
        >>> director = TranscriptDirector()
        >>> transcript = {"segments": [...]}
        >>> moments = director.find_key_moments(transcript)
        >>> markers = director.generate_markers(transcript)
    """

    def __init__(self, config=None):
        self.config = config or get_config().transcript

    def find_key_moments(self, transcript: Dict[str, Any]) -> List[KeyMoment]:
        """
        Identify important moments from transcript.

        Args:
            transcript: Transcript dict with 'segments' list

        Returns:
            List of KeyMoment objects sorted by importance
        """
        if not transcript or "segments" not in transcript:
            logger.warning("Invalid transcript format")
            return []

        moments = []

        for segment in transcript["segments"]:
            text = segment.get("text", "").lower().strip()
            time = segment.get("t0", segment.get("start", 0.0))
            confidence = segment.get("confidence", 1.0)

            if not text or confidence < self.config.min_confidence:
                continue

            # Skip very short segments
            duration = segment.get("t1", segment.get("end", time)) - time
            if duration < self.config.min_segment_length:
                continue

            # Detect questions (high engagement)
            if "?" in segment.get("text", ""):
                moments.append(
                    KeyMoment(
                        time=time,
                        type="question",
                        importance=0.9,
                        text=segment["text"][:100],
                        confidence=confidence,
                    )
                )

            # Detect emphasis keywords
            emphasis_found = any(keyword in text for keyword in self.config.emphasis_keywords)
            if emphasis_found:
                moments.append(
                    KeyMoment(
                        time=time,
                        type="emphasis",
                        importance=0.85,
                        text=segment["text"][:100],
                        confidence=confidence,
                    )
                )

            # Detect filler words (candidates for removal)
            filler_count = sum(
                len(re.findall(r"\b" + re.escape(word) + r"\b", text))
                for word in self.config.filler_words
            )
            if filler_count >= 3:
                moments.append(
                    KeyMoment(
                        time=time,
                        type="filler",
                        importance=0.2,  # Low importance = consider cutting
                        text=segment["text"][:100],
                        confidence=confidence,
                    )
                )

            # Detect pauses (silence in transcript)
            if ("[pause]" in text.lower() or len(text) < 5) and duration > 2.0:
                moments.append(
                    KeyMoment(
                        time=time, type="pause", importance=0.1, text="[pause]", confidence=1.0
                    )
                )


        # Sort by importance
        moments.sort(key=lambda m: m.importance, reverse=True)
        logger.info(
            f"Found {len(moments)} key moments: "
            f"{sum(1 for m in moments if m.importance > 0.7)} high-value, "
            f"{sum(1 for m in moments if m.importance < 0.3)} low-value"
        )
        return moments

    def merge_gemini_key_moments(
        self,
        transcript: Dict[str, Any],
        gemini_moments: list,
    ) -> List[KeyMoment]:
        """
        Merge Gemini-detected key moments with local heuristic analysis.

        Gemini provides richer moment detection (emotional peaks, laughs, dramatic
        pauses, reactions) that local keyword matching cannot catch. This combines
        both sources and deduplicates by proximity.

        Args:
            transcript: Standard transcript dict.
            gemini_moments: List of dicts from Gemini with {time, type, description, importance}.

        Returns:
            Merged and deduplicated list of KeyMoment objects.
        """
        # Start with local analysis
        local_moments = self.find_key_moments(transcript)

        # Add Gemini moments
        for gm in gemini_moments:
            gm_time = float(gm.get("time", 0))
            gm_type = gm.get("type", "key_point")
            gm_importance = float(gm.get("importance", 0.8))
            gm_text = gm.get("description", "")

            # Skip if too close to an existing local moment (within 2 seconds)
            is_duplicate = any(
                abs(m.time - gm_time) < 2.0 for m in local_moments
            )
            if not is_duplicate:
                local_moments.append(KeyMoment(
                    time=gm_time,
                    type=gm_type,
                    importance=gm_importance,
                    text=gm_text[:100],
                    confidence=0.9,  # Gemini confidence is generally high
                ))

        local_moments.sort(key=lambda m: m.importance, reverse=True)
        logger.info(
            "Merged key moments: %d total (%d from Gemini)",
            len(local_moments),
            len(gemini_moments),
        )
        return local_moments

    def generate_markers(self, transcript: Dict[str, Any]) -> List[TranscriptMarker]:
        """
        Create Resolve markers from transcript for easy navigation.

        Args:
            transcript: Transcript dict with 'segments' list

        Returns:
            List of TranscriptMarker objects
        """
        if not transcript or "segments" not in transcript:
            return []

        markers = []

        for segment in transcript["segments"]:
            text = segment.get("text", "").strip()
            time = segment.get("t0", segment.get("start", 0.0))

            # Skip empty segments
            if not text:
                continue

            # Add marker for sentences (ending with punctuation)
            if text.endswith((".", "!", "?")):
                # Determine color based on content
                color = "Blue"  # Default
                text_lower = text.lower()

                if "?" in text:
                    color = "Green"  # Questions in green
                elif any(kw in text_lower for kw in self.config.emphasis_keywords):
                    color = "Yellow"  # Important points in yellow
                elif any(fw in text_lower for fw in self.config.filler_words):
                    color = "Red"  # Filler-heavy segments in red

                markers.append(
                    TranscriptMarker(
                        time=time,
                        name=text[:50] + ("..." if len(text) > 50 else ""),
                        color=color,
                        note=text if len(text) <= 200 else text[:200] + "...",
                    )
                )

        logger.info(f"Generated {len(markers)} markers from transcript")
        return markers

    def suggest_cuts(self, transcript: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Suggest where to cut based on content quality.

        Args:
            transcript: Transcript dict

        Returns:
            List of cut suggestions with reasoning
        """
        key_moments = self.find_key_moments(transcript)

        cuts = []
        for moment in key_moments:
            if moment.importance < 0.3:  # Low importance = consider cutting
                cuts.append(
                    {
                        "time": moment.time,
                        "type": moment.type,
                        "reason": f"Low-value content: {moment.type}",
                        "confidence": moment.importance,
                        "text_preview": moment.text,
                    }
                )

        logger.info(f"Suggested {len(cuts)} potential cuts")
        return cuts

    def analyze_engagement(self, transcript: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze overall engagement quality of content.

        Args:
            transcript: Transcript dict

        Returns:
            Engagement metrics
        """
        moments = self.find_key_moments(transcript)

        if not moments:
            return {"score": 0.0, "insights": []}

        # Calculate metrics
        high_value = sum(1 for m in moments if m.importance > 0.7)
        low_value = sum(1 for m in moments if m.importance < 0.3)
        questions = sum(1 for m in moments if m.type == "question")
        filler_segments = sum(1 for m in moments if m.type == "filler")

        total = len(moments)
        engagement_score = (high_value * 1.0 + (total - high_value - low_value) * 0.5) / total

        insights = []
        if questions > 0:
            insights.append(f"{questions} engaging questions found")
        if filler_segments > total * 0.3:
            insights.append(f"High filler word usage ({filler_segments} segments)")
        if high_value / total > 0.5:
            insights.append("Strong content with many key moments")

        return {
            "score": round(engagement_score, 2),
            "high_value_moments": high_value,
            "low_value_moments": low_value,
            "questions": questions,
            "filler_segments": filler_segments,
            "insights": insights,
        }
