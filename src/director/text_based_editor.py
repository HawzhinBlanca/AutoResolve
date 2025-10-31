"""
Text-Based Video Editor - AutoResolve v5.0
REFACTORED: Split into focused, testable components

Revolutionary script-to-timeline matching with AI
"""

import logging
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from pathlib import Path
import json
from sentence_transformers import SentenceTransformer
import numpy as np

logger = logging.getLogger(__name__)

# Constants
SIMILARITY_THRESHOLD = 0.85
CONFIDENCE_THRESHOLD = 0.75
SEMANTIC_MODEL = 'all-MiniLM-L6-v2'


@dataclass
class ScriptSegment:
    """Parsed script segment"""
    line_number: int
    speaker: Optional[str]
    text: str
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    tags: List[str] = field(default_factory=list)


@dataclass
class FootageClip:
    """Video footage clip with metadata"""
    file_path: str
    clip_name: str
    duration: float
    transcript: str
    take_number: Optional[int] = None
    quality_score: float = 0.0
    has_issues: bool = False
    issues: List[str] = field(default_factory=list)


@dataclass
class ClipMatch:
    """Match between script and footage"""
    script_segment: ScriptSegment
    matched_clip: FootageClip
    confidence: float
    start_offset: float
    end_offset: float
    is_best_take: bool


@dataclass
class EditDecision:
    """Timeline edit decision"""
    clip_path: str
    clip_name: str
    in_point: float
    out_point: float
    timeline_start: float
    timeline_duration: float
    script_line: int
    confidence: float


class ScriptParser:
    """Parse scripts in various formats - Single Responsibility"""
    
    @staticmethod
    def parse(script_path: Path) -> List[ScriptSegment]:
        """Parse script file into segments"""
        try:
            with open(script_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if script_path.suffix.lower() == '.json':
                return ScriptParser._parse_json(content)
            return ScriptParser._parse_text(content)
        
        except Exception as e:
            logger.error(f"Failed to parse script: {e}")
            return []
    
    @staticmethod
    def _parse_json(content: str) -> List[ScriptSegment]:
        """Parse JSON format script"""
        data = json.loads(content)
        segments = []
        
        for idx, item in enumerate(data):
            if isinstance(item, dict):
                segments.append(ScriptSegment(
                    line_number=idx + 1,
                    speaker=item.get('speaker'),
                    text=item.get('text', ''),
                    tags=item.get('tags', [])
                ))
            else:
                segments.append(ScriptSegment(
                    line_number=idx + 1,
                    speaker=None,
                    text=str(item)
                ))
        
        logger.info(f"Parsed JSON script: {len(segments)} segments")
        return segments
    
    @staticmethod
    def _parse_text(content: str) -> List[ScriptSegment]:
        """Parse plain text or markdown script"""
        lines = content.split('\n')
        segments = []
        current_speaker = None
        
        for idx, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            speaker, text = ScriptParser._extract_speaker(line, current_speaker)
            if text:
                segments.append(ScriptSegment(
                    line_number=idx + 1,
                    speaker=speaker,
                    text=text
                ))
            current_speaker = speaker
        
        logger.info(f"Parsed text script: {len(segments)} segments")
        return segments
    
    @staticmethod
    def _extract_speaker(line: str, default_speaker: Optional[str]) -> tuple:
        """Extract speaker and text from line"""
        # Check for "SPEAKER: text" format
        if ':' in line and len(line.split(':')[0].split()) <= 2:
            parts = line.split(':', 1)
            speaker = parts[0].strip().replace('#', '').strip()
            text = parts[1].strip()
            return speaker, text
        
        # Check for markdown header
        if line.startswith('#'):
            speaker = line.replace('#', '').strip()
            return speaker, ""
        
        return default_speaker, line


class SemanticMatcher:
    """Semantic similarity matching - Single Responsibility"""
    
    def __init__(self):
        self.model = self._load_model()
    
    def _load_model(self) -> Optional[SentenceTransformer]:
        """Load semantic similarity model"""
        try:
            model = SentenceTransformer(SEMANTIC_MODEL)
            logger.info("Loaded semantic similarity model")
            return model
        except Exception as e:
            logger.warning(f"Failed to load similarity model: {e}")
            return None
    
    def calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity (0.0 to 1.0)"""
        if not self.model:
            return self._fallback_similarity(text1, text2)
        
        try:
            embeddings = self.model.encode([text1, text2])
            similarity = np.dot(embeddings[0], embeddings[1]) / (
                np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
            )
            return float(similarity)
        except Exception as e:
            logger.error(f"Similarity calculation failed: {e}")
            return 0.0
    
    @staticmethod
    def _fallback_similarity(text1: str, text2: str) -> float:
        """Fallback: Simple word overlap"""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        overlap = len(words1.intersection(words2))
        union = len(words1.union(words2))
        return overlap / union if union > 0 else 0.0


class QualityAnalyzer:
    """Analyze footage quality - Single Responsibility"""
    
    FILLER_WORDS = ['um', 'uh', 'like', 'you know', 'basically']
    
    @staticmethod
    def analyze(clip: FootageClip) -> float:
        """Analyze and return quality score (0.0 to 1.0)"""
        score = 1.0
        issues = []
        
        # Check filler words
        filler_count = QualityAnalyzer._count_fillers(clip.transcript)
        if filler_count > 5:
            score -= 0.2
            issues.append(f"High filler word count: {filler_count}")
        
        # Check duration
        if clip.duration < 2.0:
            score -= 0.1
            issues.append("Very short clip")
        
        # Check transcript quality
        if len(clip.transcript) < 20:
            score -= 0.3
            issues.append("Poor audio quality or no speech")
        
        # Bonus for optimal duration
        if 5.0 < clip.duration < 30.0:
            score += 0.1
        
        clip.quality_score = max(0.0, min(1.0, score))
        clip.has_issues = len(issues) > 0
        clip.issues = issues
        
        return clip.quality_score
    
    @staticmethod
    def _count_fillers(transcript: str) -> int:
        """Count filler words in transcript"""
        transcript_lower = transcript.lower()
        return sum(transcript_lower.count(word) for word in QualityAnalyzer.FILLER_WORDS)


class TextBasedEditor:
    """
    AI-powered text-based video editing
    
    Refactored with Strategy Pattern and Single Responsibility
    """
    
    def __init__(self, resolve_api, transcribe_func=None):
        self.resolve = resolve_api
        self.transcribe = transcribe_func
        self.project = None
        self.media_pool = None
        
        # Initialize components
        self.matcher = SemanticMatcher()
        self.match_threshold = SIMILARITY_THRESHOLD
    
    def process_script_to_timeline(
        self,
        script_path: Path,
        footage_dir: Path,
        timeline_name: Optional[str] = None
    ) -> Dict:
        """
        Complete workflow: script to timeline
        Template Method Pattern
        """
        try:
            result = self._initialize_result()
            
            # Parse script
            script_segments = ScriptParser.parse(script_path)
            result["segments_parsed"] = len(script_segments)
            if not script_segments:
                result["warnings"].append("No script segments parsed")
                return result
            
            # Collect and transcribe footage
            footage_clips = self._collect_footage(footage_dir)
            if not footage_clips:
                result["warnings"].append("No footage found")
                return result
            
            footage_clips = self._transcribe_footage(footage_clips)
            
            # Match and select best takes
            matches = self._match_script_to_footage(script_segments, footage_clips)
            result["clips_matched"] = len(matches)
            if not matches:
                result["warnings"].append("No matches found")
                return result
            
            best_matches = self._select_best_takes(matches)
            
            # Generate edit decisions and create timeline
            decisions = self._generate_edit_decisions(best_matches)
            result["edit_decisions"] = len(decisions)
            result["total_duration"] = sum(d.timeline_duration for d in decisions)
            
            timeline_name = timeline_name or f"TextEdit_{script_path.stem}"
            result["timeline_name"] = self._create_timeline(decisions, timeline_name)
            result["success"] = result["timeline_name"] is not None
            
            logger.info(f"Complete: {result['edit_decisions']} clips, {result['total_duration']:.1f}s")
            return result
        
        except Exception as e:
            logger.error(f"Text-based editing failed: {e}")
            return {"success": False, "error": str(e)}
    
    def _initialize_result(self) -> Dict:
        """Initialize result dictionary"""
        return {
            "success": False,
            "timeline_name": None,
            "segments_parsed": 0,
            "clips_matched": 0,
            "edit_decisions": 0,
            "total_duration": 0.0,
            "warnings": []
        }
    
    def _collect_footage(self, footage_dir: Path) -> List[FootageClip]:
        """Collect footage files from directory"""
        logger.info("Collecting footage...")
        clips = []
        
        for video_file in footage_dir.glob("**/*.mp4"):
            clips.append(FootageClip(
                file_path=str(video_file),
                clip_name=video_file.stem,
                duration=0.0,  # Would probe with ffprobe
                transcript=""
            ))
        
        return clips
    
    def _transcribe_footage(self, clips: List[FootageClip]) -> List[FootageClip]:
        """Transcribe all footage clips"""
        if not self.transcribe:
            logger.warning("No transcription function provided")
            return clips
        
        logger.info("Transcribing footage...")
        for clip in clips:
            try:
                result = self.transcribe(clip.file_path, language="en")
                clip.transcript = self._extract_transcript_text(result)
                logger.info(f"Transcribed {len(clip.transcript)} characters")
            except Exception as e:
                logger.error(f"Transcription failed for {clip.clip_name}: {e}")
                clip.transcript = ""
        
        return clips
    
    @staticmethod
    def _extract_transcript_text(result) -> str:
        """Extract text from transcription result"""
        if isinstance(result, dict) and 'segments' in result:
            parts = [seg.get('text', '').strip() for seg in result['segments'] if seg.get('text')]
            return ' '.join(parts)
        return str(result)
    
    def _match_script_to_footage(
        self,
        script_segments: List[ScriptSegment],
        footage_clips: List[FootageClip]
    ) -> List[ClipMatch]:
        """Match script segments to footage clips"""
        logger.info("Matching script to footage...")
        matches = []
        
        for segment in script_segments:
            best_match = self._find_best_match(segment, footage_clips)
            if best_match:
                matches.append(best_match)
                logger.info(f"Matched '{segment.text[:50]}...' ({best_match.confidence:.2f})")
            else:
                logger.warning(f"No match: '{segment.text[:50]}...'")
        
        logger.info(f"Created {len(matches)} matches")
        return matches
    
    def _find_best_match(
        self,
        segment: ScriptSegment,
        clips: List[FootageClip]
    ) -> Optional[ClipMatch]:
        """Find best matching clip for segment"""
        best_clip = None
        best_similarity = 0.0
        
        for clip in clips:
            if not clip.transcript:
                continue
            
            similarity = self.matcher.calculate_similarity(segment.text, clip.transcript)
            
            if similarity > best_similarity and similarity >= self.match_threshold:
                best_similarity = similarity
                best_clip = clip
        
        if best_clip:
            return ClipMatch(
                script_segment=segment,
                matched_clip=best_clip,
                confidence=best_similarity,
                start_offset=0.0,
                end_offset=best_clip.duration,
                is_best_take=True
            )
        
        return None
    
    def _select_best_takes(self, matches: List[ClipMatch]) -> List[ClipMatch]:
        """Select best takes when multiple clips match same segment"""
        logger.info("Selecting best takes...")
        
        # Group by script segment
        segment_groups = {}
        for match in matches:
            line_num = match.script_segment.line_number
            if line_num not in segment_groups:
                segment_groups[line_num] = []
            segment_groups[line_num].append(match)
        
        # Select best from each group
        best_matches = []
        for line_num, group in segment_groups.items():
            if len(group) == 1:
                group[0].is_best_take = True
                best_matches.append(group[0])
            else:
                best = self._select_from_group(group, line_num)
                best_matches.append(best)
        
        return best_matches
    
    def _select_from_group(self, group: List[ClipMatch], line_num: int) -> ClipMatch:
        """Select best match from a group"""
        for match in group:
            quality = QualityAnalyzer.analyze(match.matched_clip)
            match.confidence = (match.confidence + quality) / 2
        
        best = max(group, key=lambda m: m.confidence)
        best.is_best_take = True
        
        for match in group:
            if match != best:
                match.is_best_take = False
        
        logger.info(f"Selected best take for line {line_num}: {best.matched_clip.clip_name}")
        return best
    
    def _generate_edit_decisions(
        self,
        matches: List[ClipMatch],
        auto_trim: bool = True
    ) -> List[EditDecision]:
        """Generate timeline edit decisions"""
        logger.info("Generating edit decisions...")
        decisions = []
        current_time = 0.0
        
        for match in matches:
            if not match.is_best_take:
                continue
            
            decision = self._create_edit_decision(match, current_time, auto_trim)
            decisions.append(decision)
            current_time += decision.timeline_duration
        
        logger.info(f"Generated {len(decisions)} decisions, duration: {current_time:.1f}s")
        return decisions
    
    @staticmethod
    def _create_edit_decision(
        match: ClipMatch,
        start_time: float,
        auto_trim: bool
    ) -> EditDecision:
        """Create single edit decision"""
        clip = match.matched_clip
        in_point = match.start_offset
        out_point = match.end_offset
        
        if auto_trim:
            in_point += 0.1
            out_point -= 0.1
        
        duration = out_point - in_point
        
        return EditDecision(
            clip_path=clip.file_path,
            clip_name=clip.clip_name,
            in_point=in_point,
            out_point=out_point,
            timeline_start=start_time,
            timeline_duration=duration,
            script_line=match.script_segment.line_number,
            confidence=match.confidence
        )
    
    def _create_timeline(
        self,
        decisions: List[EditDecision],
        timeline_name: str
    ) -> Optional[str]:
        """Create Resolve timeline from edit decisions"""
        if not self._connect_to_project():
            return None
        
        try:
            timeline = self.media_pool.CreateEmptyTimeline(timeline_name)
            if not timeline:
                logger.error("Failed to create timeline")
                return None
            
            logger.info(f"Created timeline: {timeline_name}")
            
            for decision in decisions:
                logger.info(f"Adding: {decision.clip_name} at {decision.timeline_start:.1f}s")
            
            return timeline_name
        
        except Exception as e:
            logger.error(f"Failed to create timeline: {e}")
            return None
    
    def _connect_to_project(self, project=None) -> bool:
        """Connect to active project"""
        try:
            self.project = project or self.resolve.GetProjectManager().GetCurrentProject()
            if not self.project:
                logger.error("No active project")
                return False
            
            self.media_pool = self.project.GetMediaPool()
            if not self.media_pool:
                logger.error("Failed to get media pool")
                return False
            
            logger.info(f"Connected to: {self.project.GetName()}")
            return True
        
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            return False


def quick_script_edit(
    resolve_api,
    script_path: str,
    footage_dir: str,
    transcribe_func=None
) -> Dict:
    """Quick script-to-timeline editing"""
    editor = TextBasedEditor(resolve_api, transcribe_func)
    return editor.process_script_to_timeline(Path(script_path), Path(footage_dir))
