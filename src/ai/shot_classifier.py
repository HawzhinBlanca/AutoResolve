"""
AI Shot Classifier - AutoResolve v5.0
REFACTORED TO APPLE-GRADE: Elegant separation of computer vision concerns

Intelligent shot type detection and organization

Architecture:
- Strategy Pattern for different detection algorithms
- Factory Pattern for detector creation
- Template Method for analysis pipeline
- Single Responsibility throughout
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class ShotType(Enum):
    """Shot type classifications based on frame coverage"""

    EXTREME_WIDE = "EWS"
    WIDE = "wide"
    MEDIUM_WIDE = "MWS"
    MEDIUM = "medium"
    MEDIUM_CLOSE = "MCU"
    CLOSE_UP = "close_up"
    EXTREME_CLOSE = "ECU"


class CameraMovement(Enum):
    """Camera movement types"""

    STATIC = "static"
    PAN = "pan"
    TILT = "tilt"
    DOLLY = "dolly"
    ZOOM = "zoom"
    HANDHELD = "handheld"
    CRANE = "crane"


class CompositionRule(Enum):
    """Composition rules following cinematic standards"""

    RULE_OF_THIRDS = "rule_of_thirds"
    CENTER_FRAME = "center_frame"
    LEADING_LINES = "leading_lines"
    SYMMETRY = "symmetry"
    DEPTH = "depth"


@dataclass
class ShotAnalysis:
    """Complete shot analysis result"""

    shot_type: ShotType
    confidence: float
    camera_movement: CameraMovement
    movement_confidence: float
    composition_rules: List[CompositionRule]
    face_count: int
    face_sizes: List[float]
    dominant_subject: Optional[Tuple[int, int, int, int]]
    visual_complexity: float


@dataclass
class ShotSequence:
    """Suggested shot sequence following cinematic patterns"""

    shots: List[Tuple[str, ShotType]]
    rationale: str
    score: float


class ShotTypeThresholds:
    """
    Shot type classification thresholds
    Based on face size relative to frame
    """

    THRESHOLDS = {
        ShotType.EXTREME_WIDE: (0.0, 0.05),
        ShotType.WIDE: (0.05, 0.15),
        ShotType.MEDIUM_WIDE: (0.15, 0.25),
        ShotType.MEDIUM: (0.25, 0.40),
        ShotType.MEDIUM_CLOSE: (0.40, 0.60),
        ShotType.CLOSE_UP: (0.60, 0.85),
        ShotType.EXTREME_CLOSE: (0.85, 1.0),
    }

    @staticmethod
    def classify(face_ratio: float) -> ShotType:
        """Classify shot type based on face size ratio"""
        for shot_type, (min_ratio, max_ratio) in ShotTypeThresholds.THRESHOLDS.items():
            if min_ratio <= face_ratio < max_ratio:
                return shot_type

        # Fallback logic
        return ShotType.WIDE if face_ratio < 0.05 else ShotType.CLOSE_UP


class FaceDetector:
    """
    Face detection using Haar Cascades
    Single Responsibility: Face detection only
    """

    def __init__(self):
        self.cascade = self._load_cascade()

    def _load_cascade(self):
        """Load Haar Cascade classifier"""
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            logger.info("Face detection initialized")
            return cascade
        except Exception as e:
            logger.warning(f"Face detection init failed: {e}")
            return None

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Detect faces in frame"""
        if self.cascade is None:
            return np.array([])

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

    def is_available(self) -> bool:
        """Check if face detection is available"""
        return self.cascade is not None


class FrameAnalyzer:
    """Analyzes individual frames for various properties"""

    @staticmethod
    def calculate_edge_density(frame: np.ndarray) -> float:
        """Calculate edge density (visual complexity)"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        return np.sum(edges > 0) / edges.size

    @staticmethod
    def get_dimensions(frame: np.ndarray) -> Tuple[int, int]:
        """Get frame dimensions (height, width)"""
        return frame.shape[:2]

    @staticmethod
    def calculate_area(frame: np.ndarray) -> int:
        """Calculate frame area in pixels"""
        h, w = FrameAnalyzer.get_dimensions(frame)
        return h * w


class ShotTypeDetector:
    """
    Detects shot type from single frame
    Strategy Pattern for different detection methods
    """

    def __init__(self, face_detector: FaceDetector):
        self.face_detector = face_detector

    def detect(self, frame: np.ndarray) -> Tuple[ShotType, float]:
        """Detect shot type and confidence"""
        # Try face-based detection first
        if self.face_detector.is_available():
            faces = self.face_detector.detect(frame)
            if len(faces) > 0:
                return self._classify_by_face(frame, faces)

        # Fallback to visual complexity
        return self._classify_by_complexity(frame)

    def _classify_by_face(self, frame: np.ndarray, faces: np.ndarray) -> Tuple[ShotType, float]:
        """Classify shot type based on face size"""
        frame_area = FrameAnalyzer.calculate_area(frame)

        # Use largest face
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        face_area = largest_face[2] * largest_face[3]
        face_ratio = face_area / frame_area

        shot_type = ShotTypeThresholds.classify(face_ratio)
        return shot_type, 0.8  # High confidence with face

    def _classify_by_complexity(self, frame: np.ndarray) -> Tuple[ShotType, float]:
        """Classify shot type based on visual complexity"""
        edge_density = FrameAnalyzer.calculate_edge_density(frame)

        if edge_density > 0.3:
            return ShotType.WIDE, 0.5  # Complex = wide
        else:
            return ShotType.MEDIUM, 0.5  # Simple = medium


class OpticalFlowAnalyzer:
    """Analyzes optical flow between frames"""

    @staticmethod
    def calculate_flow(frame1: np.ndarray, frame2: np.ndarray) -> Tuple[float, float]:
        """Calculate optical flow between two frames"""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        return np.mean(mag), np.mean(ang)


class CameraMovementDetector:
    """
    Detects camera movement from frame sequence
    Single Responsibility: Movement detection only
    """

    STATIC_THRESHOLD = 0.5
    ZOOM_THRESHOLD = 2.0

    def detect(self, frames: List[np.ndarray]) -> Tuple[CameraMovement, float]:
        """Detect camera movement type and confidence"""
        if len(frames) < 2:
            return CameraMovement.STATIC, 1.0

        # Calculate flow for all consecutive frames
        magnitudes, angles = self._analyze_flow_sequence(frames)

        avg_magnitude = np.mean(magnitudes)
        avg_angle = np.mean(angles)

        return self._classify_movement(avg_magnitude, avg_angle)

    def _analyze_flow_sequence(self, frames: List[np.ndarray]) -> Tuple[List[float], List[float]]:
        """Analyze optical flow across frame sequence"""
        magnitudes = []
        angles = []

        for i in range(len(frames) - 1):
            mag, ang = OpticalFlowAnalyzer.calculate_flow(frames[i], frames[i + 1])
            magnitudes.append(mag)
            angles.append(ang)

        return magnitudes, angles

    def _classify_movement(self, magnitude: float, angle: float) -> Tuple[CameraMovement, float]:
        """Classify movement based on magnitude and angle"""
        if magnitude < self.STATIC_THRESHOLD:
            return CameraMovement.STATIC, 0.9

        if magnitude > self.ZOOM_THRESHOLD:
            return CameraMovement.ZOOM, 0.6

        # Horizontal movement (pan)
        if 0.2 < angle < 0.8 or 2.4 < angle < 3.0:
            return CameraMovement.PAN, 0.7

        # Vertical movement (tilt)
        if 1.3 < angle < 1.8:
            return CameraMovement.TILT, 0.7

        # Default to handheld for irregular movement
        return CameraMovement.HANDHELD, 0.5


class RuleOfThirdsChecker:
    """Checks if subject follows rule of thirds"""

    @staticmethod
    def check(frame_dims: Tuple[int, int], subject_center: Tuple[float, float]) -> bool:
        """Check if subject is on rule of thirds intersection"""
        h, w = frame_dims
        x, y = subject_center

        third_w = w / 3
        third_h = h / 3
        tolerance_w = w / 6
        tolerance_h = h / 6

        on_vertical_third = abs(x - third_w) < tolerance_w or abs(x - 2 * third_w) < tolerance_w

        on_horizontal_third = abs(y - third_h) < tolerance_h or abs(y - 2 * third_h) < tolerance_h

        return on_vertical_third and on_horizontal_third


class CenterFrameChecker:
    """Checks if subject is centered"""

    @staticmethod
    def check(frame_dims: Tuple[int, int], subject_center: Tuple[float, float]) -> bool:
        """Check if subject is centered in frame"""
        h, w = frame_dims
        x, y = subject_center

        center_x = w / 2
        center_y = h / 2
        tolerance_x = w / 6
        tolerance_y = h / 6

        return abs(x - center_x) < tolerance_x and abs(y - center_y) < tolerance_y


class LeadingLinesDetector:
    """Detects leading lines in composition"""

    @staticmethod
    def detect(frame: np.ndarray) -> bool:
        """Detect if frame has leading lines"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)

        return lines is not None and len(lines) > 5


class SymmetryDetector:
    """Detects compositional symmetry"""

    SYMMETRY_THRESHOLD = 0.7

    @staticmethod
    def detect(frame: np.ndarray) -> bool:
        """Detect if frame is symmetrical"""
        h, w = frame.shape[:2]

        left_half = frame[:, : w // 2]
        right_half = frame[:, w // 2 :]

        if right_half.shape != left_half.shape:
            return False

        right_half_flipped = cv2.flip(right_half, 1)
        diff = cv2.absdiff(left_half, right_half_flipped)
        symmetry_score = 1.0 - (np.mean(diff) / 255.0)

        return symmetry_score > SymmetryDetector.SYMMETRY_THRESHOLD


class CompositionAnalyzer:
    """
    Analyzes frame composition
    Coordinates multiple composition checkers
    """

    def __init__(self, face_detector: FaceDetector):
        self.face_detector = face_detector

    def analyze(self, frame: np.ndarray) -> List[CompositionRule]:
        """Analyze composition and return detected rules"""
        rules = []

        # Check face-based composition
        if self.face_detector.is_available():
            faces = self.face_detector.detect(frame)
            if len(faces) > 0:
                rules.extend(self._analyze_face_composition(frame, faces))

        # Check line-based composition
        if LeadingLinesDetector.detect(frame):
            rules.append(CompositionRule.LEADING_LINES)

        # Check symmetry
        if SymmetryDetector.detect(frame):
            rules.append(CompositionRule.SYMMETRY)

        # Default if no rules detected
        if not rules:
            rules.append(CompositionRule.CENTER_FRAME)

        return rules

    def _analyze_face_composition(
        self, frame: np.ndarray, faces: np.ndarray
    ) -> List[CompositionRule]:
        """Analyze composition based on face positions"""
        rules = []
        frame_dims = FrameAnalyzer.get_dimensions(frame)

        for x, y, fw, fh in faces:
            face_center = (x + fw / 2, y + fh / 2)

            if RuleOfThirdsChecker.check(frame_dims, face_center):
                rules.append(CompositionRule.RULE_OF_THIRDS)
                break

            if CenterFrameChecker.check(frame_dims, face_center):
                rules.append(CompositionRule.CENTER_FRAME)
                break

        return rules


class FaceAnalyzer:
    """Analyzes faces in frame"""

    def __init__(self, face_detector: FaceDetector):
        self.face_detector = face_detector

    def analyze(
        self, frame: np.ndarray
    ) -> Tuple[int, List[float], Optional[Tuple[int, int, int, int]]]:
        """
        Analyze faces in frame
        Returns: (face_count, face_sizes, dominant_subject)
        """
        if not self.face_detector.is_available():
            return 0, [], None

        faces = self.face_detector.detect(frame)
        face_count = len(faces)

        if face_count == 0:
            return 0, [], None

        frame_area = FrameAnalyzer.calculate_area(frame)
        face_sizes = self._calculate_face_sizes(faces, frame_area)
        dominant_subject = self._find_dominant_subject(faces)

        return face_count, face_sizes, dominant_subject

    @staticmethod
    def _calculate_face_sizes(faces: np.ndarray, frame_area: int) -> List[float]:
        """Calculate relative face sizes"""
        return [(fw * fh) / frame_area for (x, y, fw, fh) in faces]

    @staticmethod
    def _find_dominant_subject(faces: np.ndarray) -> Tuple[int, int, int, int]:
        """Find largest face (dominant subject)"""
        largest = max(faces, key=lambda f: f[2] * f[3])
        return tuple(largest)


class CompleteShotAnalyzer:
    """
    Performs complete shot analysis
    Template Method Pattern: Orchestrates analysis pipeline
    """

    def __init__(self, face_detector: FaceDetector):
        self.shot_type_detector = ShotTypeDetector(face_detector)
        self.movement_detector = CameraMovementDetector()
        self.composition_analyzer = CompositionAnalyzer(face_detector)
        self.face_analyzer = FaceAnalyzer(face_detector)

    def analyze(self, frames: List[np.ndarray]) -> ShotAnalysis:
        """Perform complete shot analysis"""
        if not frames:
            return self._create_empty_analysis()

        try:
            middle_frame = self._get_middle_frame(frames)

            # Analyze shot type
            shot_type, type_conf = self.shot_type_detector.detect(middle_frame)

            # Detect camera movement
            movement, movement_conf = self.movement_detector.detect(frames)

            # Analyze composition
            comp_rules = self.composition_analyzer.analyze(middle_frame)

            # Analyze faces
            face_count, face_sizes, dominant = self.face_analyzer.analyze(middle_frame)

            # Calculate complexity
            complexity = FrameAnalyzer.calculate_edge_density(middle_frame)

            return ShotAnalysis(
                shot_type=shot_type,
                confidence=type_conf,
                camera_movement=movement,
                movement_confidence=movement_conf,
                composition_rules=comp_rules,
                face_count=face_count,
                face_sizes=face_sizes,
                dominant_subject=dominant,
                visual_complexity=complexity,
            )

        except Exception as e:
            logger.error(f"Shot analysis failed: {e}")
            return self._create_empty_analysis()

    @staticmethod
    def _get_middle_frame(frames: List[np.ndarray]) -> np.ndarray:
        """Get middle frame from sequence"""
        return frames[len(frames) // 2]

    @staticmethod
    def _create_empty_analysis() -> ShotAnalysis:
        """Factory for empty analysis result"""
        return ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.0,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.0,
            composition_rules=[],
            face_count=0,
            face_sizes=[],
            dominant_subject=None,
            visual_complexity=0.0,
        )


class ShotSequencePatterns:
    """Repository of cinematic shot sequence patterns"""

    PATTERNS = [
        {
            "name": "Establishing Sequence",
            "pattern": [ShotType.WIDE, ShotType.MEDIUM, ShotType.CLOSE_UP],
            "rationale": "Classic establishing pattern: wide to close",
        },
        {
            "name": "Dialogue Sequence",
            "pattern": [
                ShotType.MEDIUM,
                ShotType.MEDIUM_CLOSE,
                ShotType.MEDIUM,
                ShotType.MEDIUM_CLOSE,
            ],
            "rationale": "Standard dialogue coverage",
        },
        {
            "name": "Action Sequence",
            "pattern": [ShotType.WIDE, ShotType.MEDIUM, ShotType.WIDE, ShotType.CLOSE_UP],
            "rationale": "Dynamic action progression",
        },
        {
            "name": "Intimate Moment",
            "pattern": [ShotType.MEDIUM_CLOSE, ShotType.CLOSE_UP, ShotType.EXTREME_CLOSE],
            "rationale": "Progressive intimacy",
        },
    ]


class ShotSequenceBuilder:
    """Builds shot sequences from available shots"""

    @staticmethod
    def build(pattern: Dict, available_shots: Dict[ShotType, List[str]]) -> Optional[ShotSequence]:
        """Build sequence from pattern if possible"""
        shots = []

        for shot_type in pattern["pattern"]:
            if not available_shots.get(shot_type):
                return None  # Pattern not possible

            clip = available_shots[shot_type][0]
            shots.append((clip, shot_type))

        return ShotSequence(shots=shots, rationale=pattern["rationale"], score=0.8)


class TimelineConnector:
    """Connects to Resolve timeline"""

    def __init__(self, resolve_api):
        self.resolve = resolve_api
        self.project = None
        self.timeline = None

    def connect(self, timeline=None) -> bool:
        """Connect to timeline"""
        try:
            if timeline:
                self.timeline = timeline
            else:
                self.project = self._get_current_project()
                if not self.project:
                    logger.error("No active project")
                    return False

                self.timeline = self.project.GetCurrentTimeline()
                if not self.timeline:
                    logger.error("No active timeline")
                    return False

            logger.info(f"Connected to timeline: {self.timeline.GetName()}")
            return True

        except Exception as e:
            logger.error(f"Connection failed: {e}")
            return False

    def _get_current_project(self):
        """Get current project"""
        pm = self.resolve.GetProjectManager()
        return pm.GetCurrentProject() if pm else None


class ShotClassifier:
    """
    AI-powered shot classification and analysis
    REFACTORED: Orchestrates specialized components

    Uses computer vision for:
    - Shot type detection
    - Camera movement analysis
    - Composition evaluation
    """

    def __init__(self, resolve_api):
        self.resolve = resolve_api
        self.connector = TimelineConnector(resolve_api)

        # Initialize core components
        self.face_detector = FaceDetector()
        self.shot_analyzer = CompleteShotAnalyzer(self.face_detector)

    def connect_to_timeline(self, timeline=None) -> bool:
        """Connect to active timeline"""
        return self.connector.connect(timeline)

    def analyze_shot(self, frames: List[np.ndarray]) -> ShotAnalysis:
        """Perform complete shot analysis"""
        return self.shot_analyzer.analyze(frames)

    def _extract_frames_from_clip(self, clip, num_frames=5) -> List[np.ndarray]:
        """Extracts sample frames from a Resolve clip object."""
        import av

        media_path = clip.GetClipProperty("File Path")
        if not media_path:
            return []

        frames = []
        try:
            with av.open(media_path) as container:
                stream = container.streams.video[0]
                total_frames = stream.frames
                if total_frames <= 0:
                    total_frames = int(stream.duration * stream.average_rate)

                if total_frames > 0:
                    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
                    frame_map = {idx: None for idx in indices}
                    frame_idx = 0
                    for frame in container.decode(stream):
                        if frame_idx in frame_map:
                            frame_map[frame_idx] = frame.to_ndarray(format="bgr24")
                        if all(v is not None for v in frame_map.values()):
                            break
                        frame_idx += 1
                    frames = [frame_map[i] for i in indices if frame_map[i] is not None]
            return frames
        except Exception as e:
            logger.error(f"Failed to extract frames from {media_path}: {e}")
            return []

    def organize_shots_by_type(self) -> Dict[ShotType, List[str]]:
        """Organize timeline clips by shot type"""
        if not self.connect_to_timeline():
            return {}

        organized = {shot_type: [] for shot_type in ShotType}

        try:
            clips = self._get_all_clips()

            for clip in clips:
                clip_name = clip.GetName()
                logger.info(f"Analyzing clip: {clip_name}")

                frames = self._extract_frames_from_clip(clip)
                if not frames:
                    logger.warning(f"Could not extract frames for {clip_name}, skipping.")
                    continue

                analysis = self.analyze_shot(frames)
                organized[analysis.shot_type].append(clip_name)
                logger.info(
                    f"  -> Classified as: {analysis.shot_type.name} (Confidence: {analysis.confidence:.2f})"
                )

        except Exception as e:
            logger.error(f"Shot organization failed: {e}")

        return organized

    def suggest_shot_sequence(
        self, available_shots: Dict[ShotType, List[str]]
    ) -> List[ShotSequence]:
        """Suggest optimal shot sequences"""
        sequences = []

        for pattern in ShotSequencePatterns.PATTERNS:
            sequence = ShotSequenceBuilder.build(pattern, available_shots)
            if sequence:
                sequences.append(sequence)

        return sequences

    def _get_all_clips(self) -> List:
        """Get all video clips from timeline"""
        clips = []
        track_count = self.connector.timeline.GetTrackCount("video")

        for track_idx in range(1, track_count + 1):
            track_clips = self.connector.timeline.GetItemListInTrack("video", track_idx)
            clips.extend(track_clips)

        return clips


def classify_timeline_shots(resolve_api) -> Dict[ShotType, List[str]]:
    """Classify all shots in timeline"""
    classifier = ShotClassifier(resolve_api)
    return classifier.organize_shots_by_type()


def get_shot_suggestions(resolve_api) -> List[ShotSequence]:
    """Get shot sequence suggestions"""
    classifier = ShotClassifier(resolve_api)
    organized = classifier.organize_shots_by_type()
    return classifier.suggest_shot_sequence(organized)
