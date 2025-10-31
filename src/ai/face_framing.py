"""
Smart Face Framing - AI-powered face detection and reframing
Professional face detection using OpenCV DNN for optimal composition

Analyzes video frames to:
- Detect faces with confidence scores
- Check if faces are optimally framed
- Suggest zoom and position adjustments
- Apply transforms directly to Resolve timeline
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from src.config.features import get_config

logger = logging.getLogger(__name__)


@dataclass
class Face:
    """Represents a detected face in frame"""

    x: int  # Bounding box x (top-left)
    y: int  # Bounding box y (top-left)
    width: int  # Bounding box width
    height: int  # Bounding box height
    confidence: float  # Detection confidence (0.0 to 1.0)
    center_x: float  # Face center x (normalized 0-1)
    center_y: float  # Face center y (normalized 0-1)
    size_ratio: float  # Face size as % of frame area


@dataclass
class FramingAnalysis:
    """Analysis of face framing quality"""

    faces: List[Face]
    is_optimal: bool
    needs_zoom: bool
    needs_reposition: bool
    recommended_zoom: float  # Zoom factor (1.0 = no zoom)
    recommended_position: Tuple[float, float]  # (x, y) normalized 0-1
    quality_score: float  # 0.0 to 1.0 (1.0 = perfect framing)


@dataclass
class Transform:
    """Resolve timeline transform parameters"""

    zoom_x: float = 1.0
    zoom_y: float = 1.0
    position_x: float = 0.0  # -1 to 1 (0 = center)
    position_y: float = 0.0  # -1 to 1 (0 = center)
    rotation: float = 0.0  # Degrees


class FaceFramingError(Exception):
    """Raised when face framing operations fail"""

    pass


class FaceFramer:
    """
    Professional face detection and framing optimization.

    Uses OpenCV DNN face detector for accurate detection and provides
    intelligent reframing suggestions for optimal composition.

    Example:
        >>> framer = FaceFramer()
        >>> frame = cv2.imread("frame.jpg")
        >>> analysis = framer.analyze_framing(frame)
        >>> if not analysis.is_optimal:
        ...     transform = framer.suggest_transform(analysis)
    """

    def __init__(self, config=None):
        """
        Initialize face framer.

        Args:
            config: Optional FaceFramingConfig instance
        """
        self.config = config or get_config().face_framing

        # Validate OpenCV availability
        try:
            import cv2

            self.cv2 = cv2
            self._available = True
            self._detector = None
            self._load_detector()
        except ImportError:
            logger.warning("OpenCV not available. Install with: pip install opencv-python")
            self.cv2 = None
            self._available = False
            self._detector = None

    def _load_detector(self):
        """Load OpenCV DNN face detector"""
        if not self._available:
            return

        try:
            # Use OpenCV's DNN face detector (more accurate than Haar cascades)
            # Download models from: https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector  # noqa: E501
            model_path = Path(__file__).parent.parent.parent / "models" / "face_detector"

            prototxt_path = model_path / "deploy.prototxt"
            caffemodel_path = model_path / "res10_300x300_ssd_iter_140000.caffemodel"

            if prototxt_path.exists() and caffemodel_path.exists():
                self._detector = self.cv2.dnn.readNetFromCaffe(
                    str(prototxt_path), str(caffemodel_path)
                )
                logger.info("Loaded OpenCV DNN face detector")
            else:
                # Fallback to Haar Cascade
                logger.warning(
                    "DNN models not found, using Haar Cascade fallback. "
                    "Download models for better accuracy."
                )
                cascade_path = self.cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                self._detector = self.cv2.CascadeClassifier(cascade_path)

        except Exception as e:
            logger.error(f"Failed to load face detector: {e}")
            self._available = False

    def is_available(self) -> bool:
        """
        Check if face framing is available.

        Returns:
            True if OpenCV is installed and detector is loaded
        """
        return self._available and self._detector is not None

    def detect_faces(self, frame: np.ndarray) -> List[Face]:
        """
        Detect faces in frame.

        Args:
            frame: OpenCV frame (BGR format)

        Returns:
            List of detected Face objects

        Raises:
            FaceFramingError: If detection fails
        """
        if not self.is_available():
            raise FaceFramingError(
                "Face detection not available. Install opencv-python and ensure models are loaded."
            )

        if frame is None or frame.size == 0:
            raise FaceFramingError("Invalid frame provided")

        try:
            h, w = frame.shape[:2]
            faces = []

            # Use DNN detector if available
            if isinstance(self._detector, self.cv2.dnn_Net):
                # Prepare blob for DNN
                blob = self.cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
                self._detector.setInput(blob)
                detections = self._detector.forward()

                # Process detections
                for i in range(detections.shape[2]):
                    confidence = detections[0, 0, i, 2]

                    if confidence >= self.config.confidence_threshold:
                        # Get bounding box
                        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                        x, y, x2, y2 = box.astype("int")

                        # Calculate metrics
                        face_width = x2 - x
                        face_height = y2 - y
                        face_area = face_width * face_height
                        frame_area = w * h
                        size_ratio = face_area / frame_area

                        center_x = (x + x2) / 2 / w
                        center_y = (y + y2) / 2 / h

                        faces.append(
                            Face(
                                x=x,
                                y=y,
                                width=face_width,
                                height=face_height,
                                confidence=float(confidence),
                                center_x=center_x,
                                center_y=center_y,
                                size_ratio=size_ratio,
                            )
                        )

            else:
                # Fallback: Haar Cascade
                gray = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY)
                detections = self._detector.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
                )

                for x, y, face_width, face_height in detections:
                    face_area = face_width * face_height
                    frame_area = w * h
                    size_ratio = face_area / frame_area

                    # Skip faces that are too small
                    if size_ratio < self.config.min_face_size:
                        continue

                    center_x = (x + face_width / 2) / w
                    center_y = (y + face_height / 2) / h

                    faces.append(
                        Face(
                            x=int(x),
                            y=int(y),
                            width=int(face_width),
                            height=int(face_height),
                            confidence=0.8,  # Haar doesn't provide confidence
                            center_x=center_x,
                            center_y=center_y,
                            size_ratio=size_ratio,
                        )
                    )

            logger.debug(f"Detected {len(faces)} faces in frame")
            return faces

        except Exception as e:
            logger.error(f"Face detection failed: {e}")
            raise FaceFramingError(f"Failed to detect faces: {e}") from e

    def analyze_framing(
        self, frame: np.ndarray, check_interval_frames: Optional[int] = None
    ) -> FramingAnalysis:
        """
        Analyze if faces are optimally framed.

        Args:
            frame: OpenCV frame (BGR format)
            check_interval_frames: Frame interval for checks (None = use config)

        Returns:
            FramingAnalysis with recommendations
        """
        faces = self.detect_faces(frame)

        if not faces:
            # No faces detected
            return FramingAnalysis(
                faces=[],
                is_optimal=True,  # No faces = nothing to optimize
                needs_zoom=False,
                needs_reposition=False,
                recommended_zoom=1.0,
                recommended_position=(0.5, 0.5),
                quality_score=1.0,
            )

        # Focus on primary face (largest/most confident)
        primary_face = max(faces, key=lambda f: f.confidence * f.size_ratio)

        # Check framing quality
        is_optimal = True
        needs_zoom = False
        needs_reposition = False
        quality_score = 1.0

        # Check face size
        if primary_face.size_ratio < self.config.min_face_size:
            is_optimal = False
            needs_zoom = True
            quality_score -= 0.4

        elif primary_face.size_ratio < self.config.ideal_face_size:
            needs_zoom = True
            quality_score -= 0.2

        # Check face position (rule of thirds: ideal is around 0.5, 0.4)
        ideal_x, ideal_y = 0.5, 0.4
        x_offset = abs(primary_face.center_x - ideal_x)
        y_offset = abs(primary_face.center_y - ideal_y)

        if x_offset > 0.2 or y_offset > 0.2:
            is_optimal = False
            needs_reposition = True
            quality_score -= 0.3
        elif x_offset > 0.1 or y_offset > 0.1:
            needs_reposition = True
            quality_score -= 0.1

        # Calculate recommended zoom
        if needs_zoom:
            target_ratio = self.config.ideal_face_size
            current_ratio = primary_face.size_ratio
            recommended_zoom = min((target_ratio / current_ratio) ** 0.5, self.config.max_zoom)
        else:
            recommended_zoom = 1.0

        # Calculate recommended position
        recommended_position = (primary_face.center_x, primary_face.center_y)

        return FramingAnalysis(
            faces=faces,
            is_optimal=is_optimal,
            needs_zoom=needs_zoom,
            needs_reposition=needs_reposition,
            recommended_zoom=recommended_zoom,
            recommended_position=recommended_position,
            quality_score=max(0.0, quality_score),
        )

    def suggest_transform(self, analysis: FramingAnalysis) -> Transform:
        """
        Generate Resolve transform parameters from analysis.

        Args:
            analysis: FramingAnalysis from analyze_framing()

        Returns:
            Transform parameters for Resolve
        """
        if analysis.is_optimal:
            # No transform needed
            return Transform()

        # Calculate zoom
        zoom = analysis.recommended_zoom

        # Calculate position offset
        # Convert from normalized (0-1) to Resolve coords (-1 to 1, center = 0)
        target_x, target_y = analysis.recommended_position
        ideal_x, ideal_y = 0.5, 0.4

        position_x = (ideal_x - target_x) * 2  # Invert and scale
        position_y = (ideal_y - target_y) * 2

        # Clamp values
        position_x = max(-1.0, min(1.0, position_x))
        position_y = max(-1.0, min(1.0, position_y))

        return Transform(
            zoom_x=zoom,
            zoom_y=zoom,
            position_x=position_x,
            position_y=position_y,
            rotation=0.0,
        )

    def apply_to_resolve(self, timeline, clip_item, transform: Transform) -> bool:
        """
        Apply transform to Resolve timeline clip.

        Args:
            timeline: Resolve timeline object
            clip_item: Resolve clip item object
            transform: Transform parameters

        Returns:
            True if successful

        Note:
            Requires ResolveRemote connection
        """
        if not self.is_available():
            return False

        try:
            # Apply zoom
            clip_item.SetProperty("ZoomX", transform.zoom_x)
            clip_item.SetProperty("ZoomY", transform.zoom_y)

            # Apply position
            clip_item.SetProperty("PanX", transform.position_x)
            clip_item.SetProperty("PanY", transform.position_y)

            # Apply rotation (if needed)
            if transform.rotation != 0.0:
                clip_item.SetProperty("RotationAngle", transform.rotation)

            logger.info(
                f"Applied transform: zoom={transform.zoom_x:.2f}x, "
                f"pos=({transform.position_x:.2f}, {transform.position_y:.2f})"
            )

            return True

        except Exception as e:
            logger.error(f"Failed to apply transform to Resolve: {e}")
            return False

    def process_video_file(
        self, video_path: str, max_frames: Optional[int] = None
    ) -> List[FramingAnalysis]:
        """
        Analyze entire video file for face framing.

        Args:
            video_path: Path to video file
            max_frames: Maximum frames to analyze (None = all frames)

        Returns:
            List of FramingAnalysis, one per check interval

        Raises:
            FaceFramingError: If video processing fails
        """
        if not self.is_available():
            raise FaceFramingError("Face framing not available")

        video_file = Path(video_path)
        if not video_file.exists():
            raise FaceFramingError(f"Video file not found: {video_path}")

        try:
            cap = self.cv2.VideoCapture(str(video_file))
            if not cap.isOpened():
                raise FaceFramingError(f"Failed to open video: {video_path}")

            total_frames = int(cap.get(self.cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(self.cv2.CAP_PROP_FPS)

            logger.info(f"Analyzing video: {total_frames} frames @ {fps:.2f} fps")

            analyses = []
            frame_count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Check every N frames
                if frame_count % self.config.check_interval == 0:
                    analysis = self.analyze_framing(frame)
                    analyses.append(analysis)

                frame_count += 1
                if max_frames and frame_count >= max_frames:
                    break

            cap.release()

            logger.info(
                f"Analyzed {len(analyses)} frames, "
                f"{sum(1 for a in analyses if not a.is_optimal)} need adjustment"
            )

            return analyses

        except Exception as e:
            logger.error(f"Video processing failed: {e}")
            raise FaceFramingError(f"Failed to process video: {e}") from e

    def __repr__(self) -> str:
        status = "available" if self.is_available() else "unavailable"
        return f"<FaceFramer {status}>"
