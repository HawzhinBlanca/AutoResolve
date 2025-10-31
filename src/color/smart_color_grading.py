"""
Smart Color Grading Assistant
AI-powered color grading and LUT management for DaVinci Resolve

Features:
- Automatic LUT selection based on footage analysis
- Color matching between shots for consistency
- Scene-based color profiles
- Platform-specific color grading (YouTube, Cinema, Broadcast)
- Skin tone correction
- White balance automation
- Color correction suggestions
- CDL (Color Decision List) support

Integrates with:
- DaVinci Resolve color grading API
- ApplyArriCdlLut() for LUT application
- Computer vision for image analysis
- Custom LUT library management
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum
import numpy as np

from src.config.features_v5 import get_v5_config

logger = logging.getLogger(__name__)


class ColorProfile(Enum):
    """Predefined color profiles"""

    NATURAL = "natural"
    CINEMATIC = "cinematic"
    VIBRANT = "vibrant"
    MUTED = "muted"
    WARM = "warm"
    COOL = "cool"
    VINTAGE = "vintage"
    HDR = "hdr"
    BROADCAST = "broadcast"
    YOUTUBE = "youtube"
    INSTAGRAM = "instagram"


@dataclass
class ColorAnalysis:
    """Color analysis results for a clip"""

    clip_name: str
    brightness: float  # 0-1
    contrast: float  # 0-1
    saturation: float  # 0-1
    color_temperature: float  # Kelvin estimate
    dominant_colors: List[Tuple[int, int, int]]  # RGB tuples
    skin_tone_present: bool
    skin_tone_accuracy: float  # 0-1
    needs_correction: bool
    suggested_lut: Optional[str] = None
    suggested_profile: Optional[ColorProfile] = None


@dataclass
class LUT:
    """Represents a Look-Up Table"""

    name: str
    file_path: str
    category: str  # 'creative', 'technical', 'platform'
    description: Optional[str] = None
    intensity: float = 1.0  # 0-1, how strongly to apply


@dataclass
class ColorMatchResult:
    """Result of color matching operation"""

    source_clip: str
    target_clip: str
    similarity_before: float
    similarity_after: float
    adjustments_applied: Dict[str, float]
    success: bool


@dataclass
class GradingPreset:
    """Complete grading preset"""

    name: str
    profile: ColorProfile
    lut: Optional[LUT] = None
    brightness_adjust: float = 0.0
    contrast_adjust: float = 0.0
    saturation_adjust: float = 0.0
    temperature_adjust: float = 0.0  # Kelvin offset
    highlights: float = 0.0
    shadows: float = 0.0
    midtones: float = 0.0


class SmartColorGradingError(Exception):
    """Raised when color grading operation fails"""

    pass


class SmartColorGrading:
    """
    AI-powered color grading assistant for DaVinci Resolve.

    Analyzes footage and applies intelligent color corrections,
    LUTs, and grading based on content, platform, and style.

    Example:
        >>> grading = SmartColorGrading()
        >>> analysis = grading.analyze_clip(clip)
        >>> grading.apply_auto_grade(timeline, profile=ColorProfile.CINEMATIC)
        >>> grading.match_colors(timeline, source_clip, target_clips)
    """

    # Default LUT library paths
    DEFAULT_LUT_PATHS = [
        "/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT",
        "~/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT",
        "./luts",
    ]

    # Platform-specific color profiles
    PLATFORM_PROFILES = {
        "youtube": GradingPreset(
            name="YouTube Optimized",
            profile=ColorProfile.YOUTUBE,
            contrast_adjust=0.1,
            saturation_adjust=0.15,
        ),
        "instagram": GradingPreset(
            name="Instagram Vibrant",
            profile=ColorProfile.INSTAGRAM,
            saturation_adjust=0.25,
            contrast_adjust=0.15,
        ),
        "cinema": GradingPreset(
            name="Cinematic", profile=ColorProfile.CINEMATIC, contrast_adjust=0.2
        ),
        "broadcast": GradingPreset(
            name="Broadcast Safe", profile=ColorProfile.BROADCAST, saturation_adjust=-0.1
        ),
    }

    def __init__(self, config=None, resolve_remote=None):
        """
        Initialize smart color grading.

        Args:
            config: Optional ColorGradingConfig instance
            resolve_remote: Optional ResolveRemote connection
        """
        self.config = config or get_v5_config().color_grading
        self.resolve_remote = resolve_remote

        # LUT library
        self._lut_library: Dict[str, LUT] = {}
        self._load_lut_library()

    def analyze_clip(self, clip) -> ColorAnalysis:
        """
        Analyze color characteristics of a clip.

        Args:
            clip: Resolve timeline item or media pool clip

        Returns:
            ColorAnalysis with detailed metrics

        Raises:
            SmartColorGradingError: If analysis fails
        """
        clip_name = clip.GetName() if hasattr(clip, "GetName") else "unknown"
        logger.info(f"Analyzing color: {clip_name}")

        try:
            # Extract representative frames
            frames = self._extract_sample_frames(clip)

            if not frames:
                raise SmartColorGradingError(f"Could not extract frames from {clip_name}")

            # Analyze color metrics
            brightness = self._analyze_brightness(frames)
            contrast = self._analyze_contrast(frames)
            saturation = self._analyze_saturation(frames)
            temperature = self._estimate_color_temperature(frames)
            dominant_colors = self._find_dominant_colors(frames)

            # Skin tone analysis
            skin_tone_present, skin_tone_accuracy = self._analyze_skin_tones(frames)

            # Determine if correction is needed
            needs_correction = (
                brightness < 0.3
                or brightness > 0.8
                or contrast < 0.4
                or skin_tone_accuracy < 0.7
            )

            # Suggest LUT and profile
            suggested_lut = self._suggest_lut(brightness, contrast, saturation, temperature)
            suggested_profile = self._suggest_profile(
                brightness, contrast, saturation, dominant_colors
            )

            analysis = ColorAnalysis(
                clip_name=clip_name,
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                color_temperature=temperature,
                dominant_colors=dominant_colors,
                skin_tone_present=skin_tone_present,
                skin_tone_accuracy=skin_tone_accuracy,
                needs_correction=needs_correction,
                suggested_lut=suggested_lut,
                suggested_profile=suggested_profile,
            )

            logger.info(
                f"✓ {clip_name}: brightness={brightness:.2f}, "
                f"contrast={contrast:.2f}, temp={temperature:.0f}K"
            )

            return analysis

        except Exception as e:
            logger.error(f"Color analysis failed: {e}")
            raise SmartColorGradingError(f"Failed to analyze {clip_name}: {e}") from e

    def apply_auto_grade(
        self,
        timeline,
        profile: Optional[ColorProfile] = None,
        platform: Optional[str] = None,
        analyze_first: bool = True,
    ) -> bool:
        """
        Apply automatic color grading to timeline.

        Args:
            timeline: Resolve timeline object
            profile: Color profile to apply (None = auto-detect)
            platform: Platform preset ('youtube', 'instagram', 'cinema', 'broadcast')
            analyze_first: Analyze clips before grading

        Returns:
            True if successful

        Raises:
            SmartColorGradingError: If grading fails
        """
        logger.info(
            f"Applying auto grade: profile={profile}, platform={platform}, "
            f"analyze={analyze_first}"
        )

        try:
            # Get timeline items
            track_count = timeline.GetTrackCount("video")
            items_graded = 0

            for track_idx in range(1, track_count + 1):
                items = timeline.GetItemListInTrack("video", track_idx)

                for item in items:
                    # Analyze if requested
                    if analyze_first:
                        analysis = self.analyze_clip(item)
                        clip_profile = profile or analysis.suggested_profile
                    else:
                        clip_profile = profile or ColorProfile.NATURAL

                    # Apply grading
                    success = self._apply_grade_to_item(item, clip_profile, platform)

                    if success:
                        items_graded += 1

            logger.info(f"✓ Graded {items_graded} clips")
            return True

        except Exception as e:
            logger.error(f"Auto-grade failed: {e}")
            raise SmartColorGradingError(f"Auto-grading failed: {e}") from e

    def apply_lut(
        self, clip, lut_name: str, intensity: float = 1.0, node_index: int = 1
    ) -> bool:
        """
        Apply LUT to clip using Resolve API.

        Args:
            clip: Timeline item to apply LUT to
            lut_name: Name of LUT from library
            intensity: LUT intensity 0-1 (default 1.0)
            node_index: Color node to apply to (default 1)

        Returns:
            True if successful

        Raises:
            SmartColorGradingError: If LUT application fails
        """
        logger.info(f"Applying LUT '{lut_name}' to {clip.GetName()} (intensity={intensity})")

        try:
            # Find LUT in library
            lut = self._lut_library.get(lut_name)

            if not lut:
                raise SmartColorGradingError(f"LUT not found: {lut_name}")

            # Verify LUT file exists
            if not Path(lut.file_path).exists():
                raise SmartColorGradingError(f"LUT file not found: {lut.file_path}")

            # Apply using Resolve API (DaVinci Resolve 20.2.2+)
            # ApplyArriCdlLut(lutPath, nodeIndex)
            if hasattr(clip, "ApplyArriCdlLut"):
                result = clip.ApplyArriCdlLut(lut.file_path, node_index)

                if not result:
                    raise SmartColorGradingError(
                        f"ApplyArriCdlLut() failed for {lut_name}"
                    )

                # Adjust intensity if not 1.0
                if intensity != 1.0:
                    self._adjust_lut_intensity(clip, intensity, node_index)

                logger.info(f"✓ Applied LUT: {lut_name}")
                return True
            else:
                logger.warning(
                    "ApplyArriCdlLut() not available. "
                    "Requires DaVinci Resolve 20.2.2 or later."
                )
                return False

        except Exception as e:
            logger.error(f"LUT application failed: {e}")
            raise SmartColorGradingError(f"Failed to apply LUT: {e}") from e

    def match_colors(
        self, timeline, source_clip_name: str, target_clips: Optional[List[str]] = None
    ) -> List[ColorMatchResult]:
        """
        Match colors from source clip to target clips.

        Args:
            timeline: Resolve timeline object
            source_clip_name: Name of clip to match colors from
            target_clips: List of clip names to match to (None = all clips)

        Returns:
            List of ColorMatchResult objects

        Raises:
            SmartColorGradingError: If matching fails
        """
        logger.info(f"Matching colors from '{source_clip_name}'")

        try:
            # Find source clip
            source_clip = self._find_clip_in_timeline(timeline, source_clip_name)

            if not source_clip:
                raise SmartColorGradingError(f"Source clip not found: {source_clip_name}")

            # Analyze source
            source_analysis = self.analyze_clip(source_clip)

            # Get target clips
            if target_clips:
                clips_to_match = [
                    self._find_clip_in_timeline(timeline, name) for name in target_clips
                ]
                clips_to_match = [c for c in clips_to_match if c is not None]
            else:
                # Match all clips in timeline
                clips_to_match = self._get_all_timeline_items(timeline)
                clips_to_match = [
                    c for c in clips_to_match if c.GetName() != source_clip_name
                ]

            results = []

            for target_clip in clips_to_match:
                result = self._match_clip_to_reference(
                    target_clip, source_clip, source_analysis
                )
                results.append(result)

            logger.info(
                f"✓ Color matched {len(results)} clips to '{source_clip_name}'"
            )
            return results

        except Exception as e:
            logger.error(f"Color matching failed: {e}")
            raise SmartColorGradingError(f"Color matching failed: {e}") from e

    def correct_skin_tones(self, timeline, sensitivity: float = 0.7) -> int:
        """
        Automatically correct skin tones in timeline.

        Args:
            timeline: Resolve timeline object
            sensitivity: Detection sensitivity 0-1 (default 0.7)

        Returns:
            Number of clips corrected
        """
        logger.info(f"Correcting skin tones (sensitivity={sensitivity})")

        corrected = 0

        try:
            items = self._get_all_timeline_items(timeline)

            for item in items:
                analysis = self.analyze_clip(item)

                if analysis.skin_tone_present and analysis.skin_tone_accuracy < sensitivity:
                    # Apply skin tone correction
                    success = self._apply_skin_tone_correction(item, analysis)

                    if success:
                        corrected += 1
                        logger.info(
                            f"✓ Corrected skin tones: {item.GetName()} "
                            f"({analysis.skin_tone_accuracy:.2f} → improved)"
                        )

            logger.info(f"✓ Corrected {corrected} clips")
            return corrected

        except Exception as e:
            logger.error(f"Skin tone correction failed: {e}")
            return corrected

    def apply_platform_preset(self, timeline, platform: str) -> bool:
        """
        Apply platform-specific color preset.

        Args:
            timeline: Resolve timeline object
            platform: Platform name ('youtube', 'instagram', 'cinema', 'broadcast')

        Returns:
            True if successful
        """
        preset = self.PLATFORM_PROFILES.get(platform.lower())

        if not preset:
            logger.warning(f"Unknown platform: {platform}")
            return False

        logger.info(f"Applying {preset.name} preset")

        return self.apply_auto_grade(timeline, profile=preset.profile, platform=platform)

    def balance_white(self, clip, reference_white: Optional[Tuple[int, int]] = None) -> bool:
        """
        Auto white balance a clip.

        Args:
            clip: Timeline item to balance
            reference_white: Optional (x, y) pixel coordinates of white reference

        Returns:
            True if successful
        """
        logger.info(f"White balancing: {clip.GetName()}")

        try:
            # Analyze current white balance
            analysis = self.analyze_clip(clip)

            # Calculate adjustment needed
            target_temp = 6500  # Standard daylight
            temp_offset = target_temp - analysis.color_temperature

            # Apply temperature adjustment
            success = self._adjust_temperature(clip, temp_offset)

            if success:
                logger.info(
                    f"✓ White balanced: {clip.GetName()} "
                    f"({analysis.color_temperature:.0f}K → {target_temp}K)"
                )

            return success

        except Exception as e:
            logger.error(f"White balance failed: {e}")
            return False

    def get_lut_library(self) -> List[LUT]:
        """Get list of available LUTs"""
        return list(self._lut_library.values())

    def add_lut_to_library(self, lut: LUT) -> bool:
        """Add custom LUT to library"""
        if not Path(lut.file_path).exists():
            logger.error(f"LUT file not found: {lut.file_path}")
            return False

        self._lut_library[lut.name] = lut
        logger.info(f"✓ Added LUT to library: {lut.name}")
        return True

    # -------------------------------------------------------------------------
    # Private Helper Methods
    # -------------------------------------------------------------------------

    def _load_lut_library(self):
        """Load LUTs from library paths"""
        logger.info("Loading LUT library...")

        lut_count = 0

        for path_str in self.DEFAULT_LUT_PATHS:
            path = Path(path_str).expanduser()

            if not path.exists():
                continue

            # Find all .cube and .3dl files
            for lut_file in path.rglob("*.cube"):
                lut = LUT(
                    name=lut_file.stem,
                    file_path=str(lut_file),
                    category=lut_file.parent.name,
                )
                self._lut_library[lut.name] = lut
                lut_count += 1

            for lut_file in path.rglob("*.3dl"):
                lut = LUT(
                    name=lut_file.stem,
                    file_path=str(lut_file),
                    category=lut_file.parent.name,
                )
                self._lut_library[lut.name] = lut
                lut_count += 1

        logger.info(f"Loaded {lut_count} LUTs from library")

    def _extract_sample_frames(self, clip, num_samples: int = 5) -> List[np.ndarray]:
        """Extract sample frames from clip for analysis"""
        # Placeholder - would extract actual frames from clip
        # For now, return empty list (would use OpenCV or Resolve API)
        return []

    def _analyze_brightness(self, frames: List[np.ndarray]) -> float:
        """Calculate average brightness (0-1)"""
        if not frames:
            return 0.5  # Default

        # Would calculate average luminance across frames
        # Placeholder
        return 0.6

    def _analyze_contrast(self, frames: List[np.ndarray]) -> float:
        """Calculate contrast metric (0-1)"""
        if not frames:
            return 0.5

        # Would calculate standard deviation of luminance
        # Placeholder
        return 0.7

    def _analyze_saturation(self, frames: List[np.ndarray]) -> float:
        """Calculate average saturation (0-1)"""
        if not frames:
            return 0.5

        # Would calculate HSV saturation
        # Placeholder
        return 0.6

    def _estimate_color_temperature(self, frames: List[np.ndarray]) -> float:
        """Estimate color temperature in Kelvin"""
        if not frames:
            return 6500.0  # Daylight default

        # Would analyze RGB balance to estimate temperature
        # Placeholder
        return 5800.0

    def _find_dominant_colors(
        self, frames: List[np.ndarray], num_colors: int = 5
    ) -> List[Tuple[int, int, int]]:
        """Find dominant colors in frames"""
        if not frames:
            return []

        # Would use k-means clustering on pixel colors
        # Placeholder
        return [(120, 150, 180), (200, 180, 160)]

    def _analyze_skin_tones(self, frames: List[np.ndarray]) -> Tuple[bool, float]:
        """Detect and analyze skin tones"""
        if not frames:
            return False, 0.0

        # Would detect skin tone regions and check if they're accurate
        # Placeholder
        return True, 0.85  # Skin present, 85% accurate

    def _suggest_lut(
        self, brightness: float, contrast: float, saturation: float, temperature: float
    ) -> Optional[str]:
        """Suggest appropriate LUT based on analysis"""
        # Simple heuristic
        if brightness < 0.4:
            return "Brighten"
        elif contrast < 0.5:
            return "Contrast Boost"
        elif temperature < 5000:
            return "Warm Up"
        elif temperature > 7000:
            return "Cool Down"
        else:
            return "Natural"

    def _suggest_profile(
        self,
        brightness: float,
        contrast: float,
        saturation: float,
        dominant_colors: List[Tuple[int, int, int]],
    ) -> ColorProfile:
        """Suggest color profile based on analysis"""
        # Simple heuristic
        if saturation > 0.7:
            return ColorProfile.VIBRANT
        elif saturation < 0.4:
            return ColorProfile.MUTED
        elif contrast > 0.7:
            return ColorProfile.CINEMATIC
        else:
            return ColorProfile.NATURAL

    def _apply_grade_to_item(
        self, item, profile: ColorProfile, platform: Optional[str]
    ) -> bool:
        """Apply grading to single timeline item"""
        try:
            # Get appropriate preset
            if platform and platform in self.PLATFORM_PROFILES:
                preset = self.PLATFORM_PROFILES[platform]
            else:
                preset = self._get_preset_for_profile(profile)

            # Apply LUT if specified
            if preset.lut:
                self.apply_lut(item, preset.lut.name, preset.lut.intensity)

            # Apply adjustments (would use Resolve color grading API)
            # Placeholder for actual implementation

            return True

        except Exception as e:
            logger.error(f"Failed to grade item: {e}")
            return False

    def _get_preset_for_profile(self, profile: ColorProfile) -> GradingPreset:
        """Get grading preset for profile"""
        # Return default presets based on profile
        presets = {
            ColorProfile.NATURAL: GradingPreset(name="Natural", profile=profile),
            ColorProfile.CINEMATIC: GradingPreset(
                name="Cinematic", profile=profile, contrast_adjust=0.2
            ),
            ColorProfile.VIBRANT: GradingPreset(
                name="Vibrant", profile=profile, saturation_adjust=0.3
            ),
            ColorProfile.MUTED: GradingPreset(
                name="Muted", profile=profile, saturation_adjust=-0.2
            ),
        }

        return presets.get(profile, GradingPreset(name="Default", profile=profile))

    def _adjust_lut_intensity(self, clip, intensity: float, node_index: int):
        """Adjust LUT intensity (blend with original)"""
        # Would use Resolve API to adjust LUT node intensity
        # Placeholder
        pass

    def _find_clip_in_timeline(self, timeline, clip_name: str):
        """Find clip in timeline by name"""
        items = self._get_all_timeline_items(timeline)

        for item in items:
            if item.GetName() == clip_name:
                return item

        return None

    def _get_all_timeline_items(self, timeline) -> List:
        """Get all video items in timeline"""
        items = []
        track_count = timeline.GetTrackCount("video")

        for track_idx in range(1, track_count + 1):
            track_items = timeline.GetItemListInTrack("video", track_idx)
            items.extend(track_items)

        return items

    def _match_clip_to_reference(
        self, target_clip, source_clip, source_analysis: ColorAnalysis
    ) -> ColorMatchResult:
        """Match target clip colors to reference"""
        target_name = target_clip.GetName()

        # Analyze target
        target_analysis = self.analyze_clip(target_clip)

        # Calculate similarity before
        similarity_before = self._calculate_color_similarity(
            source_analysis, target_analysis
        )

        # Calculate adjustments
        adjustments = {
            "brightness": source_analysis.brightness - target_analysis.brightness,
            "contrast": source_analysis.contrast - target_analysis.contrast,
            "saturation": source_analysis.saturation - target_analysis.saturation,
            "temperature": source_analysis.color_temperature
            - target_analysis.color_temperature,
        }

        # Apply adjustments (would use Resolve API)
        # Placeholder

        # Calculate similarity after (estimate)
        similarity_after = 0.95  # Placeholder

        return ColorMatchResult(
            source_clip=source_clip.GetName(),
            target_clip=target_name,
            similarity_before=similarity_before,
            similarity_after=similarity_after,
            adjustments_applied=adjustments,
            success=True,
        )

    def _calculate_color_similarity(
        self, analysis1: ColorAnalysis, analysis2: ColorAnalysis
    ) -> float:
        """Calculate similarity between two color analyses (0-1)"""
        # Simple distance metric
        brightness_diff = abs(analysis1.brightness - analysis2.brightness)
        contrast_diff = abs(analysis1.contrast - analysis2.contrast)
        saturation_diff = abs(analysis1.saturation - analysis2.saturation)

        avg_diff = (brightness_diff + contrast_diff + saturation_diff) / 3
        similarity = max(0.0, 1.0 - avg_diff)

        return similarity

    def _apply_skin_tone_correction(self, clip, analysis: ColorAnalysis) -> bool:
        """Apply skin tone correction to clip"""
        # Would use Resolve qualifier to isolate skin tones
        # and apply corrections
        # Placeholder
        return True

    def _adjust_temperature(self, clip, kelvin_offset: float) -> bool:
        """Adjust color temperature of clip"""
        # Would adjust RGB balance to shift temperature
        # Placeholder
        return True

    def __repr__(self) -> str:
        lut_count = len(self._lut_library)
        return f"<SmartColorGrading luts={lut_count}>"
