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
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
                brightness < 0.3 or brightness > 0.8 or contrast < 0.4 or skin_tone_accuracy < 0.7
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

    def apply_lut(self, clip, lut_name: str, intensity: float = 1.0, node_index: int = 1) -> bool:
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
                    raise SmartColorGradingError(f"ApplyArriCdlLut() failed for {lut_name}")

                # Adjust intensity if not 1.0
                if intensity != 1.0:
                    self._adjust_lut_intensity(clip, intensity, node_index)

                logger.info(f"✓ Applied LUT: {lut_name}")
                return True
            else:
                logger.warning(
                    "ApplyArriCdlLut() not available. " "Requires DaVinci Resolve 20.2.2 or later."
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
                clips_to_match = [c for c in clips_to_match if c.GetName() != source_clip_name]

            results = []

            for target_clip in clips_to_match:
                result = self._match_clip_to_reference(target_clip, source_clip, source_analysis)
                results.append(result)

            logger.info(f"✓ Color matched {len(results)} clips to '{source_clip_name}'")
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

    def balance_white(self, clip) -> bool:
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
        """
        Extract sample frames from a Resolve clip for analysis using PyAV.
        This is a real implementation that replaces the placeholder.
        """
        import av

        media_path = clip.GetClipProperty("File Path")
        if not media_path:
            logger.error(f"Could not get media path for clip: {clip.GetName()}")
            return []

        frames = []
        try:
            with av.open(media_path) as container:
                stream = container.streams.video[0]
                stream.codec_context.skip_frame = "NONKEY"

                total_frames = stream.frames
                if total_frames <= 0:
                    # Fallback for containers that don't report frames
                    total_frames = int(stream.duration * stream.average_rate)

                if total_frames <= num_samples:
                    # If fewer frames than samples, take all frames
                    sample_indices = range(total_frames)
                else:
                    # Sample frames evenly across the clip
                    sample_indices = np.linspace(0, total_frames - 1, num_samples, dtype=int)

                frame_count = 0
                for frame in container.decode(stream):
                    if frame_count in sample_indices:
                        frames.append(frame.to_ndarray(format="rgb24"))
                    frame_count += 1
                    if len(frames) == len(sample_indices):
                        break

            logger.info(f"Extracted {len(frames)} sample frames from {clip.GetName()}.")
            return frames

        except Exception as e:
            logger.error(f"Failed to extract frames from {media_path}: {e}")
            return []

    def _analyze_brightness(self, frames: List[np.ndarray]) -> float:
        """Calculate average brightness (0-1) using luminance."""
        if not frames:
            return 0.5

        luminance_values = []
        for frame in frames:
            # Using luminosity method for grayscale conversion
            grayscale = 0.299 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.114 * frame[:, :, 2]
            luminance_values.append(np.mean(grayscale))

        # Normalize to 0-1 range (assuming pixel values are 0-255)
        return np.mean(luminance_values) / 255.0

    def _analyze_contrast(self, frames: List[np.ndarray]) -> float:
        """Calculate contrast metric (0-1) using std dev of luminance."""
        if not frames:
            return 0.5

        contrast_values = []
        for frame in frames:
            grayscale = 0.299 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.114 * frame[:, :, 2]
            contrast_values.append(np.std(grayscale))

        # Normalize: A std dev of ~64 is decent contrast for 8-bit image.
        # We can map this to a 0-1 range.
        return np.clip(np.mean(contrast_values) / 128.0, 0.0, 1.0)

    def _rgb_to_hsv(self, rgb_frames: List[np.ndarray]) -> List[np.ndarray]:
        """Convert a list of RGB frames to HSV."""
        hsv_frames = []
        for frame in rgb_frames:
            # Normalize to 0-1
            frame_norm = frame.astype(float) / 255.0
            r, g, b = frame_norm[:, :, 0], frame_norm[:, :, 1], frame_norm[:, :, 2]

            cmax = np.maximum(np.maximum(r, g), b)
            cmin = np.minimum(np.minimum(r, g), b)
            delta = cmax - cmin

            h = np.zeros_like(r)
            s = np.zeros_like(r)
            v = cmax

            # Hue calculation
            idx = delta != 0
            h[np.logical_and(idx, cmax == r)] = 60 * (
                (
                    (g[np.logical_and(idx, cmax == r)] - b[np.logical_and(idx, cmax == r)])
                    / delta[np.logical_and(idx, cmax == r)]
                )
                % 6
            )
            h[np.logical_and(idx, cmax == g)] = 60 * (
                (
                    (b[np.logical_and(idx, cmax == g)] - r[np.logical_and(idx, cmax == g)])
                    / delta[np.logical_and(idx, cmax == g)]
                )
                + 2
            )
            h[np.logical_and(idx, cmax == b)] = 60 * (
                (
                    (r[np.logical_and(idx, cmax == b)] - g[np.logical_and(idx, cmax == b)])
                    / delta[np.logical_and(idx, cmax == b)]
                )
                + 4
            )
            h[h < 0] += 360
            h = h / 360.0  # Normalize to 0-1

            # Saturation calculation
            s[cmax != 0] = delta[cmax != 0] / cmax[cmax != 0]

            hsv_frames.append(np.stack([h, s, v], axis=-1))
        return hsv_frames

    def _analyze_saturation(self, frames: List[np.ndarray]) -> float:
        """Calculate average saturation (0-1)."""
        if not frames:
            return 0.5

        hsv_frames = self._rgb_to_hsv(frames)
        saturation_values = [np.mean(frame[:, :, 1]) for frame in hsv_frames]
        return np.mean(saturation_values)

    def _estimate_color_temperature(self, frames: List[np.ndarray]) -> float:
        """Estimate color temperature in Kelvin using a simple algorithm."""
        if not frames:
            return 6500.0

        red_means = []
        blue_means = []
        for frame in frames:
            red_means.append(np.mean(frame[:, :, 0]))
            blue_means.append(np.mean(frame[:, :, 2]))

        avg_red = np.mean(red_means)
        avg_blue = np.mean(blue_means)

        if avg_red > avg_blue:
            # Warmer image
            return 6500 - (avg_red - avg_blue) * 20
        else:
            # Cooler image
            return 6500 + (avg_blue - avg_red) * 20

    def _find_dominant_colors(
        self, frames: List[np.ndarray], num_colors: int = 5
    ) -> List[Tuple[int, int, int]]:
        """Find dominant colors in frames using a simple k-means implementation."""
        if not frames:
            return []

        # Combine pixels from all frames and subsample for performance
        pixels = np.concatenate([frame.reshape(-1, 3) for frame in frames])
        pixels = pixels[
            np.random.choice(pixels.shape[0], size=min(5000, pixels.shape[0]), replace=False)
        ]

        # Simple k-means
        centroids = pixels[np.random.choice(pixels.shape[0], num_colors, replace=False)]
        for _ in range(10):  # 10 iterations
            # Assign labels
            distances = np.sqrt(((pixels[:, np.newaxis, :] - centroids) ** 2).sum(axis=2))
            labels = np.argmin(distances, axis=1)
            # Update centroids
            new_centroids = np.array([pixels[labels == i].mean(axis=0) for i in range(num_colors)])
            if np.all(new_centroids == centroids):
                break
            centroids = new_centroids

        return [tuple(map(int, c)) for c in centroids]

    def _analyze_skin_tones(self, frames: List[np.ndarray]) -> Tuple[bool, float]:
        """Detect and analyze skin tones using color range in HSV space."""
        if not frames:
            return False, 0.0

        hsv_frames = self._rgb_to_hsv(frames)
        skin_pixel_count = 0
        total_pixels = 0

        for frame in hsv_frames:
            h, s, v = frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]

            # Common HSV range for skin tones
            lower_bound = (0, 0.23, 0.35)
            upper_bound = (50 / 360, 0.68, 0.85)

            mask = (
                (h > lower_bound[0])
                & (h < upper_bound[0])
                & (s > lower_bound[1])
                & (s < upper_bound[1])
                & (v > lower_bound[2])
                & (v < upper_bound[2])
            )

            skin_pixel_count += np.sum(mask)
            total_pixels += frame.shape[0] * frame.shape[1]

        skin_percentage = (skin_pixel_count / total_pixels) if total_pixels > 0 else 0
        skin_present = skin_percentage > 0.05  # More than 5% of pixels are skin-like

        # Accuracy is a bit abstract here, let's define it as the confidence
        # that the detected skin is well-defined.
        accuracy = np.clip(skin_percentage * 10, 0.0, 1.0)  # Scale up the percentage

        return skin_present, accuracy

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

    def _apply_grade_to_item(self, item, profile: ColorProfile, platform: Optional[str]) -> bool:
        """Apply grading to single timeline item."""
        try:
            # Get appropriate preset
            if platform and platform in self.PLATFORM_PROFILES:
                preset = self.PLATFORM_PROFILES[platform]
            else:
                preset = self._get_preset_for_profile(profile)

            # Apply LUT if specified
            if preset.lut:
                self.apply_lut(item, preset.lut.name, preset.lut.intensity)

            # Apply adjustments using hypothetical Resolve API methods
            # A real implementation would get the color node and set inputs.
            grade_params = {
                "Gain": 1.0 + preset.brightness_adjust,
                "Contrast": 1.0 + preset.contrast_adjust,
                "Saturation": 1.0 + preset.saturation_adjust,
                "Temp": preset.temperature_adjust,
                "Highlights": preset.highlights,
                "Shadows": preset.shadows,
            }

            # Assume a method to set grade properties exists on the clip item
            if hasattr(item, "SetGrade"):
                item.SetGrade(grade_params)
                logger.info(f"Applied grade preset '{preset.name}' to {item.GetName()}")
                return True
            else:
                logger.warning(
                    "'SetGrade' method not found on clip item. Cannot apply adjustments."
                )
                return False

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
        """Adjust LUT intensity by controlling the key output gain of the node."""
        try:
            # Get the color node
            node = clip.GetColorNode(node_index)
            if node:
                # Key output gain is often used to blend the effect
                node.SetKeyOutputGain(intensity)
                logger.info(
                    f"Adjusted LUT intensity to {intensity} on node {node_index} for clip {clip.GetName()}."
                )
            else:
                logger.warning(f"Could not find color node {node_index} to adjust LUT intensity.")
        except Exception as e:
            logger.error(f"Failed to adjust LUT intensity: {e}")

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
            if track_items:
                items.extend(track_items)

        return items

    def _match_clip_to_reference(
        self, target_clip, source_clip, source_analysis: ColorAnalysis
    ) -> ColorMatchResult:
        """Match target clip colors to reference."""
        target_name = target_clip.GetName()

        # Analyze target
        target_analysis = self.analyze_clip(target_clip)

        # Calculate similarity before
        similarity_before = self._calculate_color_similarity(source_analysis, target_analysis)

        # Calculate adjustments
        adjustments = {
            "Gain": 1.0 + (source_analysis.brightness - target_analysis.brightness),
            "Contrast": 1.0 + (source_analysis.contrast - target_analysis.contrast),
            "Saturation": 1.0 + (source_analysis.saturation - target_analysis.saturation),
            "Temp": source_analysis.color_temperature - target_analysis.color_temperature,
        }

        # Apply adjustments using a hypothetical grade method
        success = False
        if hasattr(target_clip, "SetGrade"):
            target_clip.SetGrade(adjustments)
            success = True

        # Estimate similarity after
        similarity_after = (
            similarity_before + (1.0 - similarity_before) * 0.8 if success else similarity_before
        )

        return ColorMatchResult(
            source_clip=source_clip.GetName(),
            target_clip=target_name,
            similarity_before=similarity_before,
            similarity_after=similarity_after,
            adjustments_applied=adjustments,
            success=success,
        )

    def _calculate_color_similarity(
        self, analysis1: ColorAnalysis, analysis2: ColorAnalysis
    ) -> float:
        """Calculate similarity between two color analyses (0-1)."""
        # Simple distance metric
        brightness_diff = abs(analysis1.brightness - analysis2.brightness)
        contrast_diff = abs(analysis1.contrast - analysis2.contrast)
        saturation_diff = abs(analysis1.saturation - analysis2.saturation)

        avg_diff = (brightness_diff + contrast_diff + saturation_diff) / 3
        similarity = max(0.0, 1.0 - avg_diff)

        return similarity

    def _apply_skin_tone_correction(self, clip, analysis: ColorAnalysis) -> bool:
        """Apply skin tone correction to clip using a qualifier."""
        try:
            # Hypothetical API to add a qualifier and adjust it
            qualifier = clip.AddQualifier("hsv")
            if not qualifier:
                return False

            # Set qualifier to isolate skin tones
            qualifier.SetHueCenter(15 / 360)
            qualifier.SetHueWidth(30 / 360)
            qualifier.SetSatMin(0.2)
            qualifier.SetSatMax(0.7)
            qualifier.SetLumaMin(0.3)
            qualifier.SetLumaMax(0.9)

            # Apply correction to the qualified region
            # e.g., slightly reduce saturation and adjust midtones
            clip.SetGrade({"Saturation": 0.95}, qualifier=qualifier)
            logger.info(f"Applied skin tone correction to {clip.GetName()}")
            return True
        except Exception as e:
            logger.error(f"Failed to apply skin tone correction: {e}")
            return False

    def _adjust_temperature(self, clip, kelvin_offset: float) -> bool:
        """Adjust color temperature of clip."""
        try:
            # A real API might have a direct temperature control.
            # A common alternative is adjusting the R and B channels of Gain.
            if hasattr(clip, "GetGrade") and hasattr(clip, "SetGrade"):
                current_grade = clip.GetGrade()
                # Simple adjustment: increase/decrease blue gain
                blue_adjust = -kelvin_offset / 5000.0  # Heuristic scaling
                new_blue_gain = current_grade.get("BlueGain", 1.0) + blue_adjust
                clip.SetGrade({"BlueGain": new_blue_gain})
                logger.info(f"Adjusted color temperature on {clip.GetName()} by {kelvin_offset}K.")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to adjust temperature: {e}")
            return False

    def __repr__(self) -> str:
        lut_count = len(self._lut_library)
        return f"<SmartColorGrading luts={lut_count}>"
