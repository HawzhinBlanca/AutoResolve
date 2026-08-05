"""
Centralized Pydantic settings for AutoResolve.

Loads configuration from environment variables, with defaults from .ini files.
"""

from pydantic import BaseSettings, Field


class TranscribeSettings(BaseSettings):
    model: str = Field("medium", description="Transcription model size")
    compute_type: str = Field("int8", description="Compute type for transcription")
    vad: bool = Field(True, description="Enable Voice Activity Detection")
    lang: str = Field("auto", description="Language for transcription")
    max_gap_s: float = Field(0.6, description="Maximum gap in seconds")


class SilenceSettings(BaseSettings):
    rms_thresh_db: float = Field(-34.0, description="RMS threshold in dB for silence detection")
    min_silence_s: float = Field(0.35, description="Minimum duration of silence in seconds")
    min_keep_s: float = Field(0.40, description="Minimum duration of speech to keep in seconds")
    pad_s: float = Field(0.05, description="Padding in seconds for speech segments")


class ShortsSettings(BaseSettings):
    target: int = Field(60, description="Target duration of shorts in seconds")
    min_seg: float = Field(3.0, description="Minimum segment duration in seconds")
    max_seg: float = Field(18.0, description="Maximum segment duration in seconds")
    topk: int = Field(12, description="Number of top segments to consider")
    use_director: bool = Field(True, description="Use director analysis for shorts creation")
    caption_burn: bool = Field(False, description="Burn captions into shorts")


class ResolveSettings(BaseSettings):
    mode: str = Field("auto", description="Resolve API mode")
    project: str = Field("AutoResolve_v3", description="Default Resolve project name")
    fps: int = Field(30, description="Default FPS for Resolve timelines")


class BrollSettings(BaseSettings):
    track_name: str = Field("BROLL", description="Name of the B-roll track")
    max_overlay_s: float = Field(7.0, description="Maximum duration of B-roll overlay in seconds")
    min_gap_s: float = Field(4.0, description="Minimum gap between B-roll clips in seconds")
    dissolve_s: float = Field(0.25, description="Duration of B-roll dissolve transition in seconds")
    prefer_no_dialog: bool = Field(True, description="Prefer B-roll clips with no dialogue")


class GeminiSettings(BaseSettings):
    """Direct Google AI (Gemini) configuration — primary cloud AI provider."""

    enabled: bool = Field(True, description="Enable direct Gemini API")
    api_key_env: str = Field(
        "GOOGLE_AI_API_KEY", description="Environment variable for Google AI API key"
    )
    model: str = Field("gemini-2.5-pro", description="Gemini model name")
    video_max_duration_s: int = Field(3600, description="Max video duration in seconds")
    proxy_resolution: int = Field(720, description="Downscale resolution before upload")
    cache_dir: str = Field("artifacts/cache/gemini", description="Cache directory for Gemini")
    daily_usd_cap: float = Field(10.00, description="Daily USD cap for Gemini")
    max_calls_per_video: int = Field(3, description="Maximum Gemini calls per video")
    request_timeout_s: int = Field(120, description="Request timeout in seconds")


class OpenRouterSettings(BaseSettings):
    enabled: bool = Field(True, description="Enable OpenRouter integration")
    base_url: str = Field("https://openrouter.ai/api/v1", description="OpenRouter API base URL")
    api_key_env: str = Field(
        "OPENROUTER_API_KEY", description="Environment variable for OpenRouter API key"
    )
    app_referrer: str = Field(
        "https://autoresolve.app", description="Application referrer for OpenRouter"
    )
    app_title: str = Field("AutoResolve v4.0", description="Application title for OpenRouter")
    narrative_model: str = Field(
        "google/gemini-2.5-pro-preview", description="Narrative model for OpenRouter"
    )
    reasoning_model: str = Field(
        "google/gemini-2.5-pro-preview", description="Reasoning model for OpenRouter"
    )
    vision_model: str = Field(
        "google/gemini-2.5-pro-preview", description="Vision model for OpenRouter"
    )
    max_input_tokens: int = Field(8000, description="Maximum input tokens for OpenRouter")
    max_output_tokens: int = Field(8000, description="Maximum output tokens for OpenRouter")
    request_timeout_s: int = Field(120, description="Request timeout in seconds for OpenRouter")
    daily_usd_cap: float = Field(10.00, description="Daily USD cap for OpenRouter")
    max_calls_per_video: int = Field(6, description="Maximum OpenRouter calls per video")
    target_api_sec_per_min: float = Field(
        3.0, description="Target API seconds per minute for OpenRouter"
    )


class OpsSettings(BaseSettings):
    transcribe: TranscribeSettings = TranscribeSettings()
    silence: SilenceSettings = SilenceSettings()
    shorts: ShortsSettings = ShortsSettings()
    resolve: ResolveSettings = ResolveSettings()
    broll: BrollSettings = BrollSettings()
    gemini: GeminiSettings = GeminiSettings()
    openrouter: OpenRouterSettings = OpenRouterSettings()



class EmbeddingsSettings(BaseSettings):
    default_model: str = Field("clip", description="Default embedding model")
    backend: str = Field("mps", description="Embedding backend")
    fps: float = Field(1.0, description="FPS for embedding")
    window: int = Field(16, description="Window size for embedding")
    crop: int = Field(256, description="Crop size for embedding")
    max_rss_gb: int = Field(16, description="Maximum RSS memory in GB for embedding")
    cache_dir: str = Field("artifacts/cache", description="Cache directory for embeddings")
    strategy: str = Field("temp_attn", description="Embedding strategy")
    max_segments: int = Field(500, description="Maximum segments for embedding")
    seed: int = Field(1234, description="Random seed for embedding")


class DirectorGlobalSettings(BaseSettings):
    seed: int = Field(1234, description="Random seed for director")
    fps: float = Field(2.0, description="FPS for director analysis")
    window: int = Field(16, description="Window size for director analysis")
    iou_threshold: float = Field(0.5, description="IoU threshold for director evaluation")


class DirectorNarrativeSettings(BaseSettings):
    stable_momentum: float = Field(0.10, description="Stable momentum for narrative analysis")
    spike_momentum: float = Field(0.80, description="Spike momentum for narrative analysis")
    novelty_thresh: float = Field(0.30, description="Novelty threshold for narrative analysis")
    high_energy_pct: int = Field(75, description="High energy percentile for narrative analysis")


class DirectorEmotionSettings(BaseSettings):
    w_posture: float = Field(0.30, description="Weight for posture in emotion analysis")
    w_gesture: float = Field(0.40, description="Weight for gesture in emotion analysis")
    w_prox: float = Field(0.30, description="Weight for proximity in emotion analysis")
    tension_peak: float = Field(0.70, description="Tension peak threshold for emotion analysis")
    tension_plateau_len: int = Field(3, description="Tension plateau length for emotion analysis")


class DirectorRhythmSettings(BaseSettings):
    merge_gap: float = Field(0.40, description="Merge gap in seconds for rhythm analysis")


class DirectorSettings(BaseSettings):
    global_settings: DirectorGlobalSettings = Field(
        default_factory=DirectorGlobalSettings, alias="global"
    )
    narrative: DirectorNarrativeSettings = DirectorNarrativeSettings()
    emotion: DirectorEmotionSettings = DirectorEmotionSettings()
    rhythm: DirectorRhythmSettings = DirectorRhythmSettings()


class Settings(BaseSettings):
    ops: OpsSettings = OpsSettings()
    embeddings: EmbeddingsSettings = EmbeddingsSettings()
    director: DirectorSettings = DirectorSettings()

    class Config:
        env_nested_delimiter = "__"


settings = Settings()
