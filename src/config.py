import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "qwen").strip().lower()

    # Qwen / JarvisLabs OpenAI-compatible settings
    qwen_base_url: str = os.getenv("QWEN_BASE_URL", "http://localhost:8080/v1")
    qwen_api_key: str = os.getenv("QWEN_API_KEY", "not-needed")
    qwen_model: str = os.getenv("QWEN_MODEL", "qwen3-30b-a3b")
    qwen_max_context: int = int(os.getenv("QWEN_MAX_CONTEXT", "32768"))

    # Gemini settings
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    # Voice cloning settings (multi-sample + 4GB RTX 3050 friendly)
    enable_voice_cloning: bool = _env_bool("ENABLE_VOICE_CLONING", True)
    voice_sample_path: str = os.getenv("VOICE_SAMPLE_PATH", "assets/voice_sample.wav")
    voice_samples_dir: str = os.getenv("VOICE_SAMPLES_DIR", "assets/voice_samples")
    voice_sample_target_sr: int = int(os.getenv("VOICE_SAMPLE_TARGET_SR", "24000"))
    voice_sample_max_seconds: float = float(os.getenv("VOICE_SAMPLE_MAX_SECONDS", "25.0"))
    tts_device: str = os.getenv("TTS_DEVICE", "cuda").strip().lower()
    tts_exaggeration: float = float(os.getenv("TTS_EXAGGERATION", "0.55"))
    tts_cfg_weight: float = float(os.getenv("TTS_CFG_WEIGHT", "0.5"))

    # Smart Speaker Tracking (MediaPipe)
    enable_face_tracking: bool = _env_bool("ENABLE_FACE_TRACKING", True)

    # Dynamic Captions (faster-whisper + ffmpeg ASS burn-in)
    enable_captions: bool = _env_bool("ENABLE_CAPTIONS", True)
    whisper_model: str = os.getenv("WHISPER_MODEL", "small")
    whisper_device: str = os.getenv("WHISPER_DEVICE", "cuda").strip().lower()
    whisper_compute_type: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8_float16")
    caption_font: str = os.getenv("CAPTION_FONT", "Arial")
    caption_font_size: int = int(os.getenv("CAPTION_FONT_SIZE", "72"))
    caption_max_words: int = int(os.getenv("CAPTION_MAX_WORDS", "4"))

    # Clipping parameters
    num_clips: int = int(os.getenv("NUM_CLIPS", "3"))
    min_clip_seconds: int = int(os.getenv("MIN_CLIP_SECONDS", "30"))
    max_clip_seconds: int = int(os.getenv("MAX_CLIP_SECONDS", "60"))

    # Directories
    temp_dir: str = os.getenv("TEMP_DIR", "temp")
    output_dir: str = os.getenv("OUTPUT_DIR", "output")


settings = Settings()
