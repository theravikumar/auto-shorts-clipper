import gc
import os
import re
import subprocess
from pathlib import Path
from src.config import settings

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".ogg")


def discover_voice_samples(
    samples_dir: str | None = None, fallback_path: str | None = None
) -> list[str]:
    """
    Collects reference voice recordings from `assets/voice_samples/` (multi-sample)
    and falls back to `assets/voice_sample.wav` if the directory has no audio files.
    """
    directory = Path(samples_dir or settings.voice_samples_dir)
    samples: list[Path] = []
    if directory.is_dir():
        samples = sorted(
            p
            for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        )

    if samples:
        return [str(p) for p in samples]

    single = Path(fallback_path or settings.voice_sample_path)
    if single.is_file():
        return [str(single)]

    raise FileNotFoundError(
        f"No reference voice samples found in '{directory}' or at '{single}'. "
        "Add 1 or more clean 5-20s voice recordings (.wav/.mp3/.m4a) to enable voice cloning."
    )


def prepare_composite_voice_prompt(
    sample_paths: list[str],
    output_wav_path: str,
    target_sr: int | None = None,
    max_seconds: float | None = None,
) -> str:
    """
    Cleans, silence-trims, loudness-normalizes, and concatenates multiple user voice
    samples into a single mono reference WAV optimized for zero-shot cloning.
    """
    sr = target_sr or settings.voice_sample_target_sr
    max_dur = max_seconds or settings.voice_sample_max_seconds
    os.makedirs(os.path.dirname(output_wav_path) or ".", exist_ok=True)

    # Build a single ffmpeg filter_complex graph that trims silence, normalizes,
    # inserts 0.25s silence gaps between multi-samples, and caps total duration.
    cmd: list[str] = ["ffmpeg", "-y"]
    for path in sample_paths:
        cmd.extend(["-i", path])

    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    for idx in range(len(sample_paths)):
        norm_label = f"s{idx}"
        filter_parts.append(
            f"[{idx}:a]"
            f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=mono,"
            f"silenceremove=start_periods=1:start_silence=0.1:start_threshold=-45dB:"
            f"stop_periods=-1:stop_duration=0.25:stop_threshold=-45dB,"
            f"loudnorm=I=-16:TP=-1.5:LRA=7[{norm_label}]"
        )
        concat_inputs.append(f"[{norm_label}]")
        if idx < len(sample_paths) - 1:
            gap_label = f"gap{idx}"
            filter_parts.append(
                f"anullsrc=channel_layout=mono:sample_rate={sr},atrim=duration=0.25[{gap_label}]"
            )
            concat_inputs.append(f"[{gap_label}]")

    n_segments = len(concat_inputs)
    filter_parts.append(
        f"{''.join(concat_inputs)}concat=n={n_segments}:v=0:a=1,"
        f"atrim=duration={max_dur}[out]"
    )

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[out]",
            "-c:a",
            "pcm_s16le",
            output_wav_path,
        ]
    )
    subprocess.run(cmd, check=True, capture_output=True)
    return output_wav_path


def _split_into_natural_sentences(text: str) -> list[str]:
    """Splits long narration into sentence chunks for natural prosody & bounded VRAM."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
    return parts or [cleaned]


class VoiceCloner:
    """
    Zero-shot multi-sample voice cloning engine tuned for 4GB VRAM GPUs (RTX 3050).
    Uses Chatterbox TTS (~0.5B) and unloads weights cleanly when finished so downstream
    GPU stages (e.g. faster-whisper) never hit CUDA OOM.
    """

    def __init__(self):
        self.model = None
        self.device = self._resolve_device(settings.tts_device)
        self._prepared_prompt_path: str | None = None

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested == "cuda":
            try:
                import torch

                if not torch.cuda.is_available():
                    print("    [WARN] CUDA unavailable; falling back to CPU for TTS.")
                    return "cpu"
            except ImportError:
                return "cpu"
        return requested

    def _ensure_prompt_wav(self) -> str:
        if self._prepared_prompt_path and os.path.exists(self._prepared_prompt_path):
            return self._prepared_prompt_path
        samples = discover_voice_samples()
        print(f"    Preparing voice prompt from {len(samples)} reference sample(s)...")
        prompt_out = os.path.join(settings.temp_dir, "_composite_voice_prompt.wav")
        self._prepared_prompt_path = prepare_composite_voice_prompt(samples, prompt_out)
        return self._prepared_prompt_path

    def _load_model(self):
        if self.model is not None:
            return
        self._ensure_prompt_wav()
        from chatterbox.tts import ChatterboxTTS

        print(f"    Loading ChatterboxTTS on {self.device} (4GB-VRAM sequential mode)...")
        self.model = ChatterboxTTS.from_pretrained(device=self.device)

    def synthesize(self, text: str, output_wav_path: str) -> str:
        """Generates human-like cloned speech from text using the composite reference voice."""
        import torch
        import torchaudio

        self._load_model()
        prompt_path = self._ensure_prompt_wav()
        sentences = _split_into_natural_sentences(text)
        chunks: list[torch.Tensor] = []
        pause_samples = int(0.12 * self.model.sr)

        with torch.inference_mode():
            for idx, sentence in enumerate(sentences):
                wav = self.model.generate(
                    text=sentence,
                    audio_prompt_path=prompt_path,
                    exaggeration=settings.tts_exaggeration,
                    cfg_weight=settings.tts_cfg_weight,
                )
                if wav.dim() == 1:
                    wav = wav.unsqueeze(0)
                chunks.append(wav.detach().cpu())
                if idx < len(sentences) - 1:
                    chunks.append(torch.zeros((wav.shape[0], pause_samples), dtype=wav.dtype))

        combined = torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
        os.makedirs(os.path.dirname(output_wav_path) or ".", exist_ok=True)
        torchaudio.save(output_wav_path, combined, self.model.sr)

        if self.device == "cuda":
            torch.cuda.empty_cache()

        return output_wav_path

    def unload(self):
        """Frees GPU VRAM completely before running downstream GPU models (faster-whisper)."""
        if self.model is None:
            return
        try:
            import torch

            del self.model
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            self.model = None
            gc.collect()
