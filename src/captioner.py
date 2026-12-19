import gc
import os
import subprocess
import wave
from dataclasses import dataclass
import numpy as np
from src.config import settings


@dataclass
class TimedWord:
    text: str
    start: float
    end: float


def _load_pcm16_wav_as_float32(wav_path: str) -> np.ndarray:
    """Loads a 16kHz mono PCM16 WAV into a float32 [-1, 1] array (bypasses PyAV)."""
    with wave.open(wav_path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def _format_ass_time(seconds: float) -> str:
    """Formats seconds into ASS timestamp H:MM:SS.cs (centiseconds)."""
    total_cs = max(0, int(round(seconds * 100)))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _group_words_into_phrases(
    words: list[TimedWord], max_words: int = 4, max_chars: int = 22
) -> list[list[TimedWord]]:
    phrases: list[list[TimedWord]] = []
    current: list[TimedWord] = []
    current_chars = 0

    for w in words:
        w_len = len(w.text)
        gap = (w.start - current[-1].end) if current else 0.0
        exceeds = len(current) >= max_words or (current_chars + w_len + 1 > max_chars)
        if current and (exceeds or gap > 0.35):
            phrases.append(current)
            current = []
            current_chars = 0

        current.append(w)
        current_chars += w_len + (1 if current_chars else 0)

        if w.text.endswith((".", "!", "?", ",")) and len(current) >= 2:
            phrases.append(current)
            current = []
            current_chars = 0

    if current:
        phrases.append(current)
    return phrases


def build_ass_subtitles(words: list[TimedWord], ass_path: str) -> str:
    """
    Builds a 1080x1920 Advanced SubStation Alpha (.ass) subtitle file with
    word-level active highlighting optimized for YouTube Shorts & Instagram Reels.
    """
    font = settings.caption_font
    font_size = settings.caption_font_size
    max_words = settings.caption_max_words

    header = f"""[Script Info]
Title: Auto Shorts Dynamic Captions
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ShortCaption,{font},{font_size},&H00FFFFFF,&H0000D7FF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,5,2,2,60,60,380,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    phrases = _group_words_into_phrases(words, max_words=max_words)
    events: list[str] = []

    for phrase in phrases:
        for active_idx, active_word in enumerate(phrase):
            # Extend word end cleanly to next word start in phrase to eliminate flicker
            if active_idx + 1 < len(phrase):
                seg_end = max(active_word.end, phrase[active_idx + 1].start)
            else:
                seg_end = active_word.end
            if seg_end <= active_word.start:
                seg_end = active_word.start + 0.08

            tokens: list[str] = []
            for idx, w in enumerate(phrase):
                safe = _escape_ass_text(w.text.upper())
                if idx == active_idx:
                    # Highlight active word in vibrant gold/yellow with subtle pop scale
                    tokens.append(
                        f"{{\\c&H0000D7FF&\\fscx110\\fscy110}}{safe}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}"
                    )
                else:
                    tokens.append(safe)

            line_text = " ".join(tokens)
            events.append(
                f"Dialogue: 0,{_format_ass_time(active_word.start)},{_format_ass_time(seg_end)},"
                f"ShortCaption,,0,0,0,,{line_text}"
            )

    os.makedirs(os.path.dirname(ass_path) or ".", exist_ok=True)
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header)
        f.write("\n".join(events))
        f.write("\n")

    return ass_path


class DynamicCaptioner:
    """
    Generates word-level animated .ass subtitles using faster-whisper.
    Tuned for 4GB VRAM GPUs (RTX 3050) using int8_float16 and explicit unload().
    """

    def __init__(self):
        self.model = None
        self.device = self._resolve_device(settings.whisper_device)

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested == "cuda":
            try:
                import torch

                if not torch.cuda.is_available():
                    return "cpu"
            except ImportError:
                return "cpu"
        return requested

    def _load_model(self):
        if self.model is not None:
            return
        from faster_whisper import WhisperModel

        compute_type = (
            settings.whisper_compute_type if self.device == "cuda" else "int8"
        )
        print(
            f"    Loading faster-whisper '{settings.whisper_model}' "
            f"({self.device}, {compute_type})..."
        )
        try:
            self.model = WhisperModel(
                settings.whisper_model, device=self.device, compute_type=compute_type
            )
        except Exception as exc:
            if self.device == "cuda":
                print(
                    f"    [WARN] CUDA Whisper init failed ({exc}); falling back to CPU int8."
                )
                self.device = "cpu"
                self.model = WhisperModel(
                    settings.whisper_model, device="cpu", compute_type="int8"
                )
            else:
                raise

    def transcribe_to_ass(
        self, media_path: str, ass_path: str, temp_wav_path: str
    ) -> str | None:
        """
        Extracts 16kHz mono audio, transcribes word-level timestamps, and writes `.ass`.
        Returns `None` if no speech words are detected.
        """
        extract_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            media_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            temp_wav_path,
        ]
        subprocess.run(extract_cmd, check=True, capture_output=True)

        self._load_model()
        audio_array = _load_pcm16_wav_as_float32(temp_wav_path)
        segments, _ = self.model.transcribe(
            audio_array,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
        )

        words: list[TimedWord] = []
        for seg in segments:
            if not seg.words:
                continue
            for w in seg.words:
                txt = w.word.strip()
                if txt:
                    words.append(
                        TimedWord(text=txt, start=float(w.start), end=float(w.end))
                    )

        if not words:
            return None

        return build_ass_subtitles(words, ass_path)

    def unload(self):
        """Releases Whisper model & CUDA VRAM."""
        if self.model is None:
            return
        del self.model
        self.model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
