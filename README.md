# Auto Shorts Clipper (YouTube Shorts & Instagram Reels)

Automated Python pipeline that turns long YouTube videos and podcasts into vertical 9:16 (`1080x1920`) YouTube Shorts and Instagram Reels with:
- **Dual-LLM Viral Clipping:** Qwen (OpenAI-compatible `/v1`, e.g. JarvisLabs/Ollama/`llama-server`) or Google Gemini (`gemini-2.5-flash`).
- **Smart Speaker Tracking:** MediaPipe face tracking with scene-cut snapping and smooth panning.
- **Conditional Multi-Sample Voice Cloning:** Chatterbox TTS using multiple clean reference recordings in `assets/voice_samples/` (with `assets/voice_sample.wav` fallback), tuned for 4 GB VRAM (RTX 3050).
- **Dynamic Word-Level Captions:** `faster-whisper` word timestamps rendered as animated `.ass` subtitles via `ffmpeg`.

## Setup

1. Install core dependencies:
   ```bash
   uv sync
   ```
2. Install GPU voice cloning (`chatterbox-tts` + PyTorch CUDA, 4 GB+ VRAM):
   ```bash
   uv sync --extra tts
   ```
3. Configure `.env` (copy from `.env.example` and add your API key or Qwen endpoint).
4. Add 2–5 clean 5–15 second voice recordings (`.wav`, `.mp3`, or `.m4a`) into `assets/voice_samples/` (or a single `assets/voice_sample.wav`).

## Usage

```bash
uv run python -m src.main "https://www.youtube.com/watch?v=VIDEO_ID"
```

Useful flags:
```bash
uv run auto-shorts-clipper "https://www.youtube.com/watch?v=VIDEO_ID" --provider gemini --num-clips 3
uv run auto-shorts-clipper "https://www.youtube.com/watch?v=VIDEO_ID" --no-vo --no-captions
```

Outputs are saved in `output/<video_id>_short_<n>.mp4` along with `output/<video_id>_plan.json`.
