import json
import re
from google import genai
from google.genai import types
from openai import OpenAI
from src.config import settings
from src.schemas import ClipPlan, ViralClip


SYSTEM_PROMPT = """You are an expert YouTube Shorts & Instagram Reels editor and viral content strategist.
Your job is to inspect a timestamped video transcript (and optional viewer replay heatmap peaks)
from podcasts, interviews, tutorials, or long-form YouTube videos and select the strongest
self-contained segments for vertical short-form video.

CRITICAL RULES:
1. Duration: Each clip MUST be between {min_sec} and {max_sec} seconds long.
2. Clean Boundaries: Start at the beginning of a sentence/hook and end cleanly at a complete thought. Never cut mid-sentence.
3. Conditional Voiceover Decision (VERY IMPORTANT):
   - Analyze whether the clip's original spoken transcript stands on its own.
   - Set `needs_voiceover = false` and `voiceover_mode = "none"` if the speaker is already telling a clear, high-energy story, insight, debate, or podcast highlight.
   - Set `needs_voiceover = true` ONLY when:
     (a) The segment lacks context without a 3-second intro setup (`voiceover_mode = "intro_hook"`), OR
     (b) The transcript shows sparse dialogue / visual-only demonstration where narration is needed (`voiceover_mode = "full_narration"`).
4. Human-Like Voiceover Script:
   - When `needs_voiceover = true`, write `voiceover_script` in natural, spoken conversational language (contractions, rhythmic pauses with commas/ellipses, zero robotic filler).
   - Keep `intro_hook` scripts to 10-15 words (~4 seconds).
   - Keep `full_narration` scripts around 2.2 words per second of clip duration.
5. Title & Video Caption (REQUIRED FOR EVERY CLIP):
   - `title`: Punchy, curiosity-driven short-form title (under 70 characters).
   - `video_caption`: Ready-to-paste social caption for YouTube Shorts & Instagram Reels (1-2 sharp hook/takeaway lines + a brief engagement question/CTA + 4-6 relevant hashtags like #shorts #reels #podcast).
"""


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else cleaned


def _truncate_transcript_for_context(transcript: str, max_context_tokens: int) -> str:
    """Keep transcript within model context budget (approx 3.2 chars/token + reserve for prompt/output)."""
    reserve_tokens = 3000
    usable_tokens = max(2048, max_context_tokens - reserve_tokens)
    max_chars = usable_tokens * 3
    if len(transcript) <= max_chars:
        return transcript
    print(
        f"    [WARN] Transcript ({len(transcript)} chars) exceeds context budget "
        f"({max_chars} chars); truncating tail to fit QWEN_MAX_CONTEXT={max_context_tokens}."
    )
    return transcript[:max_chars].rsplit("\n", 1)[0]


def build_user_prompt(transcript: str, heatmap_peaks: list[dict], num_clips: int) -> str:
    heatmap_section = ""
    if heatmap_peaks:
        heatmap_section = (
            f"\nHIGH-REPLAY HEATMAP PEAKS (timestamps viewers rewatched most):\n"
            f"{json.dumps(heatmap_peaks, indent=2)}\n"
        )
    return (
        f"Identify the top {num_clips} viral Shorts/Reels segments from this video.\n"
        f"{heatmap_section}\n"
        f"TIMESTAMPED TRANSCRIPT:\n{transcript}"
    )


def analyze_with_qwen(transcript: str, heatmap_peaks: list[dict]) -> list[ViralClip]:
    """Calls Qwen hosted on JarvisLabs / Ollama / llama-server via OpenAI-compatible API."""
    client = OpenAI(base_url=settings.qwen_base_url, api_key=settings.qwen_api_key)
    sys_msg = SYSTEM_PROMPT.format(
        min_sec=settings.min_clip_seconds, max_sec=settings.max_clip_seconds
    )
    safe_transcript = _truncate_transcript_for_context(transcript, settings.qwen_max_context)
    usr_msg = build_user_prompt(safe_transcript, heatmap_peaks, settings.num_clips)

    try:
        response = client.beta.chat.completions.parse(
            model=settings.qwen_model,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": usr_msg},
            ],
            response_format=ClipPlan,
            temperature=0.3,
        )
        return response.choices[0].message.parsed.clips
    except Exception:
        # Fallback for servers that support json_object instead of strict .parse()
        schema_hint = json.dumps(ClipPlan.model_json_schema())
        response = client.chat.completions.create(
            model=settings.qwen_model,
            messages=[
                {
                    "role": "system",
                    "content": f"{sys_msg}\nReturn valid JSON matching this schema:\n{schema_hint}",
                },
                {"role": "user", "content": usr_msg},
            ],
            response_format={"type": "json_object"},
            temperature=0.3,
        )
        raw_json = _strip_code_fences(response.choices[0].message.content or "")
        return ClipPlan.model_validate_json(raw_json).clips


def analyze_with_gemini(transcript: str, heatmap_peaks: list[dict]) -> list[ViralClip]:
    """Calls Google Gemini API with structured Pydantic output."""
    client = genai.Client(api_key=settings.gemini_api_key or None)
    sys_msg = SYSTEM_PROMPT.format(
        min_sec=settings.min_clip_seconds, max_sec=settings.max_clip_seconds
    )
    usr_msg = build_user_prompt(transcript, heatmap_peaks, settings.num_clips)

    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=usr_msg,
        config=types.GenerateContentConfig(
            system_instruction=sys_msg,
            response_mime_type="application/json",
            response_schema=ClipPlan,
            temperature=0.3,
        ),
    )
    return response.parsed.clips


def find_viral_clips(transcript: str, heatmap_peaks: list[dict]) -> list[ViralClip]:
    if settings.llm_provider == "gemini":
        return analyze_with_gemini(transcript, heatmap_peaks)
    return analyze_with_qwen(transcript, heatmap_peaks)
