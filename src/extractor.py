import json
import subprocess
from urllib.parse import parse_qs, urlparse
from youtube_transcript_api import YouTubeTranscriptApi
from src.video_processor import build_ytdlp_base_args


def extract_video_id(url: str) -> str:
    """Extracts the 11-character YouTube video ID from standard, short, live, or Shorts URLs."""
    parsed = urlparse(url.strip())
    if parsed.hostname in ("youtu.be", "www.youtu.be"):
        video_id = parsed.path.lstrip("/").split("/")[0]
        if video_id:
            return video_id

    for prefix in ("/shorts/", "/live/", "/embed/"):
        if prefix in parsed.path:
            video_id = parsed.path.split(prefix, 1)[1].split("/")[0]
            if video_id:
                return video_id

    query_params = parse_qs(parsed.query)
    if "v" in query_params and query_params["v"][0]:
        return query_params["v"][0]

    raise ValueError(f"Could not extract YouTube video ID from URL: {url}")


def fetch_transcript_with_timestamps(video_id: str) -> str:
    """Fetches transcript and formats each line with [seconds] prefix."""
    if hasattr(YouTubeTranscriptApi, "get_transcript"):
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
    else:
        ytt_api = YouTubeTranscriptApi()
        transcript = ytt_api.fetch(video_id)

    formatted_lines = []
    for entry in transcript:
        if isinstance(entry, dict):
            start = float(entry["start"])
            text = str(entry["text"])
        else:
            start = float(entry.start)
            text = str(entry.text)
        ts = round(start, 1)
        clean_text = text.replace("\n", " ").strip()
        if clean_text:
            formatted_lines.append(f"[{ts}s] {clean_text}")

    if not formatted_lines:
        raise RuntimeError(f"No transcript entries found for video: {video_id}")
    return "\n".join(formatted_lines)


def fetch_replay_heatmap_peaks(url: str, top_k: int = 5) -> list[dict]:
    """
    Uses yt-dlp metadata extraction (no video download) to retrieve YouTube's
    Most Replayed retention heatmap spikes if available.
    """
    cmd = build_ytdlp_base_args() + ["--dump-json", "--skip-download", "--no-warnings", url]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        metadata = json.loads(result.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
        print(f"    [WARN] Could not fetch replay heatmap metadata: {exc}")
        return []

    heatmap = metadata.get("heatmap") or []
    if not heatmap:
        return []

    sorted_peaks = sorted(heatmap, key=lambda x: x.get("value", 0), reverse=True)[:top_k]
    return [
        {
            "start": round(float(p["start_time"]), 1),
            "end": round(float(p["end_time"]), 1),
            "replay_score": round(float(p["value"]), 3),
        }
        for p in sorted_peaks
    ]
