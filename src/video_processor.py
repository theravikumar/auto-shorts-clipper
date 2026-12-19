import os
import shutil
import subprocess
from src.schemas import ViralClip
from src.config import settings
from src.face_tracker import smart_crop_to_vertical


def build_ytdlp_base_args() -> list[str]:
    """Builds common yt-dlp flags with available JS runtime for YouTube extraction."""
    args = ["yt-dlp"]
    for runtime in ("deno", "node", "bun"):
        path = shutil.which(runtime)
        if path:
            args.extend(["--js-runtimes", f"{runtime}:{path}"])
            args.extend(["--remote-components", "ejs:github"])
            break
    return args


def _escape_ffmpeg_filter_path(path: str) -> str:
    """Escapes special characters for FFmpeg filter arguments like ass='...'."""
    abs_path = os.path.abspath(path)
    return (
        abs_path.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
    )


def download_segment(url: str, clip: ViralClip, raw_output_path: str) -> str:
    """
    Downloads ONLY the [start_time, end_time] range using yt-dlp (16:9 or native aspect)
    so downstream MediaPipe face tracking can see the full frame before cropping to 9:16.
    """
    if os.path.exists(raw_output_path):
        os.remove(raw_output_path)

    base = build_ytdlp_base_args()
    attempts = [
        base
        + [
            "-f",
            "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
            "--merge-output-format",
            "mp4",
            "--download-sections",
            f"*{clip.start_time}-{clip.end_time}",
            "--force-keyframes-at-cuts",
            "-o",
            raw_output_path,
            url,
        ],
        base
        + [
            "-f",
            "18/22/best[height<=1080][vcodec!=none][acodec!=none]/best",
            "--extractor-args",
            "youtube:player_client=android,tv_simply,web",
            "--merge-output-format",
            "mp4",
            "--download-sections",
            f"*{clip.start_time}-{clip.end_time}",
            "--force-keyframes-at-cuts",
            "-o",
            raw_output_path,
            url,
        ],
    ]

    last_err: Exception | None = None
    for idx, cmd in enumerate(attempts, start=1):
        try:
            subprocess.run(cmd, check=True)
            return raw_output_path
        except subprocess.CalledProcessError as exc:
            last_err = exc
            if os.path.exists(raw_output_path):
                os.remove(raw_output_path)
            if idx < len(attempts):
                print("    [WARN] Primary yt-dlp download failed; retrying fallback format...")

    raise last_err  # type: ignore[misc]


def crop_to_vertical(raw_video_path: str, vertical_video_path: str) -> str:
    """Crops video to 9:16 (1080x1920) using MediaPipe face tracking or center crop."""
    if settings.enable_face_tracking:
        return smart_crop_to_vertical(raw_video_path, vertical_video_path)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        raw_video_path,
        "-vf",
        "crop=ih*(9/16):ih,scale=1080:1920",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        vertical_video_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return vertical_video_path


def mix_short_audio(
    vertical_video_path: str,
    mixed_output_path: str,
    clip: ViralClip,
    vo_wav_path: str | None = None,
) -> str:
    """
    Normalizes original audio when no voiceover is needed, or ducks background audio
    and mixes the cloned voiceover track when voiceover is present.
    """
    if not clip.needs_voiceover or not vo_wav_path or not os.path.exists(vo_wav_path):
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            vertical_video_path,
            "-c:v",
            "copy",
            "-af",
            "loudnorm=I=-14:TP=-1.5:LRA=11",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            mixed_output_path,
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return mixed_output_path

    # Duck original audio volume (0.18x for full narration, 0.25x during intro hook)
    bg_volume = "0.18" if clip.voiceover_mode == "full_narration" else "0.25"
    filter_complex = (
        f"[0:a]volume={bg_volume}[bg];"
        f"[1:a]volume=1.15[vo];"
        f"[bg][vo]amix=inputs=2:duration=first:dropout_transition=2,"
        f"loudnorm=I=-14:TP=-1.5:LRA=11[outa]"
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        vertical_video_path,
        "-i",
        vo_wav_path,
        "-filter_complex",
        filter_complex,
        "-map",
        "0:v",
        "-map",
        "[outa]",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        mixed_output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return mixed_output_path


def finalize_short_with_captions(
    mixed_video_path: str,
    final_output_path: str,
    ass_path: str | None = None,
) -> str:
    """
    Burns animated .ass captions (if provided) and exports a YouTube Shorts &
    Instagram Reels ready H.264/AAC MP4 with +faststart.
    """
    if ass_path and os.path.exists(ass_path):
        escaped_ass = _escape_ffmpeg_filter_path(ass_path)
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            mixed_video_path,
            "-vf",
            f"ass='{escaped_ass}'",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            final_output_path,
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            mixed_video_path,
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            final_output_path,
        ]
    subprocess.run(cmd, check=True, capture_output=True)
    return final_output_path
