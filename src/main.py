import argparse
import glob
import json
import os
import sys
from dataclasses import dataclass
from src.analyzer import find_viral_clips
from src.captioner import DynamicCaptioner
from src.config import settings
from src.extractor import (
    extract_video_id,
    fetch_replay_heatmap_peaks,
    fetch_transcript_with_timestamps,
)
from src.schemas import ViralClip
from src.video_processor import (
    crop_to_vertical,
    download_segment,
    finalize_short_with_captions,
    mix_short_audio,
)
from src.voice_cloner import VoiceCloner


@dataclass
class _ClipWorkItem:
    idx: int
    clip: ViralClip
    raw_path: str
    vertical_path: str
    vo_wav_path: str | None
    mixed_path: str
    ass_path: str | None
    final_path: str


def _file_ready(path: str | None) -> bool:
    return bool(path and os.path.isfile(path) and os.path.getsize(path) > 0)


def _tmp_sibling(path: str) -> str:
    """Returns a sibling path preserving extension so ffmpeg/yt-dlp detect format."""
    root, ext = os.path.splitext(path)
    return f"{root}.tmp{ext}"


def _atomic_json_write(path: str, data: dict) -> None:
    tmp_path = _tmp_sibling(path)
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)


def _write_clip_metadata_txt(txt_path: str, clip: ViralClip) -> None:
    tmp_txt = _tmp_sibling(txt_path)
    content = (
        f"TITLE:\n{clip.title}\n\n"
        f"VIDEO CAPTION:\n{clip.video_caption}\n"
    )
    with open(tmp_txt, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp_txt, txt_path)


def _load_state(state_path: str, resume: bool) -> dict:
    if resume and os.path.isfile(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception as exc:
            print(f"    [WARN] Could not read checkpoint '{state_path}' ({exc}); starting fresh.")
    return {}


def _clear_video_checkpoints(video_id: str) -> None:
    patterns = [
        os.path.join(settings.temp_dir, f"{video_id}_*"),
        os.path.join(settings.output_dir, f"{video_id}_short_*.mp4"),
        os.path.join(settings.output_dir, f"{video_id}_short_*.txt"),
        os.path.join(settings.output_dir, f"{video_id}_plan.json"),
    ]
    for pattern in patterns:
        for path in glob.glob(pattern):
            try:
                os.remove(path)
            except OSError:
                pass


def _load_or_extract_source(
    youtube_url: str, video_id: str, state: dict, state_path: str
) -> tuple[str, list[dict]]:
    transcript_path = os.path.join(settings.temp_dir, f"{video_id}_transcript.txt")
    if state.get("transcript_saved") and _file_ready(transcript_path):
        print(f"[1/6] Resuming cached transcript & heatmap for video: {video_id}")
        with open(transcript_path, "r", encoding="utf-8") as f:
            return f.read(), state.get("heatmap_peaks", [])

    print(f"[1/6] Extracting transcript & replay heatmap for video: {video_id}")
    transcript = fetch_transcript_with_timestamps(video_id)
    heatmap_peaks = fetch_replay_heatmap_peaks(youtube_url)

    tmp_txt = _tmp_sibling(transcript_path)
    with open(tmp_txt, "w", encoding="utf-8") as f:
        f.write(transcript)
    os.replace(tmp_txt, transcript_path)

    state["youtube_url"] = youtube_url
    state["video_id"] = video_id
    state["transcript_saved"] = True
    state["heatmap_peaks"] = heatmap_peaks
    _atomic_json_write(state_path, state)
    return transcript, heatmap_peaks


def _load_or_analyze_clips(
    transcript: str, heatmap_peaks: list[dict], state: dict, state_path: str
) -> list[ViralClip]:
    cached_clips = state.get("clips")
    if cached_clips and len(cached_clips) == settings.num_clips:
        print(f"[2/6] Resuming {len(cached_clips)} cached viral clip(s) from checkpoint...")
        return [ViralClip.model_validate(item) for item in cached_clips]

    print(f"[2/6] Analyzing viral segments via LLM ({settings.llm_provider.upper()})...")
    clips = find_viral_clips(transcript, heatmap_peaks)
    if not clips:
        raise RuntimeError("LLM returned 0 viral clips.")

    state["clips"] = [c.model_dump() for c in clips]
    _atomic_json_write(state_path, state)
    return clips


def run_pipeline(youtube_url: str, resume: bool = True) -> list[dict]:
    """
    Runs the full YouTube Shorts / Instagram Reels pipeline using sequential GPU phases
    (safe for 4GB VRAM on RTX 3050) and saves checkpoints after each stage so failures
    can resume without repeating completed work.
    """
    os.makedirs(settings.temp_dir, exist_ok=True)
    os.makedirs(settings.output_dir, exist_ok=True)

    video_id = extract_video_id(youtube_url)
    state_path = os.path.join(settings.temp_dir, f"{video_id}_state.json")

    if not resume:
        print(f"[INIT] Fresh run requested — clearing cached files for {video_id}...")
        _clear_video_checkpoints(video_id)

    state = _load_state(state_path, resume=resume)
    transcript, heatmap_peaks = _load_or_extract_source(
        youtube_url, video_id, state, state_path
    )
    clips = _load_or_analyze_clips(transcript, heatmap_peaks, state, state_path)

    work_items: list[_ClipWorkItem] = []
    for idx, clip in enumerate(clips, start=1):
        print(f"\n--- Clip {idx}/{len(clips)}: {clip.title} ---")
        print(
            f"    Range: {clip.start_time}s -> {clip.end_time}s | Score: {clip.viral_score}/10"
        )
        print(f"    Needs Voiceover: {clip.needs_voiceover} ({clip.voiceover_mode})")
        work_items.append(
            _ClipWorkItem(
                idx=idx,
                clip=clip,
                raw_path=os.path.join(settings.temp_dir, f"{video_id}_raw_{idx}.mp4"),
                vertical_path=os.path.join(
                    settings.temp_dir, f"{video_id}_vert_{idx}.mp4"
                ),
                vo_wav_path=None,
                mixed_path=os.path.join(
                    settings.temp_dir, f"{video_id}_mixed_{idx}.mp4"
                ),
                ass_path=None,
                final_path=os.path.join(
                    settings.output_dir, f"{video_id}_short_{idx}.mp4"
                ),
            )
        )

    # Phase 3: Download segments & apply MediaPipe smart speaker tracking (CPU)
    print(
        f"\n[3/6] Downloading {len(work_items)} segment(s) & running "
        f"{'MediaPipe speaker tracking' if settings.enable_face_tracking else 'center crop'}..."
    )
    for item in work_items:
        if _file_ready(item.vertical_path):
            print(f"    Clip {item.idx}: [cached] using existing {item.vertical_path}")
            continue

        if _file_ready(item.raw_path):
            print(f"    Clip {item.idx}: [cached] using existing {item.raw_path}")
        else:
            print(
                f"    Clip {item.idx}: downloading {item.clip.start_time}s->{item.clip.end_time}s..."
            )
            tmp_raw = _tmp_sibling(item.raw_path)
            download_segment(youtube_url, item.clip, tmp_raw)
            os.replace(tmp_raw, item.raw_path)

        print(f"    Clip {item.idx}: cropping to 9:16 (1080x1920)...")
        tmp_vert = _tmp_sibling(item.vertical_path)
        crop_to_vertical(item.raw_path, tmp_vert)
        os.replace(tmp_vert, item.vertical_path)

    # Phase 4: Conditional Voice Cloning (GPU Phase 1 -> unload immediately for 4GB VRAM)
    vo_needed = [
        item
        for item in work_items
        if settings.enable_voice_cloning
        and item.clip.needs_voiceover
        and item.clip.voiceover_script
    ]
    if vo_needed:
        pending_vo: list[tuple[_ClipWorkItem, str]] = []
        for item in vo_needed:
            vo_path = os.path.join(settings.temp_dir, f"{video_id}_vo_{item.idx}.wav")
            if _file_ready(vo_path):
                print(f"    Clip {item.idx}: [cached] using existing {vo_path}")
                item.vo_wav_path = vo_path
            else:
                pending_vo.append((item, vo_path))

        if pending_vo:
            print(f"\n[4/6] Synthesizing cloned voiceover for {len(pending_vo)} clip(s)...")
            cloner = VoiceCloner()
            try:
                for item, vo_path in pending_vo:
                    print(
                        f"    Clip {item.idx} ({item.clip.voiceover_mode}): "
                        f'"{item.clip.voiceover_script}"'
                    )
                    tmp_vo = _tmp_sibling(vo_path)
                    cloner.synthesize(item.clip.voiceover_script, tmp_vo)
                    os.replace(tmp_vo, vo_path)
                    item.vo_wav_path = vo_path
            finally:
                cloner.unload()
        else:
            print("\n[4/6] All required cloned voiceovers already cached.")
    else:
        print("\n[4/6] Skipping voice cloning (no clips require voiceover or disabled).")

    # Phase 5: Mix audio (ffmpeg) + Dynamic word-level captions (GPU Phase 2 -> unload)
    print("\n[5/6] Mixing audio & generating word-level animated captions...")
    for item in work_items:
        if _file_ready(item.mixed_path):
            print(f"    Clip {item.idx}: [cached] using existing {item.mixed_path}")
        else:
            tmp_mixed = _tmp_sibling(item.mixed_path)
            mix_short_audio(
                item.vertical_path, tmp_mixed, item.clip, item.vo_wav_path
            )
            os.replace(tmp_mixed, item.mixed_path)

    caption_status = state.setdefault("caption_status", {})
    if settings.enable_captions:
        pending_caps: list[tuple[_ClipWorkItem, str, str]] = []
        for item in work_items:
            ass_path = os.path.join(
                settings.temp_dir, f"{video_id}_captions_{item.idx}.ass"
            )
            wav_tmp = os.path.join(
                settings.temp_dir, f"{video_id}_whisper_{item.idx}.wav"
            )
            key = str(item.idx)
            if _file_ready(ass_path):
                print(f"    Clip {item.idx}: [cached] using existing {ass_path}")
                item.ass_path = ass_path
            elif caption_status.get(key) == "no_speech":
                print(f"    Clip {item.idx}: [cached] no speech detected previously")
                item.ass_path = None
            else:
                pending_caps.append((item, ass_path, wav_tmp))

        if pending_caps:
            captioner = DynamicCaptioner()
            try:
                for item, ass_path, wav_tmp in pending_caps:
                    print(f"    Clip {item.idx}: transcribing word timestamps...")
                    tmp_ass = _tmp_sibling(ass_path)
                    generated = captioner.transcribe_to_ass(
                        item.mixed_path, tmp_ass, wav_tmp
                    )
                    if generated and _file_ready(tmp_ass):
                        os.replace(tmp_ass, ass_path)
                        item.ass_path = ass_path
                        caption_status[str(item.idx)] = "ok"
                    else:
                        item.ass_path = None
                        caption_status[str(item.idx)] = "no_speech"
                    _atomic_json_write(state_path, state)
            finally:
                captioner.unload()
    else:
        print("    Captions disabled via configuration.")

    # Phase 6: Final render & metadata export
    print("\n[6/6] Exporting final Shorts/Reels...")
    exported = state.setdefault("exported", {})
    results: list[dict] = []
    for item in work_items:
        key = str(item.idx)
        already_matches_caption_mode = exported.get(key) == settings.enable_captions
        if _file_ready(item.final_path) and already_matches_caption_mode:
            print(f"    Clip {item.idx}: [cached] using existing {item.final_path}")
        else:
            tmp_final = _tmp_sibling(item.final_path)
            finalize_short_with_captions(
                item.mixed_path, tmp_final, item.ass_path
            )
            os.replace(tmp_final, item.final_path)
            exported[key] = settings.enable_captions
            _atomic_json_write(state_path, state)
            print(f"    Saved: {item.final_path}")

        meta_txt_path = os.path.splitext(item.final_path)[0] + ".txt"
        _write_clip_metadata_txt(meta_txt_path, item.clip)
        print(f"    Title: {item.clip.title}")
        print(f"    Video Caption: {item.clip.video_caption}")
        print(f"    Metadata: {meta_txt_path}")

        results.append(
            {
                "index": item.idx,
                "output_path": item.final_path,
                "metadata_path": meta_txt_path,
                **item.clip.model_dump(),
            }
        )

    plan_path = os.path.join(settings.output_dir, f"{video_id}_plan.json")
    _atomic_json_write(
        plan_path,
        {"youtube_url": youtube_url, "video_id": video_id, "clips": results},
    )
    print(f"    Plan saved: {plan_path}")
    return results


def cli():
    parser = argparse.ArgumentParser(
        description="AI YouTube Shorts & Instagram Reels Auto-Clipper"
    )
    parser.add_argument("youtube_url", help="YouTube video or podcast URL")
    parser.add_argument(
        "--provider",
        choices=["qwen", "gemini"],
        help="Override LLM_PROVIDER from .env",
    )
    parser.add_argument("--num-clips", type=int, help="Override NUM_CLIPS from .env")
    parser.add_argument(
        "--no-vo", action="store_true", help="Disable AI voice cloning for this run"
    )
    parser.add_argument(
        "--no-captions", action="store_true", help="Disable animated captions for this run"
    )
    parser.add_argument(
        "--no-face-track",
        action="store_true",
        help="Use static center crop instead of MediaPipe face tracking",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore saved checkpoints/cached intermediates and start from scratch",
    )
    args = parser.parse_args()

    if args.provider:
        settings.llm_provider = args.provider
    if args.num_clips:
        settings.num_clips = args.num_clips
    if args.no_vo:
        settings.enable_voice_cloning = False
    if args.no_captions:
        settings.enable_captions = False
    if args.no_face_track:
        settings.enable_face_tracking = False

    run_pipeline(args.youtube_url, resume=not args.fresh)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python -m src.main <YOUTUBE_URL>")
        sys.exit(1)
    cli()
