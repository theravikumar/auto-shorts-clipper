import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from src.captioner import TimedWord, build_ass_subtitles
from src.config import settings
from src.extractor import extract_video_id
from src.face_tracker import smart_crop_to_vertical
from src.main import run_pipeline
from src.schemas import ClipPlan, ViralClip
from src.video_processor import finalize_short_with_captions, mix_short_audio
from src.voice_cloner import discover_voice_samples, prepare_composite_voice_prompt


class PipelineUnitTests(unittest.TestCase):
    def test_extract_video_id_variants(self):
        self.assertEqual(
            extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(
            extract_video_id("https://youtu.be/dQw4w9WgXcQ?t=42"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(
            extract_video_id("https://www.youtube.com/shorts/abc123XYZ99"),
            "abc123XYZ99",
        )
        self.assertEqual(
            extract_video_id("https://www.youtube.com/live/liveID12345?feature=share"),
            "liveID12345",
        )

    def test_schema_validation_clears_script_when_no_vo(self):
        clip = ViralClip(
            title="Podcast Highlight",
            start_time=10.0,
            end_time=45.0,
            viral_score=9,
            reason="Strong punchline",
            needs_voiceover=False,
            voiceover_mode="intro_hook",
            voiceover_script="Should be cleared",
        )
        self.assertEqual(clip.voiceover_mode, "none")
        self.assertIsNone(clip.voiceover_script)
        self.assertIn("#shorts", clip.video_caption)
        plan = ClipPlan(clips=[clip])
        self.assertEqual(len(plan.clips), 1)

    def test_multi_sample_discovery_and_merge_with_ffmpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples_dir = os.path.join(tmp, "samples")
            os.makedirs(samples_dir, exist_ok=True)
            s1 = os.path.join(samples_dir, "01.wav")
            s2 = os.path.join(samples_dir, "02.wav")
            for idx, path in enumerate((s1, s2), start=1):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        f"sine=frequency={220 * idx}:duration=1.2",
                        "-ar",
                        "44100",
                        "-ac",
                        "2",
                        path,
                    ],
                    check=True,
                    capture_output=True,
                )

            found = discover_voice_samples(samples_dir=samples_dir)
            self.assertEqual(len(found), 2)

            merged = os.path.join(tmp, "merged.wav")
            prepare_composite_voice_prompt(found, merged, target_sr=24000, max_seconds=10.0)
            self.assertTrue(os.path.exists(merged))
            self.assertGreater(os.path.getsize(merged), 1000)

    def test_smart_crop_ass_build_and_burn_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_mp4 = os.path.join(tmp, "raw.mp4")
            vert_mp4 = os.path.join(tmp, "vert.mp4")
            mixed_mp4 = os.path.join(tmp, "mixed.mp4")
            ass_file = os.path.join(tmp, "caps.ass")
            final_mp4 = os.path.join(tmp, "final.mp4")

            # Generate 2-second 1280x720 synthetic test video with audio
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=size=1280x720:rate=24:duration=2",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=330:duration=2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    raw_mp4,
                ],
                check=True,
                capture_output=True,
            )

            smart_crop_to_vertical(raw_mp4, vert_mp4)
            self.assertTrue(os.path.exists(vert_mp4))

            clip = ViralClip(
                title="Test",
                start_time=0.0,
                end_time=2.0,
                viral_score=8,
                reason="Test",
                needs_voiceover=False,
                voiceover_mode="none",
            )
            mix_short_audio(vert_mp4, mixed_mp4, clip, None)
            self.assertTrue(os.path.exists(mixed_mp4))

            words = [
                TimedWord("Wait", 0.0, 0.35),
                TimedWord("until", 0.35, 0.7),
                TimedWord("you", 0.7, 1.0),
                TimedWord("hear", 1.0, 1.3),
                TimedWord("this!", 1.3, 1.8),
            ]
            build_ass_subtitles(words, ass_file)
            self.assertTrue(os.path.exists(ass_file))

            finalize_short_with_captions(mixed_mp4, final_mp4, ass_file)
            self.assertTrue(os.path.exists(final_mp4))
            self.assertGreater(os.path.getsize(final_mp4), 5000)

            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "csv=p=0",
                    final_mp4,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(probe.stdout.strip(), "1080,1920")

    def test_checkpoint_resume_skips_completed_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp_dir = os.path.join(tmp, "temp")
            out_dir = os.path.join(tmp, "output")
            sample_clip = ViralClip(
                title="Resume Clip",
                video_caption="One brutal truth about focus. Do you agree? #shorts #reels #podcast",
                start_time=5.0,
                end_time=35.0,
                viral_score=9,
                reason="Great hook",
                needs_voiceover=False,
                voiceover_mode="none",
            )

            def _touch(path: str):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(b"ok")

            orig = (
                settings.temp_dir,
                settings.output_dir,
                settings.num_clips,
                settings.enable_captions,
                settings.enable_voice_cloning,
            )
            settings.temp_dir = temp_dir
            settings.output_dir = out_dir
            settings.num_clips = 1
            settings.enable_captions = False
            settings.enable_voice_cloning = False

            try:
                with (
                    patch("src.main.fetch_transcript_with_timestamps", return_value="[5.0s] hello") as m_tr,
                    patch("src.main.fetch_replay_heatmap_peaks", return_value=[]) as m_hm,
                    patch("src.main.find_viral_clips", return_value=[sample_clip]) as m_llm,
                    patch("src.main.download_segment", side_effect=lambda u, c, p: _touch(p) or p) as m_dl,
                    patch("src.main.crop_to_vertical", side_effect=lambda src, dst: _touch(dst) or dst) as m_crop,
                    patch("src.main.mix_short_audio", side_effect=lambda src, dst, c, vo: _touch(dst) or dst) as m_mix,
                    patch("src.main.finalize_short_with_captions", side_effect=lambda src, dst, ass: _touch(dst) or dst) as m_fin,
                ):
                    results = run_pipeline("https://www.youtube.com/watch?v=testVid1234", resume=True)
                    self.assertEqual(m_tr.call_count, 1)
                    self.assertEqual(m_llm.call_count, 1)
                    self.assertEqual(m_dl.call_count, 1)
                    self.assertEqual(m_crop.call_count, 1)
                    self.assertEqual(m_mix.call_count, 1)
                    self.assertEqual(m_fin.call_count, 1)
                    meta_txt = results[0]["metadata_path"]
                    self.assertTrue(os.path.exists(meta_txt))
                    with open(meta_txt, "r", encoding="utf-8") as mf:
                        meta_body = mf.read()
                    self.assertIn("Resume Clip", meta_body)
                    self.assertIn("#shorts", meta_body)

                    # Second run with resume=True should skip every stage
                    run_pipeline("https://www.youtube.com/watch?v=testVid1234", resume=True)
                    self.assertEqual(m_tr.call_count, 1)
                    self.assertEqual(m_hm.call_count, 1)
                    self.assertEqual(m_llm.call_count, 1)
                    self.assertEqual(m_dl.call_count, 1)
                    self.assertEqual(m_crop.call_count, 1)
                    self.assertEqual(m_mix.call_count, 1)
                    self.assertEqual(m_fin.call_count, 1)

                    # Fresh run should clear checkpoints and run all stages again
                    run_pipeline("https://www.youtube.com/watch?v=testVid1234", resume=False)
                    self.assertEqual(m_tr.call_count, 2)
                    self.assertEqual(m_llm.call_count, 2)
                    self.assertEqual(m_crop.call_count, 2)
                    self.assertEqual(m_fin.call_count, 2)
            finally:
                (
                    settings.temp_dir,
                    settings.output_dir,
                    settings.num_clips,
                    settings.enable_captions,
                    settings.enable_voice_cloning,
                ) = orig


if __name__ == "__main__":
    unittest.main()
