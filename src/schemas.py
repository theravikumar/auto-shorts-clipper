from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


class ViralClip(BaseModel):
    title: str = Field(
        description="Punchy, high-retention title (<= 70 chars) for the YouTube Short / Instagram Reel"
    )
    video_caption: str = Field(
        default="",
        description=(
            "Ready-to-post YouTube Shorts / Instagram Reels caption: 1-2 engaging lines "
            "plus a short question/CTA and 4-6 relevant hashtags."
        ),
    )
    start_time: float = Field(
        ge=0, description="Exact start timestamp in seconds from transcript"
    )
    end_time: float = Field(
        gt=0, description="Exact end timestamp in seconds from transcript"
    )
    viral_score: int = Field(
        ge=1, le=10, description="Estimated virality score from 1 to 10"
    )
    reason: str = Field(description="Why this segment works as a standalone Short/Reel")

    # Conditional Voiceover Decision Fields
    needs_voiceover: bool = Field(
        description=(
            "True ONLY if the clip lacks spoken context, has sparse dialogue/silent visuals, "
            "or requires an external narrator hook to make sense. False if original speech "
            "is already self-contained and engaging."
        )
    )
    voiceover_mode: Literal["none", "intro_hook", "full_narration"] = Field(
        description=(
            "'none' if needs_voiceover is False; "
            "'intro_hook' for a 3-5 second spoken hook at the start before original audio plays; "
            "'full_narration' to narrate over silent/visual-only footage."
        )
    )
    voiceover_script: Optional[str] = Field(
        default=None,
        description=(
            "Natural, conversational human-like script to be spoken by the user's cloned voice. "
            "Must match the duration of the intro hook (8-15 words) or full segment (~2.3 words/sec). "
            "Null if needs_voiceover is False."
        ),
    )

    @model_validator(mode="after")
    def _validate_timestamps_and_vo(self) -> "ViralClip":
        if self.end_time <= self.start_time:
            raise ValueError(
                f"end_time ({self.end_time}) must be greater than start_time ({self.start_time})"
            )
        if not self.needs_voiceover:
            self.voiceover_mode = "none"
            self.voiceover_script = None
        if not self.video_caption or not self.video_caption.strip():
            self.video_caption = (
                f"{self.title}\n\n{self.reason}\n\n#shorts #reels #podcast #viral"
            )
        return self


class ClipPlan(BaseModel):
    clips: list[ViralClip]
