import os
from pathlib import Path
import subprocess
import urllib.request
import cv2
import numpy as np

BLAZEFACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = str(
    PROJECT_ROOT / "assets" / "models" / "blaze_face_short_range.tflite"
)


def _ensure_blazeface_model(model_path: str = DEFAULT_MODEL_PATH) -> str | None:
    if os.path.exists(model_path):
        return model_path
    try:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        urllib.request.urlretrieve(BLAZEFACE_MODEL_URL, model_path)
        return model_path
    except Exception:
        return None


class _FaceDetectorBackend:
    """
    MediaPipe FaceDetector backend (supports MediaPipe Tasks API >= 0.10 / 1.x and
    legacy `mp.solutions.face_detection`), with OpenCV Haar cascade fallback.
    """

    def __init__(self):
        self._mode = "haar"
        self._tasks_detector = None
        self._mp_detectors = []
        self._haar = None

        try:
            import mediapipe as mp

            if hasattr(mp, "tasks"):
                model_path = _ensure_blazeface_model()
                if model_path:
                    from mediapipe.tasks.python import BaseOptions, vision

                    options = vision.FaceDetectorOptions(
                        base_options=BaseOptions(model_asset_path=model_path),
                        running_mode=vision.RunningMode.IMAGE,
                        min_detection_confidence=0.45,
                    )
                    self._tasks_detector = vision.FaceDetector.create_from_options(
                        options
                    )
                    self._mp = mp
                    self._mode = "mediapipe_tasks"
                    return

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
                self._mp_detectors = [
                    mp.solutions.face_detection.FaceDetection(
                        model_selection=1, min_detection_confidence=0.45
                    ),
                    mp.solutions.face_detection.FaceDetection(
                        model_selection=0, min_detection_confidence=0.5
                    ),
                ]
                self._mode = "mediapipe_solutions"
                return
        except Exception:
            pass

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(cascade_path)

    def detect_faces(self, frame_bgr: np.ndarray) -> list[tuple[float, float]]:
        """Returns list of (center_x_px, area_px2) for detected faces in the frame."""
        h, w = frame_bgr.shape[:2]
        if self._mode == "mediapipe_tasks":
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB, data=rgb
            )
            result = self._tasks_detector.detect(mp_image)
            faces: list[tuple[float, float]] = []
            for det in result.detections or []:
                bbox = det.bounding_box
                cx = bbox.origin_x + bbox.width * 0.5
                area = max(0.0, float(bbox.width)) * max(0.0, float(bbox.height))
                faces.append((cx, area))
            return faces

        if self._mode == "mediapipe_solutions":
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            for detector in self._mp_detectors:
                res = detector.process(rgb)
                if res.detections:
                    faces = []
                    for det in res.detections:
                        bbox = det.location_data.relative_bounding_box
                        cx = (bbox.xmin + bbox.width * 0.5) * w
                        area = max(0.0, bbox.width * w) * max(0.0, bbox.height * h)
                        faces.append((cx, area))
                    if faces:
                        return faces
            return []

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        rects = self._haar.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40)
        )
        return [(x + fw * 0.5, float(fw * fh)) for (x, y, fw, fh) in rects]

    def close(self):
        if self._tasks_detector is not None:
            try:
                self._tasks_detector.close()
            except Exception:
                pass
        for det in self._mp_detectors:
            try:
                det.close()
            except Exception:
                pass


def _is_scene_cut(prev_hist: np.ndarray | None, frame_bgr: np.ndarray) -> tuple[bool, np.ndarray]:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    if prev_hist is None:
        return True, hist
    diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
    return diff > 0.38, hist


def _pick_primary_face(
    faces: list[tuple[float, float]], prev_cx: float | None
) -> float | None:
    if not faces:
        return None
    if len(faces) == 1 or prev_cx is None:
        return max(faces, key=lambda item: item[1])[0]

    # Prefer the largest face, with a mild stability bonus for the currently tracked speaker
    def score(item: tuple[float, float]) -> float:
        cx, area = item
        dist_penalty = abs(cx - prev_cx) * 0.15
        return area - dist_penalty * 20.0

    return max(faces, key=score)[0]


def _compute_crop_x_trajectory(
    input_path: str, sample_stride: int = 2
) -> tuple[list[int], int, int, int, float]:
    """
    Samples frames with MediaPipe face detection + scene-cut detection and returns
    per-frame smoothed crop_x offsets along with (src_w, src_h, crop_w, fps).
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for face tracking: {input_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    crop_w = min(src_w, int(round(src_h * 9.0 / 16.0)))
    # Ensure even width for YUV420p compatibility
    if crop_w % 2 == 1:
        crop_w = max(2, crop_w - 1)
    max_x = max(0, src_w - crop_w)
    default_cx = src_w * 0.5

    if max_x == 0:
        cap.release()
        return [0] * max(1, total_frames), src_w, src_h, crop_w, fps

    detector = _FaceDetectorBackend()
    sampled_indices: list[int] = []
    sampled_x: list[float] = []

    prev_hist = None
    smoothed_cx: float | None = None
    deadband_px = src_w * 0.03
    ema_alpha = 0.14

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % sample_stride == 0:
                cut, prev_hist = _is_scene_cut(prev_hist, frame)
                faces = detector.detect_faces(frame)
                target_cx = _pick_primary_face(faces, None if cut else smoothed_cx)

                if cut:
                    smoothed_cx = target_cx if target_cx is not None else default_cx
                elif target_cx is not None:
                    if smoothed_cx is None:
                        smoothed_cx = target_cx
                    elif abs(target_cx - smoothed_cx) > deadband_px:
                        smoothed_cx = ema_alpha * target_cx + (1.0 - ema_alpha) * smoothed_cx
                elif smoothed_cx is None:
                    smoothed_cx = default_cx

                crop_x = int(round(smoothed_cx - crop_w * 0.5))
                crop_x = max(0, min(max_x, crop_x))
                sampled_indices.append(frame_idx)
                sampled_x.append(float(crop_x))

            frame_idx += 1
    finally:
        cap.release()
        detector.close()

    n_frames = max(1, frame_idx)
    if not sampled_indices:
        return [max_x // 2] * n_frames, src_w, src_h, crop_w, fps

    all_indices = np.arange(n_frames)
    interpolated = np.interp(all_indices, sampled_indices, sampled_x)
    crop_xs = [max(0, min(max_x, int(round(x)))) for x in interpolated]
    return crop_xs, src_w, src_h, crop_w, fps


def smart_crop_to_vertical(
    input_path: str,
    output_path: str,
    target_w: int = 1080,
    target_h: int = 1920,
) -> str:
    """
    Tracks the active speaker with MediaPipe Face Detection and crops 16:9 -> 9:16
    (1080x1920), piping cropped frames into ffmpeg while preserving the original audio.
    """
    crop_xs, src_w, src_h, crop_w, fps = _compute_crop_x_trajectory(input_path)

    # Already vertical or square-narrow: scale & pad cleanly via ffmpeg
    if src_w <= crop_w:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            input_path,
            "-vf",
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2",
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
            output_path,
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return output_path

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{target_w}x{target_h}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-i",
        input_path,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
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
        "-shortest",
        output_path,
    ]

    cap = cv2.VideoCapture(input_path)
    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            x0 = crop_xs[min(idx, len(crop_xs) - 1)]
            cropped = frame[:, x0 : x0 + crop_w]
            resized = cv2.resize(
                cropped, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4
            )
            if proc.stdin:
                proc.stdin.write(resized.tobytes())
            idx += 1
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        if proc.stderr:
            proc.stderr.close()
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg smart-crop failed ({proc.returncode}): "
                f"{stderr_bytes.decode(errors='ignore')}"
            )

    return output_path
