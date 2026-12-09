"""Pipeline Stage 3: Temporal Segmentation via OpenCV scene detection."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from vri.pipeline.stage2_media import PreparedMedia


@dataclass
class SegmentCandidate:
    """Raw timestamped segment and observable OpenCV frame metrics."""

    sequence_index: int
    start_time: float
    end_time: float
    duration_seconds: float
    mean_brightness: float = 0.5
    edge_density: float = 0.2
    motion_score: float = 0.1
    zoom_delta: float = 0.0
    dominant_colors: list[str] = field(default_factory=lambda: ["#0F172A", "#F8FAFC"])
    transition_type: str = "hard_cut"
    keyframe_refs: list[str] = field(default_factory=list)


def _rgb_to_hex(bgr: np.ndarray) -> str:
    b, g, r = int(bgr[0]), int(bgr[1]), int(bgr[2])
    return f"#{r:02X}{g:02X}{b:02X}"


def _extract_dominant_colors(frame: np.ndarray) -> list[str]:
    small = cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA)
    pixels = small.reshape(-1, 3)
    # Bucket into dark/mid/light percentiles for fast deterministic palette extraction
    luminance = 0.114 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.299 * pixels[:, 2]
    order = np.argsort(luminance)
    colors: list[str] = []
    for q in (0.15, 0.5, 0.88):
        idx = order[min(len(order) - 1, int(q * len(order)))]
        hex_c = _rgb_to_hex(pixels[idx])
        if hex_c not in colors:
            colors.append(hex_c)
    return colors


def segment_video(
    media: PreparedMedia,
    *,
    min_segment_seconds: float = 1.5,
    scene_threshold: float = 0.38,
) -> list[SegmentCandidate]:
    """Stage 3: Detect scene/shot boundaries using OpenCV HSV histogram & frame deltas."""
    if media.media_path is None or not media.media_path.exists():
        # Metadata/caption-only external URL fallback: balanced temporal windows
        total = max(3.0, media.duration_seconds)
        target_len = 5.0 if total >= 12.0 else max(2.0, total / 3.0)
        count = max(1, min(12, int(round(total / target_len))))
        step = total / count
        segments: list[SegmentCandidate] = []
        for idx in range(count):
            start = round(idx * step, 3)
            end = round(total if idx == count - 1 else (idx + 1) * step, 3)
            segments.append(
                SegmentCandidate(
                    sequence_index=idx,
                    start_time=start,
                    end_time=end,
                    duration_seconds=round(end - start, 3),
                    transition_type="fade" if idx == 0 else "hard_cut",
                )
            )
        return segments

    cap = cv2.VideoCapture(str(media.media_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV failed to open video: {media.media_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or media.fps or 30.0
        sample_step = max(1, int(round(fps / 4.0)))  # sample ~4 frames/sec for speed + precision

        boundaries: list[float] = [0.0]
        frame_stats: list[tuple[float, float, float, float, list[str]]] = []

        prev_hist: np.ndarray | None = None
        prev_gray: np.ndarray | None = None
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_step == 0:
                ts = round(frame_idx / fps, 3)
                small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist)

                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                brightness = float(np.mean(gray) / 255.0)
                edges = cv2.Canny(gray, 80, 180)
                edge_density = float(np.mean(edges > 0))
                colors = _extract_dominant_colors(small)

                motion = 0.0
                if prev_hist is not None and prev_gray is not None:
                    hist_diff = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                    frame_diff = float(np.mean(cv2.absdiff(prev_gray, gray)) / 255.0)
                    motion = round(frame_diff, 4)
                    if hist_diff >= scene_threshold and (ts - boundaries[-1]) >= min_segment_seconds:
                        boundaries.append(ts)

                frame_stats.append((ts, brightness, edge_density, motion, colors))
                prev_hist = hist
                prev_gray = gray
            frame_idx += 1
    finally:
        cap.release()

    duration = max(0.5, media.duration_seconds)
    if duration - boundaries[-1] < min_segment_seconds and len(boundaries) > 1:
        boundaries[-1] = duration
    else:
        boundaries.append(duration)

    # If a single long shot has no hard cuts, subdivide into ~5s analytical beats
    refined: list[float] = [boundaries[0]]
    for b in boundaries[1:]:
        while b - refined[-1] > 8.0:
            refined.append(round(refined[-1] + 5.0, 3))
        if b - refined[-1] >= 0.4:
            refined.append(round(b, 3))
    if len(refined) == 1:
        refined.append(round(duration, 3))

    candidates: list[SegmentCandidate] = []
    for idx in range(len(refined) - 1):
        start, end = refined[idx], refined[idx + 1]
        seg_frames = [fs for fs in frame_stats if start <= fs[0] <= end]
        if seg_frames:
            mean_b = round(float(np.mean([f[1] for f in seg_frames])), 3)
            mean_e = round(float(np.mean([f[2] for f in seg_frames])), 3)
            mean_m = round(float(np.mean([f[3] for f in seg_frames])), 3)
            # Approximate zoom/scale change via edge density trend across segment
            zoom_d = round(float(seg_frames[-1][2] - seg_frames[0][2]), 3)
            colors = seg_frames[len(seg_frames) // 2][4]
        else:
            mean_b, mean_e, mean_m, zoom_d = 0.5, 0.2, 0.05, 0.0
            colors = ["#0F172A", "#F8FAFC"]

        transition = "hard_cut"
        if idx == 0:
            transition = "fade_in"
        elif mean_m > 0.22:
            transition = "whip_pan_or_dissolve"

        candidates.append(
            SegmentCandidate(
                sequence_index=idx,
                start_time=round(start, 3),
                end_time=round(end, 3),
                duration_seconds=round(end - start, 3),
                mean_brightness=mean_b,
                edge_density=mean_e,
                motion_score=mean_m,
                zoom_delta=zoom_d,
                dominant_colors=colors,
                transition_type=transition,
            )
        )
    return candidates
