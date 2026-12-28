from math import ceil
from pathlib import Path

from scenedetect import detect, AdaptiveDetector


def detect_scenes(video_path):

    video_path = Path(video_path).resolve()

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    detected = detect(
        str(video_path),
        AdaptiveDetector(
            adaptive_threshold=3.0,
            min_scene_len=15
        ),
        start_in_scene=True,
        show_progress=False
    )

    scenes = []

    for number, (start, end) in enumerate(detected):

        start_frame = start.frame_num
        end_frame = end.frame_num

        if end_frame <= start_frame:
            continue

        frame_count = end_frame - start_frame

        # Aim for one sample/s. Bound full-resolution batch memory.
        n = min(frame_count, 15, max(3, ceil(end.seconds - start.seconds)))
        if n % 2 == 0 and n < frame_count:
            n += 1
        selected = [start_frame + ((2*i + 1)*frame_count)//(2*n)
                    for i in range(n)]

        scenes.append({
            "scene_number": number,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_ms": round(start.seconds * 1000),
            "end_ms": round(end.seconds * 1000),
            "frame_count": frame_count,
            "selected_frames": selected
        })

    if not scenes:
        raise RuntimeError("No valid scenes detected")

    return scenes
