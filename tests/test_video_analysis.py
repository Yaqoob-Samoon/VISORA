import sys
import time
import json
import numpy as np

from pathlib import Path

from ml.inference.video_analyzer import VideoAnalyzer


def progress(current, total, scene):

    best = scene["predictions"][0]

    start = scene["start_ms"] / 1000
    end = scene["end_ms"] / 1000

    print(
        f"Scene {current}/{total} | "
        f"{start:.2f}s - {end:.2f}s | "
        f"{best['class_name']} | "
        f"Score {best['confidence']:.2%} | "
        f"Agreement {scene['frame_agreement']:.0%}",
        flush=True
    )


def main():

    video = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else "storage/test/sample.mp4"
    )

    print("=" * 65)
    print("VISORA - MULTI-FRAME VIDEO INTELLIGENCE")
    print("=" * 65)

    print("Video:", video)

    start = time.perf_counter()

    analyzer = VideoAnalyzer()

    loaded = time.perf_counter()

    print("Device:", analyzer.engine.device)
    print("Model epoch:", analyzer.engine.epoch)

    print(
        "Model loading seconds:",
        round(loaded - start, 2)
    )

    print("\nANALYZING VIDEO\n")

    result = analyzer.analyze_video(
        video,
        progress=progress
    )

    elapsed = time.perf_counter() - loaded

    previous_end = 0

    for scene in result["scenes"]:

        assert scene["start_ms"] >= previous_end
        assert scene["end_ms"] > scene["start_ms"]
        assert len(scene["predictions"]) == 5
        assert 0 <= scene["frame_agreement"] <= 1

        assert sum(
            frame["is_keyframe"]
            for frame in scene["frames"]
        ) == 1

        for frame in scene["frames"]:

            vector = np.asarray(frame["embedding"])

            assert vector.shape == (512,)
            assert np.isfinite(vector).all()

            assert np.isclose(
                np.linalg.norm(vector),
                1,
                atol=1e-4
            )

        previous_end = scene["end_ms"]

    print("\n" + "=" * 65)
    print("ANALYSIS SUMMARY")
    print("=" * 65)

    print("Total scenes:", result["total_scenes"])

    print(
        "Frames analyzed:",
        result["total_frames_analyzed"]
    )

    print("Processing seconds:", round(elapsed, 3))

    print(
        "Average seconds per scene:",
        round(elapsed / result["total_scenes"], 3)
    )

    output = Path("storage/test/analysis_result.json")

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(
            result,
            indent=2,
            allow_nan=False
        )
    )

    print("Results saved:", output)
    print("\nVIDEO ANALYSIS CHECKS PASSED")


if __name__ == "__main__":
    main()
