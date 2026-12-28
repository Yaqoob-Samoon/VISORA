import cv2
import torch

from PIL import Image
from pathlib import Path

from ml.inference.engine import VisoraEngine
from ml.inference.scene_detector import detect_scenes


class VideoAnalyzer:

    def __init__(self, engine=None):

        self.engine = engine or VisoraEngine()

    @torch.inference_mode()
    def analyze_scene(self, capture, scene, fps):

        images = []
        timestamps = []

        for frame_number in scene["selected_frames"]:

            if not capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number
            ):
                raise RuntimeError(
                    f"Cannot seek to frame {frame_number}"
                )

            success, frame = capture.read()

            if not success:
                raise RuntimeError(
                    f"Cannot decode frame {frame_number}"
                )

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            images.append(Image.fromarray(rgb))

            timestamps.append(
                round(frame_number / fps * 1000)
            )

        embeddings, inputs = self.engine.encode_for_analysis(images)

        logits = self.engine.classifier(inputs)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        if not torch.isfinite(probabilities).all():
            raise ValueError("Invalid probabilities")

        average = probabilities.mean(dim=0)

        scores, indices = torch.topk(
            average,
            k=5
        )

        predictions = []

        for rank, (score, index) in enumerate(
            zip(scores.cpu().tolist(),
                indices.cpu().tolist()),
            start=1
        ):

            predictions.append({
                "rank": rank,
                "class_id": index,
                "class_name": self.engine.class_names[str(index)],
                "confidence": float(score)
            })

        winning_class = indices[0]

        agreement = (
            probabilities.argmax(dim=1) == winning_class
        ).float().mean().item()

        vectors = embeddings.cpu().numpy()

        frames = []

        for i, timestamp in enumerate(timestamps):

            frames.append({
                "timestamp_ms": timestamp,
                "frame_number": scene["selected_frames"][i],
                "is_keyframe": i == len(images) // 2,
                "embedding": vectors[i].tolist()
            })

        return {
            "scene_number": scene["scene_number"],
            "start_ms": scene["start_ms"],
            "end_ms": scene["end_ms"],
            "duration_ms": (
                scene["end_ms"] - scene["start_ms"]
            ),
            "frame_agreement": agreement,
            "predictions": predictions,
            "frames": frames
        }

    def analyze_video(self, video_path, progress=None):

        video_path = Path(video_path).resolve()

        scenes = detect_scenes(video_path)

        capture = cv2.VideoCapture(str(video_path))

        try:

            if not capture.isOpened():
                raise RuntimeError("Unable to open video")

            fps = capture.get(cv2.CAP_PROP_FPS)

            if not 0 < fps < float("inf"):
                raise RuntimeError("Invalid video FPS")

            results = []

            for index, scene in enumerate(scenes):

                result = self.analyze_scene(
                    capture,
                    scene,
                    fps
                )

                results.append(result)

                if progress is not None:
                    progress(
                        index + 1,
                        len(scenes),
                        result
                    )

            return {
                "video": video_path.name,
                "total_scenes": len(results),
                "total_frames_analyzed": sum(
                    len(s["frames"])
                    for s in results
                ),
                "scenes": results
            }

        finally:
            capture.release()
