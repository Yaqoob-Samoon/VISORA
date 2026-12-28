import os
import sys
import json
import time
import traceback

from pathlib import Path
from contextlib import redirect_stdout


os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def emit(payload):
    print(
        json.dumps(
            payload,
            allow_nan=False,
            separators=(",", ":")
        ),
        flush=True
    )


def main():

    started = time.perf_counter()

    try:
        with redirect_stdout(sys.stderr):
            from ml.inference.video_analyzer import VideoAnalyzer

            from ml.inference.engine import VisoraEngine
            analyzer = VideoAnalyzer(VisoraEngine(fusion=True))

            from ml.inference.text_encoder import TextEncoder

            text_encoder = TextEncoder(analyzer.engine)

    except Exception:
        traceback.print_exc(file=sys.stderr)

        emit({
            "type": "fatal",
            "message": "Model initialization failed"
        })

        return 1

    emit({
        "type": "ready",
        "device": str(analyzer.engine.device),
        "model": "visora_v3_fusion_mlp",
        "classifier_dimensions": 1280,
        "encoder": "openai/clip-vit-base-patch32",
        "epoch": analyzer.engine.epoch,
        "classes": 365,
        "dimensions": 512,
        "loading_seconds": round(
            time.perf_counter() - started,
            3
        )
    })

    for line in sys.stdin:

        request_id = None

        try:
            if not line.strip():
                continue

            request = json.loads(line)

            if not isinstance(request, dict):
                raise ValueError("Expected JSON object")

            request_id = request.get("id")
            command = request.get("command")

            if command == "ping":

                emit({
                    "type": "pong",
                    "id": request_id,
                    "device": str(analyzer.engine.device)
                })

            elif command == "encode_text":

                query = request.get("query")

                if not isinstance(query, str):
                    raise ValueError("Invalid search query")

                started_at = time.perf_counter()

                vector = text_encoder.encode_query(query)

                emit({
                    "type": "text_embedding",
                    "id": request_id,
                    "embedding": vector,
                    "dimension": len(vector),
                    "encoding_seconds": round(
                        time.perf_counter() - started_at,
                        5
                    )
                })

            elif command == "analyze":

                video_path = Path(
                    request["video_path"]
                ).resolve()

                if not video_path.is_file():
                    raise FileNotFoundError(
                        "Video file unavailable"
                    )

                analysis_start = time.perf_counter()

                emit({
                    "type": "progress",
                    "id": request_id,
                    "stage": "detecting_scenes",
                    "progress": 5
                })

                def progress(current, total, scene):

                    percentage = round(
                        10 + (current / total) * 85,
                        2
                    )

                    emit({
                        "type": "progress",
                        "id": request_id,
                        "stage": "classifying_scenes",
                        "progress": percentage,
                        "current_scene": current,
                        "total_scenes": total,
                        "prediction": (
                            scene["predictions"][0]["class_name"]
                        )
                    })

                result = analyzer.analyze_video(
                    video_path,
                    progress=progress
                )

                elapsed = time.perf_counter() - analysis_start

                emit({
                    "type": "result",
                    "id": request_id,
                    "processing_seconds": round(elapsed, 3),
                    "data": {**result, "classifier_version": "3.0.0"}
                })

            elif command == "shutdown":

                emit({
                    "type": "shutdown",
                    "id": request_id
                })

                return 0

            else:
                raise ValueError("Unknown command")

        except Exception as error:

            traceback.print_exc(file=sys.stderr)

            emit({
                "type": "error",
                "id": request_id,
                "error_type": type(error).__name__,
                "message": str(error)
            })

    return 0


if __name__ == "__main__":
    sys.exit(main())
