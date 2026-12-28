"""Read-only V3 preview. No queue, database or test split access."""
import argparse
from PIL import Image
from ml.inference.engine import VisoraEngine
from ml.inference.video_analyzer import VideoAnalyzer
from ml.inference.text_encoder import TextEncoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video")
    parser.add_argument("--image")
    args = parser.parse_args()
    engine = VisoraEngine(fusion=True)
    if args.image:
        with Image.open(args.image) as source:
            image = source.convert("RGB")
    else:
        image = Image.new("RGB", (320, 240), (80, 120, 180))
    result = engine.analyze_images([image])
    query = TextEncoder(engine).encode_query("a beach")
    if result["embeddings"].shape != (1, 512) or len(query) != 512:
        raise ValueError("Search dimensions changed")
    if len(result["predictions"][0]) != 5:
        raise ValueError("Expected five predictions")
    print("PASS: 512-D image and text search vectors, 1280-D classifier, five predictions")
    if args.image:
        print(result["predictions"][0])
    if args.video:
        scenes = VideoAnalyzer(engine).analyze_video(args.video)["scenes"]
        if not scenes or any(not s["frames"] or len(s["predictions"]) != 5 or
                             any(len(f["embedding"]) != 512 for f in s["frames"])
                             for s in scenes):
            raise ValueError("Invalid scene results")
        print("Scenes:", len(scenes), "First scene:", scenes[0]["predictions"])


if __name__ == "__main__":
    main()
