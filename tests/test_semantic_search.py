import time
import cv2
import numpy as np

from PIL import Image

from ml.inference.engine import VisoraEngine, ROOT
from ml.inference.text_encoder import TextEncoder


def main():

    print("=" * 65)
    print("VISORA - SEMANTIC VIDEO SEARCH TEST")
    print("=" * 65)

    engine = VisoraEngine()

    encoder = TextEncoder(engine)

    print("Device:", engine.device)
    print("Model epoch:", engine.epoch)

    queries = [
        "A colorful television test pattern",
        "Bright colorful geometric shapes",
        "A crowded university classroom",
        "A car driving on a highway",
        "A beautiful green mountain landscape",
        "People eating food in a restaurant"
    ]

    capture = cv2.VideoCapture(
        str(ROOT / "storage/test/sample.mp4")
    )

    frames = []

    try:
        for position in [1000, 2500, 4000]:

            capture.set(
                cv2.CAP_PROP_POS_MSEC,
                position
            )

            success, frame = capture.read()

            if not success:
                raise RuntimeError("Cannot read video frame")

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frames.append(Image.fromarray(rgb))

    finally:
        capture.release()

    image_vectors = engine.encode_images(
        frames
    ).cpu().numpy()

    started = time.perf_counter()

    text_vectors = encoder.encode(queries)

    elapsed = time.perf_counter() - started

    similarities = text_vectors @ image_vectors.T

    scores = similarities.mean(axis=1)

    assert similarities.shape == (6, 3)
    assert np.isfinite(similarities).all()
    assert np.allclose(
        np.linalg.norm(text_vectors, axis=1),
        1,
        atol=1e-4
    )

    print("\nIMAGE EMBEDDINGS:", image_vectors.shape)
    print("TEXT EMBEDDINGS:", text_vectors.shape)

    print(
        "Text encoding seconds:",
        round(elapsed, 4)
    )

    print("\nSEMANTIC SEARCH RANKING")
    print("-" * 65)

    ranking = np.argsort(-scores)

    for rank, index in enumerate(ranking, start=1):

        print(
            f"{rank}. {scores[index]:.5f} | "
            f"{queries[index]}"
        )

    print("\nHighest scoring query:")
    print(queries[ranking[0]])

    print("\nTESTING EMPTY QUERY REJECTION")

    try:
        encoder.encode_query("   ")
    except ValueError:
        print("[PASS] Empty query rejected")
    else:
        raise AssertionError("Empty query accepted")

    print("\nSEMANTIC SEARCH PIPELINE CHECKS PASSED")


if __name__ == "__main__":
    main()
