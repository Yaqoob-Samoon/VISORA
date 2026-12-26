import sys
import json
import time
import subprocess


worker = subprocess.Popen(
    [
        sys.executable,
        "-u",
        "-m",
        "ml.inference.worker"
    ],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
    bufsize=1
)


def send(payload):
    worker.stdin.write(json.dumps(payload) + "\n")
    worker.stdin.flush()


def receive():

    line = worker.stdout.readline()

    if not line:
        raise RuntimeError("Worker stopped unexpectedly")

    return json.loads(line)


def analyze(request_id):

    send({
        "id": request_id,
        "command": "analyze",
        "video_path": "storage/test/sample.mp4"
    })

    while True:

        message = receive()

        assert message["id"] == request_id

        if message["type"] == "progress":
            print(
                message["stage"],
                message["progress"],
                "%"
            )

        elif message["type"] == "result":

            data = message["data"]

            assert data["total_scenes"] >= 1

            assert len(
                data["scenes"][0]["frames"][0]["embedding"]
            ) == 512

            print("Scenes:", data["total_scenes"])

            print(
                "Processing seconds:",
                message["processing_seconds"]
            )

            return data

        elif message["type"] == "error":
            raise RuntimeError(message["message"])


try:

    print("=" * 55)
    print("VISORA - PERSISTENT WORKER TEST")
    print("=" * 55)

    ready = receive()

    assert ready["type"] == "ready"

    print("Device:", ready["device"])
    print("Model:", ready["model"])
    print("Loading seconds:", ready["loading_seconds"])

    send({
        "id": "health-1",
        "command": "ping"
    })

    assert receive()["type"] == "pong"

    print("\n[PASS] Health check")

    print("\nFIRST VIDEO REQUEST")

    first = analyze("video-1")

    print("\nSECOND VIDEO REQUEST")

    second = analyze("video-2")

    assert first["total_scenes"] == second["total_scenes"]

    print("\n[PASS] Multiple requests")

    send({
        "id": "invalid-1",
        "command": "invalid"
    })

    assert receive()["type"] == "error"

    send({
        "id": "health-2",
        "command": "ping"
    })

    assert receive()["type"] == "pong"

    print("[PASS] Error recovery")

    send({
        "id": "shutdown-1",
        "command": "shutdown"
    })

    assert receive()["type"] == "shutdown"

    worker.wait(timeout=15)

    assert worker.returncode == 0

    print("[PASS] Graceful shutdown")

    print("\nALL WORKER TESTS PASSED")

finally:

    if worker.poll() is None:
        worker.terminate()
        worker.wait(timeout=15)
