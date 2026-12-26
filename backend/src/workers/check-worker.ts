import path from "node:path";
import { mlWorker } from "./ml.worker.js";

async function main() {
  console.log("========================================");
  console.log("VISORA - NODE + PYTHON INTEGRATION");
  console.log("========================================");

  try {
    console.log("\nStarting Python ML worker...");

    await mlWorker.start();

    console.log("Worker ready:", mlWorker.isReady);

    const healthy = await mlWorker.ping();

    if (!healthy) {
      throw new Error("Worker health check failed");
    }

    console.log("[PASS] Worker health check");

    const video = path.resolve(
      "../storage/test/sample.mp4"
    );

    console.log("\nStarting video analysis...");

    const start = Date.now();

    const result = await mlWorker.analyze(
      video,
      (progress) => {
        console.log(
          `${progress.stage} | ${progress.progress}%`
        );
      }
    );

    const elapsed = Date.now() - start;

    console.log("\nANALYSIS RESULTS");

    console.log("Video:", result.video);
    console.log("Scenes:", result.total_scenes);
    console.log("Frames:", result.total_frames_analyzed);
    console.log("Processing time:", elapsed, "ms");

    const scene = result.scenes[0];

    if (!scene) {
      throw new Error("Missing scene results");
    }

    console.log("\nTOP 5 PREDICTIONS");

    for (const prediction of scene.predictions) {
      console.log(
        `${prediction.rank}. ${prediction.class_name} ` +
        `${(prediction.confidence * 100).toFixed(2)}%`
      );
    }

    for (const item of result.scenes) {
      if (item.predictions.length !== 5) {
        throw new Error("Invalid prediction count");
      }

      if (!item.frames.length) {
        throw new Error("Missing frame embeddings");
      }

      for (const frame of item.frames) {
        if (
          frame.embedding.length !== 512 ||
          !frame.embedding.every(Number.isFinite)
        ) {
          throw new Error("Invalid embedding");
        }
      }
    }

    console.log("\n[PASS] Video analysis");
    console.log("[PASS] Prediction transfer");
    console.log("[PASS] Embedding transfer");

    console.log("\nNODE + PYTHON INTEGRATION PASSED");

  } finally {
    await mlWorker.shutdown();
    console.log("Worker shutdown requested");
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
